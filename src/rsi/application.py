"""Command-level sequencing for the durable experiment lifecycle."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from rsi.database import Database
from rsi.evolution import (
    EvolutionController,
    EvolutionRuntime,
    IterationResult,
)
from rsi.operator import ExperimentContext
from rsi.source_repository import SourceSnapshot


class BaselineSourceRepository(Protocol):
    def create_baseline(self) -> SourceSnapshot: ...


RuntimeFactory = Callable[[ExperimentContext, int], EvolutionRuntime]


class ExperimentApplication:
    """Own baseline, serial iteration, resume, close, and audit sequencing."""

    def __init__(
        self,
        *,
        database: Database,
        controller: EvolutionController,
        source_repository: BaselineSourceRepository,
        runtime_factory: RuntimeFactory,
    ) -> None:
        self.database = database
        self.controller = controller
        self.source_repository = source_repository
        self.runtime_factory = runtime_factory

    def baseline(self, context: ExperimentContext) -> int:
        if context.experiment_id is not None or context.status != "new":
            raise ValueError("baseline requires a new experiment context")
        experiment_id = self.database.get_or_create_experiment(
            context.manifest_hash,
            context.manifest_json,
        )
        if self._experiment_status(experiment_id) != "open":
            raise ValueError("baseline requires an open experiment")
        baseline_id = self.database.baseline_organism_id(experiment_id)
        if baseline_id is None:
            snapshot = self.source_repository.create_baseline()
            baseline_id = self.database.create_pending_baseline_organism(
                experiment_id=experiment_id,
                source_hash=snapshot.digest,
                source_artifact_size_bytes=snapshot.size_bytes,
                source_artifact_relative_path=(
                    f"sha256/{snapshot.digest[:2]}/{snapshot.digest}.tar"
                ),
            )
        runtime = self.runtime_factory(context, experiment_id)
        self.controller.evaluate_baseline(
            experiment_id=experiment_id,
            organism_id=baseline_id,
            runtime=runtime,
        )
        return experiment_id

    def evolve(
        self,
        context: ExperimentContext,
        *,
        iterations: int,
    ) -> tuple[IterationResult, ...]:
        experiment_id = self._open_experiment_id(context)
        if type(iterations) is not int or iterations < 0:
            raise ValueError("iterations must be a non-negative strict integer")
        existing = self._iteration_rows(experiment_id)
        if [iteration for iteration, _stage in existing] != list(range(len(existing))):
            raise ValueError("persisted iterations are not a contiguous range from zero")
        if any(stage != "complete" for _iteration, stage in existing):
            raise ValueError("experiment has an outstanding incomplete mutation")
        if len(existing) + iterations > context.spec.iterations:
            raise ValueError("requested iterations exceed the frozen experiment range")
        runtime = self.runtime_factory(context, experiment_id)
        results: list[IterationResult] = []
        for iteration in range(len(existing), len(existing) + iterations):
            result = self.controller.run_iteration(
                experiment_id=experiment_id,
                iteration=iteration,
                runtime=runtime,
            )
            results.append(result)
            mutation = self.database.mutation_by_key(
                f"experiment:{experiment_id}:iteration:{iteration}"
            )
            if mutation is None or mutation.stage != "complete":
                break
        self._close_if_terminal(context)
        return tuple(results)

    def resume(self, context: ExperimentContext) -> IterationResult:
        experiment_id = self._open_experiment_id(context)
        outstanding = [
            iteration
            for iteration, stage in self._iteration_rows(experiment_id)
            if stage != "complete"
        ]
        if len(outstanding) != 1:
            raise ValueError("experiment must have exactly one outstanding iteration")
        result = self.controller.run_iteration(
            experiment_id=experiment_id,
            iteration=outstanding[0],
            runtime=self.runtime_factory(context, experiment_id),
        )
        self._close_if_terminal(context)
        return result

    def audit(self, context: ExperimentContext, *, candidate_id: int) -> None:
        experiment_id = self._experiment_id(context)
        if context.status != "closed" or self._experiment_status(experiment_id) != "closed":
            raise ValueError("audit requires a closed experiment")
        baseline_id = self.database.baseline_organism_id(experiment_id)
        if baseline_id is None:
            raise ValueError("audit requires exactly one original baseline")
        with self.database.connect() as connection:
            candidate = connection.execute(
                """
                SELECT experiment_id, state FROM organisms WHERE id = ?
                """,
                (candidate_id,),
            ).fetchone()
        if (
            candidate is None
            or int(candidate["experiment_id"]) != experiment_id
            or str(candidate["state"]) != "promoted"
        ):
            raise ValueError("audit candidate must be a promoted organism in the experiment")
        expected = tuple(
            sorted(
                (organism_id, task_id, 0)
                for organism_id in (baseline_id, candidate_id)
                for task_id in context.spec.task_ids["audit"]
            )
        )
        existing = self.database.audit_evaluation_identities(experiment_id)
        if existing and existing != expected:
            raise ValueError("existing identities differ from the frozen audit pair")
        self.controller.run_audit(
            experiment_id=experiment_id,
            baseline_id=baseline_id,
            candidate_id=candidate_id,
            runtime=self.runtime_factory(context, experiment_id),
        )

    def _close_if_terminal(self, context: ExperimentContext) -> None:
        experiment_id = self._experiment_id(context)
        rows = self._iteration_rows(experiment_id)
        if len(rows) == context.spec.iterations and all(
            stage == "complete" for _iteration, stage in rows
        ):
            self.database.close_experiment(
                experiment_id,
                expected_iterations=context.spec.iterations,
            )

    def _iteration_rows(self, experiment_id: int) -> list[tuple[int, str]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT iteration, stage FROM mutations
                WHERE experiment_id = ? ORDER BY iteration
                """,
                (experiment_id,),
            ).fetchall()
        return [(int(row["iteration"]), str(row["stage"])) for row in rows]

    def _open_experiment_id(self, context: ExperimentContext) -> int:
        experiment_id = self._experiment_id(context)
        if context.status != "open" or self._experiment_status(experiment_id) != "open":
            raise ValueError("operation requires an open experiment")
        return experiment_id

    def _experiment_status(self, experiment_id: int) -> str:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT status FROM experiments WHERE id = ?",
                (experiment_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"experiment does not exist: {experiment_id}")
        return str(row["status"])

    @staticmethod
    def _experiment_id(context: ExperimentContext) -> int:
        if context.experiment_id is None:
            raise ValueError("operation requires a persisted experiment")
        return context.experiment_id
