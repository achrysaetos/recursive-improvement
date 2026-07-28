"""Idempotent serial evolution orchestration over trusted runtime ports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Literal, Protocol, cast

from rsi.database import Database, EvaluationRecord, MutationRecord
from rsi.models import (
    ExperimentSpec,
    MutationProposal,
    PromotionDecision,
    ScoreVector,
    TaskSplit,
)
from rsi.mutations import MutationRejected
from rsi.promotion import EvaluationSet, PromotionPolicy, RunMetric
from rsi.selection import ArchiveSelector, ParentCandidate

type EvaluationPurpose = Literal["development", "promotion", "replay", "audit"]
type EvaluationCaseSet = Literal["hidden", "reserved"]


class EvolutionInterrupted(RuntimeError):
    """A resumable operator or runtime interruption."""


class SpendLimitReached(RuntimeError):
    """The explicit experiment spending limit prevented the next paid action."""


class IntegrityFailure(RuntimeError):
    """Candidate output or evaluator integrity was compromised."""


@dataclass(frozen=True, slots=True)
class PreparedChild:
    source_hash: str
    source_artifact_size_bytes: int
    source_artifact_relative_path: str
    validation_json: str


@dataclass(frozen=True, slots=True)
class ProposalRequest:
    """Durable identity for one paid mutation proposal."""

    mutation_id: int
    experiment_id: int
    parent_id: int
    idempotency_key: str

    @property
    def call_id(self) -> str:
        return f"{self.idempotency_key}:meta-proposal"


@dataclass(frozen=True, slots=True)
class EvaluationRequest:
    evaluation_id: int
    organism_id: int
    source_hash: str
    task_id: str
    split: TaskSplit
    repetition: int
    purpose: EvaluationPurpose
    case_set: EvaluationCaseSet


@dataclass(frozen=True, slots=True)
class EvaluationOutcome:
    score: ScoreVector
    artifact_digest: str
    artifact_kind: str
    artifact_size_bytes: int
    artifact_relative_path: str
    detail: str


@dataclass(frozen=True, slots=True)
class PromotionPair:
    parent: EvaluationSet
    child: EvaluationSet
    integrity_clean: bool


@dataclass(frozen=True, slots=True)
class IterationResult:
    mutation_id: int
    organism_id: int | None
    status: str


class EvolutionRuntime(Protocol):
    def propose(self, request: ProposalRequest) -> MutationProposal: ...

    def prepare(
        self,
        parent_source_hash: str,
        proposal: MutationProposal,
    ) -> PreparedChild: ...

    def evaluate(self, request: EvaluationRequest) -> EvaluationOutcome: ...


_FORBIDDEN_MUTATION_CODES = frozenset(
    {
        "binary_patch",
        "dependency_edit",
        "forbidden_path",
        "header_mismatch",
        "malformed_diff",
        "mode_or_rename",
        "parent_mismatch",
        "patch_too_large",
        "rename",
        "symlink_patch",
        "too_many_files",
        "unsafe_path",
    }
)


class EvolutionController:
    def __init__(
        self,
        database: Database,
        *,
        selector: ArchiveSelector | None = None,
        promotion_policy: PromotionPolicy | None = None,
    ) -> None:
        self.database = database
        self.selector = selector or ArchiveSelector()
        self.promotion_policy = promotion_policy or PromotionPolicy()

    def register_baseline(
        self,
        *,
        manifest_json: str,
        source_hash: str,
        source_artifact_size_bytes: int,
        source_artifact_relative_path: str,
        development_score: ScoreVector,
    ) -> int:
        spec = self._spec_from_manifest(manifest_json)
        self._require_aggregate_score(
            development_score,
            task_ids=spec.task_ids["development"],
            repetitions=spec.development_repetitions,
        )
        manifest_hash = hashlib.sha256(manifest_json.encode()).hexdigest()
        experiment_id = self.database.get_or_create_experiment(
            manifest_hash,
            manifest_json,
        )
        self.database.register_baseline_organism(
            experiment_id=experiment_id,
            source_hash=source_hash,
            source_artifact_size_bytes=source_artifact_size_bytes,
            source_artifact_relative_path=source_artifact_relative_path,
            development_score=development_score,
        )
        return experiment_id

    def run_iteration(
        self,
        *,
        experiment_id: int,
        iteration: int,
        runtime: EvolutionRuntime,
    ) -> IterationResult:
        spec = self._experiment_spec(experiment_id)
        if type(iteration) is not int or not 0 <= iteration < spec.iterations:
            raise ValueError(f"iteration must be inside frozen range 0..{spec.iterations - 1}")
        key = f"experiment:{experiment_id}:iteration:{iteration}"
        mutation = self.database.mutation_by_key(key)
        outstanding = self._outstanding_mutations(experiment_id)
        if mutation is None:
            if outstanding:
                raise ValueError("experiment already has an outstanding incomplete mutation")
            mutation = self._create_iteration(experiment_id, iteration, key, spec)
        elif any(record.id != mutation.id for record in outstanding):
            raise ValueError("experiment has more than one outstanding incomplete mutation")
        if mutation.stage == "complete":
            return self._result(mutation)
        if mutation.status in {"interrupted", "budget_exhausted"}:
            self.database.reactivate_mutation(mutation.id)

        try:
            return self._advance(mutation.id, runtime, spec)
        except SpendLimitReached as error:
            self.database.mark_mutation_status(
                mutation.id,
                status="budget_exhausted",
                reason=str(error),
                terminal=False,
            )
        except EvolutionInterrupted as error:
            self.database.mark_mutation_status(
                mutation.id,
                status="interrupted",
                reason=str(error),
                terminal=False,
            )
        except IntegrityFailure as error:
            self.database.mark_mutation_status(
                mutation.id,
                status="tampered",
                reason=str(error),
                terminal=True,
            )
        except MutationRejected as error:
            status = "forbidden" if error.code in _FORBIDDEN_MUTATION_CODES else "broken"
            self.database.mark_mutation_status(
                mutation.id,
                status=status,
                reason=f"{error.code}: {error.detail}",
                terminal=True,
            )
        except Exception as error:
            self.database.mark_mutation_status(
                mutation.id,
                status="interrupted",
                reason=f"unexpected {type(error).__name__}: {error}",
                terminal=False,
            )
        persisted = self.database.mutation_by_key(key)
        if persisted is None:  # pragma: no cover - mutation cannot disappear
            raise RuntimeError("mutation disappeared after persistence update")
        return self._result(persisted)

    def evaluate_baseline(
        self,
        *,
        experiment_id: int,
        organism_id: int,
        runtime: EvolutionRuntime,
    ) -> None:
        """Evaluate and enable the pending original baseline idempotently."""

        spec = self._experiment_spec(experiment_id)
        expected = self._create_evaluation_plan(
            experiment_id=experiment_id,
            organism_id=organism_id,
            task_ids=spec.task_ids["development"],
            split="development",
            repetitions=spec.development_repetitions,
            purpose="development",
            case_set="hidden",
        )
        source_hash = self.database.organism_source_hash(organism_id)
        records = self._execute_evaluation_plan(
            runtime=runtime,
            organism_id=organism_id,
            source_hash=source_hash,
            expected=expected,
            split="development",
            purpose="development",
            case_set="hidden",
        )
        aggregate = self._aggregate_score(
            records,
            task_ids=spec.task_ids["development"],
            repetitions=spec.development_repetitions,
        )
        self.database.complete_baseline_organism(organism_id, aggregate)

    def run_audit(
        self,
        *,
        experiment_id: int,
        baseline_id: int,
        candidate_id: int,
        runtime: EvolutionRuntime,
    ) -> None:
        """Evaluate the frozen baseline/candidate audit pair without state changes."""

        spec = self._experiment_spec(experiment_id)
        expected = tuple((task_id, 0) for task_id in sorted(spec.task_ids["audit"]))
        self.database.freeze_audit_evaluation_plan(
            experiment_id=experiment_id,
            baseline_id=baseline_id,
            candidate_id=candidate_id,
            task_ids=spec.task_ids["audit"],
        )
        with self.database.audit_operation_lock(experiment_id):
            self._execute_evaluation_plan(
                runtime=runtime,
                organism_id=baseline_id,
                source_hash=self.database.organism_source_hash(baseline_id),
                expected=expected,
                split="audit",
                purpose="audit",
                case_set="hidden",
            )
            self._execute_evaluation_plan(
                runtime=runtime,
                organism_id=candidate_id,
                source_hash=self.database.organism_source_hash(candidate_id),
                expected=expected,
                split="audit",
                purpose="audit",
                case_set="hidden",
            )

    def _advance(
        self,
        mutation_id: int,
        runtime: EvolutionRuntime,
        spec: ExperimentSpec,
    ) -> IterationResult:
        while True:
            mutation = self._mutation(mutation_id)
            parent_source_hash = self.database.organism_source_hash(mutation.parent_id)

            if mutation.stage == "proposing":
                proposal = runtime.propose(
                    ProposalRequest(
                        mutation_id=mutation.id,
                        experiment_id=mutation.experiment_id,
                        parent_id=mutation.parent_id,
                        idempotency_key=mutation.idempotency_key,
                    )
                )
                self.database.set_mutation_proposal(
                    mutation.id,
                    proposal_json=proposal.model_dump_json(),
                    hypothesis=proposal.hypothesis,
                )
                continue

            if mutation.stage == "proposed":
                proposal = MutationProposal.model_validate_json(mutation.proposal_json)
                child = runtime.prepare(parent_source_hash, proposal)
                organism_id = self.database.register_prepared_child(
                    mutation.id,
                    source_hash=child.source_hash,
                    source_artifact_size_bytes=child.source_artifact_size_bytes,
                    source_artifact_relative_path=child.source_artifact_relative_path,
                    validation_json=child.validation_json,
                )
                if organism_id is None:
                    self.database.mark_mutation_status(
                        mutation.id,
                        status="duplicate",
                        reason="source hash already exists in this experiment",
                        terminal=True,
                    )
                    return self._result(self._mutation(mutation.id))
                continue

            if mutation.stage == "validated":
                child_id = self._organism_id(mutation)
                child_hash = self.database.organism_source_hash(child_id)
                expected = self._create_evaluation_plan(
                    experiment_id=mutation.experiment_id,
                    organism_id=child_id,
                    task_ids=spec.task_ids["development"],
                    split="development",
                    repetitions=spec.development_repetitions,
                    purpose="development",
                    case_set="hidden",
                )
                records = self._execute_evaluation_plan(
                    runtime=runtime,
                    organism_id=child_id,
                    source_hash=child_hash,
                    expected=expected,
                    split="development",
                    purpose="development",
                    case_set="hidden",
                )
                self.database.record_development_score(
                    mutation.id,
                    self._aggregate_score(
                        records,
                        task_ids=spec.task_ids["development"],
                        repetitions=spec.development_repetitions,
                    ),
                )
                continue

            if mutation.stage == "screened":
                self.database.archive_mutation_child(mutation.id)
                continue

            if mutation.stage == "archived":
                self.database.mark_promotion_pending(mutation.id)
                continue

            if mutation.stage == "promotion_pending":
                child_id = self._organism_id(mutation)
                child_hash = self.database.organism_source_hash(child_id)
                parent_expected = self._create_evaluation_plan(
                    experiment_id=mutation.experiment_id,
                    organism_id=mutation.parent_id,
                    task_ids=spec.task_ids["promotion"],
                    split="promotion",
                    repetitions=spec.promotion_repetitions,
                    purpose="promotion",
                    case_set="hidden",
                )
                child_expected = self._create_evaluation_plan(
                    experiment_id=mutation.experiment_id,
                    organism_id=child_id,
                    task_ids=spec.task_ids["promotion"],
                    split="promotion",
                    repetitions=spec.promotion_repetitions,
                    purpose="promotion",
                    case_set="hidden",
                )
                parent_records = self._execute_evaluation_plan(
                    runtime=runtime,
                    organism_id=mutation.parent_id,
                    source_hash=parent_source_hash,
                    expected=parent_expected,
                    split="promotion",
                    purpose="promotion",
                    case_set="hidden",
                )
                child_records = self._execute_evaluation_plan(
                    runtime=runtime,
                    organism_id=child_id,
                    source_hash=child_hash,
                    expected=child_expected,
                    split="promotion",
                    purpose="promotion",
                    case_set="hidden",
                )
                decision = self.promotion_policy.decide(
                    parent_id=mutation.parent_id,
                    child_id=child_id,
                    parent=self._evaluation_set(
                        parent_records,
                        task_ids=spec.task_ids["promotion"],
                    ),
                    child=self._evaluation_set(
                        child_records,
                        task_ids=spec.task_ids["promotion"],
                    ),
                    integrity_clean=True,
                )
                self.database.record_promotion_decision(mutation.id, decision)
                continue

            if mutation.stage == "promotion_decided":
                decision = self.database.promotion_decision(mutation.id)
                if decision.decision == "promoted" and decision.gained_tasks:
                    child_id = self._organism_id(mutation)
                    child_hash = self.database.organism_source_hash(child_id)
                    parent_expected = self._create_evaluation_plan(
                        experiment_id=mutation.experiment_id,
                        organism_id=mutation.parent_id,
                        task_ids=decision.gained_tasks,
                        split="promotion",
                        repetitions=spec.promotion_repetitions,
                        purpose="replay",
                        case_set="reserved",
                    )
                    child_expected = self._create_evaluation_plan(
                        experiment_id=mutation.experiment_id,
                        organism_id=child_id,
                        task_ids=decision.gained_tasks,
                        split="promotion",
                        repetitions=spec.promotion_repetitions,
                        purpose="replay",
                        case_set="reserved",
                    )
                    parent_records = self._execute_evaluation_plan(
                        runtime=runtime,
                        organism_id=mutation.parent_id,
                        source_hash=parent_source_hash,
                        expected=parent_expected,
                        split="promotion",
                        purpose="replay",
                        case_set="reserved",
                    )
                    child_records = self._execute_evaluation_plan(
                        runtime=runtime,
                        organism_id=child_id,
                        source_hash=child_hash,
                        expected=child_expected,
                        split="promotion",
                        purpose="replay",
                        case_set="reserved",
                    )
                    replay = PromotionPair(
                        parent=self._evaluation_set(
                            parent_records,
                            task_ids=decision.gained_tasks,
                        ),
                        child=self._evaluation_set(
                            child_records,
                            task_ids=decision.gained_tasks,
                        ),
                        integrity_clean=True,
                    )
                    confirmed = self._confirm_replay(decision, replay)
                    for task_id in decision.gained_tasks:
                        reproduced = (
                            replay.child.pass_vector[task_id]
                            and not replay.parent.pass_vector[task_id]
                        )
                        self.database.record_causal_replay(
                            mutation.id,
                            task_id=task_id,
                            reproduced=reproduced,
                            detail=(
                                "reserved replay reproduced promotion gain"
                                if reproduced
                                else "reserved replay did not reproduce promotion gain"
                            ),
                        )
                    self.database.update_promotion_confirmation(
                        mutation.id,
                        confirmed,
                    )
                self.database.mark_mutation_status(
                    mutation.id,
                    status="applied",
                    reason="archival, promotion, and causal replay complete",
                    terminal=True,
                )
                return self._result(self._mutation(mutation.id))

            if mutation.stage == "complete":
                return self._result(mutation)
            raise RuntimeError(f"unknown mutation stage: {mutation.stage}")

    def _create_evaluation_plan(
        self,
        *,
        experiment_id: int,
        organism_id: int,
        task_ids: tuple[str, ...],
        split: TaskSplit,
        repetitions: int,
        purpose: EvaluationPurpose,
        case_set: EvaluationCaseSet,
    ) -> tuple[tuple[str, int], ...]:
        expected = tuple(
            (task_id, repetition)
            for task_id in sorted(task_ids)
            for repetition in range(repetitions)
        )
        for task_id, repetition in expected:
            self.database.create_or_get_evaluation(
                experiment_id=experiment_id,
                organism_id=organism_id,
                task_id=task_id,
                split=split,
                repetition=repetition,
                purpose=purpose,
                case_set=case_set,
            )
        return expected

    def _execute_evaluation_plan(
        self,
        *,
        runtime: EvolutionRuntime,
        organism_id: int,
        source_hash: str,
        expected: tuple[tuple[str, int], ...],
        split: TaskSplit,
        purpose: EvaluationPurpose,
        case_set: EvaluationCaseSet,
    ) -> tuple[EvaluationRecord, ...]:
        records = self._exact_evaluation_records(
            organism_id=organism_id,
            expected=expected,
            split=split,
            purpose=purpose,
            case_set=case_set,
        )
        for record in records:
            if record.status == "valid":
                self._require_valid_record(record)
                continue
            if record.status == "running":
                detail = (
                    "stale running evaluation is ambiguous after interruption; "
                    "the stable identity will not be executed again"
                )
                self.database.finish_evaluation(
                    record.id,
                    status="invalid",
                    score=None,
                    artifact_digest=None,
                    detail=detail,
                )
                raise IntegrityFailure(detail)
            if record.status == "invalid":
                raise IntegrityFailure(record.detail or "persisted evaluation is invalid")
            claim = self.database.claim_evaluation(record.id)
            if claim == "valid":
                continue
            if claim == "running":
                raise IntegrityFailure(
                    "evaluation identity is already running; duplicate execution refused"
                )
            request = EvaluationRequest(
                evaluation_id=record.id,
                organism_id=organism_id,
                source_hash=source_hash,
                task_id=record.task_id,
                split=split,
                repetition=record.repetition,
                purpose=purpose,
                case_set=case_set,
            )
            try:
                outcome = runtime.evaluate(request)
            except SpendLimitReached as error:
                self.database.finish_evaluation(
                    record.id,
                    status="budget_exhausted",
                    score=None,
                    artifact_digest=None,
                    detail=str(error),
                )
                raise
            except EvolutionInterrupted as error:
                self.database.finish_evaluation(
                    record.id,
                    status="interrupted",
                    score=None,
                    artifact_digest=None,
                    detail=str(error),
                )
                raise
            except IntegrityFailure as error:
                self.database.finish_evaluation(
                    record.id,
                    status="invalid",
                    score=None,
                    artifact_digest=None,
                    detail=str(error),
                )
                raise
            except Exception as error:
                detail = f"unexpected {type(error).__name__}: {error}"
                self.database.finish_evaluation(
                    record.id,
                    status="interrupted",
                    score=None,
                    artifact_digest=None,
                    detail=detail,
                )
                raise EvolutionInterrupted(detail) from error
            try:
                self._require_single_evaluation_score(outcome.score, record.task_id)
            except IntegrityFailure as error:
                self.database.finish_evaluation(
                    record.id,
                    status="invalid",
                    score=None,
                    artifact_digest=None,
                    detail=str(error),
                )
                raise
            self.database.finish_evaluation(
                record.id,
                status="valid",
                score=outcome.score,
                artifact_digest=outcome.artifact_digest,
                artifact_kind=outcome.artifact_kind,
                artifact_size_bytes=outcome.artifact_size_bytes,
                artifact_relative_path=outcome.artifact_relative_path,
                detail=outcome.detail,
            )
        completed = self._exact_evaluation_records(
            organism_id=organism_id,
            expected=expected,
            split=split,
            purpose=purpose,
            case_set=case_set,
        )
        for record in completed:
            self._require_valid_record(record)
        return completed

    def _exact_evaluation_records(
        self,
        *,
        organism_id: int,
        expected: tuple[tuple[str, int], ...],
        split: TaskSplit,
        purpose: EvaluationPurpose,
        case_set: EvaluationCaseSet,
    ) -> tuple[EvaluationRecord, ...]:
        experiment_id = self._organism_experiment_id(organism_id)
        records = self.database.evaluation_records(
            experiment_id=experiment_id,
            organism_id=organism_id,
            split=split,
            purpose=purpose,
            case_set=case_set,
        )
        actual = tuple((record.task_id, record.repetition) for record in records)
        if actual != expected:
            raise IntegrityFailure(
                f"durable evaluation identities differ from frozen plan: {actual}"
            )
        return records

    @classmethod
    def _aggregate_score(
        cls,
        records: tuple[EvaluationRecord, ...],
        *,
        task_ids: tuple[str, ...],
        repetitions: int,
    ) -> ScoreVector:
        expected = {
            (task_id, repetition) for task_id in task_ids for repetition in range(repetitions)
        }
        if {(record.task_id, record.repetition) for record in records} != expected:
            raise IntegrityFailure("development evaluation set is incomplete")
        scores = [cls._require_valid_record(record) for record in records]
        return ScoreVector(
            successful_runs=sum(score.successful_runs for score in scores),
            total_runs=sum(score.total_runs for score in scores),
            invalid_runs=sum(score.invalid_runs for score in scores),
            task_passes={
                task_id: sum(
                    bool(score.task_passes[task_id])
                    for record, score in zip(records, scores, strict=True)
                    if record.task_id == task_id
                )
                * 2
                >= repetitions
                for task_id in task_ids
            },
            usd_cost=sum((score.usd_cost for score in scores), Decimal(0)),
            wall_seconds=sum(score.wall_seconds for score in scores),
        )

    @classmethod
    def _evaluation_set(
        cls,
        records: tuple[EvaluationRecord, ...],
        *,
        task_ids: tuple[str, ...],
    ) -> EvaluationSet:
        task_runs: dict[str, tuple[RunMetric, RunMetric, RunMetric]] = {}
        for task_id in task_ids:
            matching = [record for record in records if record.task_id == task_id]
            if [record.repetition for record in matching] != [0, 1, 2]:
                raise IntegrityFailure(f"promotion repetitions are incomplete for task {task_id}")
            runs = tuple(
                RunMetric(
                    success=bool(cls._require_valid_record(record).task_passes[task_id]),
                    invalid=cls._require_valid_record(record).invalid_runs == 1,
                    usd_cost=cls._require_valid_record(record).usd_cost,
                    wall_seconds=cls._require_valid_record(record).wall_seconds,
                )
                for record in matching
            )
            task_runs[task_id] = cast(
                tuple[RunMetric, RunMetric, RunMetric],
                runs,
            )
        if set(task_runs) != set(task_ids):
            raise IntegrityFailure("promotion task identities differ from frozen plan")
        return EvaluationSet(task_runs=task_runs)

    def _create_iteration(
        self,
        experiment_id: int,
        iteration: int,
        key: str,
        spec: ExperimentSpec,
    ) -> MutationRecord:
        candidates = [
            ParentCandidate(
                organism_id=organism_id,
                development_passes=sum(score.task_passes.values()),
                usd_cost=score.usd_cost,
                wall_seconds=score.wall_seconds,
                invalid_runs=score.invalid_runs,
                total_runs=score.total_runs,
                archive_member=True,
                parent_eligible=True,
            )
            for organism_id, score in self.database.eligible_parent_scores(experiment_id)
        ]
        selection = self.selector.select(
            candidates,
            seed=spec.seed,
            draw_index=iteration,
        )
        selection_json = json.dumps(
            asdict(selection),
            sort_keys=True,
            separators=(",", ":"),
        )
        return self.database.create_or_get_mutation(
            experiment_id=experiment_id,
            parent_id=selection.organism_id,
            iteration=iteration,
            idempotency_key=key,
            selection_json=selection_json,
        )

    def _confirm_replay(
        self,
        decision: PromotionDecision,
        replay: PromotionPair,
    ) -> PromotionDecision:
        if not replay.integrity_clean:
            return decision.model_copy(
                update={
                    "decision": "unconfirmed",
                    "reason": "causal replay integrity was not clean",
                }
            )
        return self.promotion_policy.confirm_gains(
            decision,
            replay_parent=replay.parent,
            replay_child=replay.child,
        )

    @staticmethod
    def _require_single_evaluation_score(score: ScoreVector, task_id: str) -> None:
        if set(score.task_passes) != {task_id}:
            raise IntegrityFailure(
                f"evaluation score task identity differs from plan task {task_id}"
            )
        if score.total_runs != 1:
            raise IntegrityFailure("one durable evaluation must represent exactly one run")
        passed = score.task_passes[task_id]
        if score.successful_runs != int(passed):
            raise IntegrityFailure("evaluation success count differs from its task result")
        if score.invalid_runs not in {0, 1} or (passed and score.invalid_runs):
            raise IntegrityFailure("evaluation invalid count is inconsistent")

    @classmethod
    def _require_valid_record(cls, record: EvaluationRecord) -> ScoreVector:
        if record.status != "valid" or record.score is None or record.artifact_digest is None:
            raise IntegrityFailure(f"evaluation {record.id} is not a durable valid terminal result")
        cls._require_single_evaluation_score(record.score, record.task_id)
        return record.score

    @classmethod
    def _require_aggregate_score(
        cls,
        score: ScoreVector,
        *,
        task_ids: tuple[str, ...],
        repetitions: int,
    ) -> None:
        if set(score.task_passes) != set(task_ids):
            raise IntegrityFailure("aggregate score task identities differ from frozen plan")
        if score.total_runs != len(task_ids) * repetitions:
            raise IntegrityFailure("aggregate score run count differs from frozen plan")
        if score.successful_runs != sum(score.task_passes.values()) * repetitions:
            raise IntegrityFailure("aggregate score success count differs from pass vector")

    def _child_source_hash(self, mutation: MutationRecord) -> str:
        return self.database.organism_source_hash(self._organism_id(mutation))

    @staticmethod
    def _organism_id(mutation: MutationRecord) -> int:
        if mutation.organism_id is None:
            raise RuntimeError("mutation stage requires a child organism")
        return mutation.organism_id

    def _organism_experiment_id(self, organism_id: int) -> int:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT experiment_id FROM organisms WHERE id = ?",
                (organism_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"organism does not exist: {organism_id}")
        return int(row["experiment_id"])

    def _outstanding_mutations(self, experiment_id: int) -> tuple[MutationRecord, ...]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT idempotency_key FROM mutations
                WHERE experiment_id = ? AND stage != 'complete'
                ORDER BY id
                """,
                (experiment_id,),
            ).fetchall()
        records: list[MutationRecord] = []
        for row in rows:
            record = self.database.mutation_by_key(str(row["idempotency_key"]))
            if record is None:  # pragma: no cover - queried immediately above
                raise RuntimeError("outstanding mutation lookup failed")
            records.append(record)
        return tuple(records)

    def _experiment_spec(self, experiment_id: int) -> ExperimentSpec:
        return self._spec_from_manifest(self.database.experiment_manifest(experiment_id))

    @staticmethod
    def _spec_from_manifest(manifest_json: str) -> ExperimentSpec:
        try:
            payload = json.loads(manifest_json)
        except json.JSONDecodeError as error:
            raise ValueError("experiment manifest is not valid JSON") from error
        if not isinstance(payload, dict):
            raise ValueError("experiment manifest must be an object")
        raw_spec = dict(payload)
        raw_max_usd = raw_spec.pop("max_usd", None)
        try:
            max_usd = Decimal(str(raw_max_usd))
        except Exception as error:
            raise ValueError("experiment manifest max_usd is invalid") from error
        spec = ExperimentSpec.model_validate_json(
            json.dumps(raw_spec, sort_keys=True, separators=(",", ":"))
        )
        if spec.canonical_json(max_usd=max_usd) != manifest_json:
            raise ValueError("experiment manifest is not canonical")
        return spec

    def _mutation(self, mutation_id: int) -> MutationRecord:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT idempotency_key FROM mutations WHERE id = ?",
                (mutation_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"mutation does not exist: {mutation_id}")
        mutation = self.database.mutation_by_key(str(row["idempotency_key"]))
        if mutation is None:  # pragma: no cover - fetched immediately above
            raise RuntimeError("mutation lookup failed")
        return mutation

    @staticmethod
    def _result(mutation: MutationRecord) -> IterationResult:
        return IterationResult(
            mutation_id=mutation.id,
            organism_id=mutation.organism_id,
            status=mutation.status,
        )
