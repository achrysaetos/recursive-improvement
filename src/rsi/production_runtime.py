"""Trusted production composition for one evolution runtime."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from secrets import token_hex
from typing import Protocol, cast

from rsi.artifacts import FilesystemArtifactStore, UnsafeSnapshotError
from rsi.budget import BudgetConflict, BudgetExhausted
from rsi.candidate_usage import CandidateUsageAccounting, CandidateUsageError
from rsi.corpus import get_blueprint
from rsi.database import Database
from rsi.docker_executor import (
    CandidateRunSpec,
    DockerExecutionError,
    DockerExecutionResult,
    ScoreRunSpec,
)
from rsi.docker_scorer import DockerScoreRunner, UnsafeScoreInvocation
from rsi.evaluator import BlackBoxEvaluator, TaskEvaluation
from rsi.evolution import (
    EvaluationOutcome,
    EvaluationRequest,
    EvolutionInterrupted,
    IntegrityFailure,
    PreparedChild,
    ProposalRequest,
    SpendLimitReached,
)
from rsi.models import ExperimentSpec, MutationProposal, ScoreVector
from rsi.mutations import MutationRejected
from rsi.source_repository import SourceSnapshot
from rsi.sqlite_budget import SqliteBudgetLedger
from rsi.task_patch import TaskPatchError, apply_task_patch


class _SourceRepository(Protocol):
    def parent_export(self, digest: str) -> AbstractContextManager[Path]: ...

    def prepare_child(
        self,
        *,
        parent_digest: str,
        proposal: MutationProposal,
        expected_parent_id: int,
    ) -> SourceSnapshot: ...

    def materialize(self, digest: str, destination: Path) -> None: ...


class _Improver(Protocol):
    def propose(
        self,
        *,
        call_id: str,
        parent_id: int,
        parent_export: Path,
        development_results: dict[str, object],
        lineage_summary: list[dict[str, object]],
    ) -> MutationProposal: ...


class _Executor(Protocol):
    def execute_candidate(
        self,
        spec: CandidateRunSpec,
        *,
        openai_api_key: str,
        usage_accounting: CandidateUsageAccounting,
    ) -> DockerExecutionResult: ...

    def execute_score(self, spec: ScoreRunSpec) -> DockerExecutionResult: ...


class ProductionEvolutionRuntime:
    """Compose proposal, preparation, solve, patch, scoring, and evidence storage."""

    def __init__(
        self,
        *,
        database: Database,
        experiment_id: int,
        spec: ExperimentSpec,
        max_usd: Decimal,
        manifest_hash: str,
        source_repository: _SourceRepository,
        improver: _Improver,
        executor: _Executor,
        artifact_store: FilesystemArtifactStore,
        corpus_root: Path,
        scratch_root: Path,
        protected_roots: tuple[Path, ...],
        openai_api_key: str,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        token_hex: Callable[[int], str] = token_hex,
    ) -> None:
        if spec.manifest_hash(max_usd=max_usd) != manifest_hash:
            raise ValueError("manifest hash does not match the frozen experiment")
        if not openai_api_key or any(character in openai_api_key for character in "\x00\r\n"):
            raise ValueError("OpenAI API key is invalid")
        self._database = database
        self._experiment_id = experiment_id
        self._spec = spec
        self._max_usd = max_usd
        self._manifest_hash = manifest_hash
        self._source_repository = source_repository
        self._improver = improver
        self._executor = executor
        self._artifact_store = artifact_store
        self._corpus_root = _canonical_directory(corpus_root, label="corpus root")
        self._scratch_root = _canonical_directory(scratch_root, label="scratch root")
        declared_protected_roots = tuple(
            _canonical_directory(root, label="protected root") for root in protected_roots
        )
        if not declared_protected_roots:
            raise ValueError("protected roots must not be empty")
        artifact_root = _canonical_directory(
            artifact_store.root,
            label="artifact store root",
        )
        self._protected_roots = tuple(dict.fromkeys((*declared_protected_roots, artifact_root)))
        if any(_paths_overlap(self._scratch_root, root) for root in self._protected_roots):
            raise ValueError("scratch root must be outside every protected root")
        if not any(
            self._corpus_root == root or self._corpus_root.is_relative_to(root)
            for root in self._protected_roots
        ):
            raise ValueError("corpus root must be protected")
        self._openai_api_key = openai_api_key
        self._clock = clock
        self._token_hex = token_hex

    def propose(self, request: ProposalRequest) -> MutationProposal:
        mutation = self._database.mutation_by_key(request.idempotency_key)
        if (
            mutation is None
            or mutation.id != request.mutation_id
            or mutation.experiment_id != self._experiment_id
            or mutation.experiment_id != request.experiment_id
            or mutation.parent_id != request.parent_id
            or mutation.idempotency_key != request.idempotency_key
            or mutation.stage != "proposing"
            or mutation.status != "active"
        ):
            raise IntegrityFailure("proposal mutation identity does not match active durable state")
        parent_digest = self._database.organism_source_hash(request.parent_id)
        try:
            with self._source_repository.parent_export(parent_digest) as parent_export:
                return self._improver.propose(
                    call_id=request.call_id,
                    parent_id=request.parent_id,
                    parent_export=parent_export,
                    development_results=self._development_results(request.parent_id),
                    lineage_summary=self._lineage_summary(request.parent_id),
                )
        except (SpendLimitReached, EvolutionInterrupted, IntegrityFailure):
            raise
        except BudgetExhausted as error:
            raise SpendLimitReached(str(error)) from error
        except (BudgetConflict, ValueError) as error:
            raise IntegrityFailure(f"mutation proposal integrity failure: {error}") from error
        except Exception as error:
            raise EvolutionInterrupted(
                f"mutation proposal interrupted by {type(error).__name__}"
            ) from error

    def prepare(
        self,
        parent_source_hash: str,
        proposal: MutationProposal,
    ) -> PreparedChild:
        try:
            snapshot = self._source_repository.prepare_child(
                parent_digest=parent_source_hash,
                proposal=proposal,
                expected_parent_id=proposal.parent_id,
            )
        except MutationRejected:
            raise
        return PreparedChild(
            source_hash=snapshot.digest,
            source_artifact_size_bytes=snapshot.size_bytes,
            source_artifact_relative_path=(f"sha256/{snapshot.digest[:2]}/{snapshot.digest}.tar"),
            validation_json=snapshot.validation_json,
        )

    def evaluate(self, request: EvaluationRequest) -> EvaluationOutcome:
        try:
            return self._evaluate(request)
        except (SpendLimitReached, EvolutionInterrupted, IntegrityFailure):
            raise
        except BudgetExhausted as error:
            raise SpendLimitReached(str(error)) from error
        except (
            BudgetConflict,
            CandidateUsageError,
            DockerExecutionError,
            TaskPatchError,
            UnsafeScoreInvocation,
            UnsafeSnapshotError,
            OSError,
            ValueError,
        ) as error:
            raise IntegrityFailure(f"evaluation integrity failure: {error}") from error

    def _evaluate(self, request: EvaluationRequest) -> EvaluationOutcome:
        if request.task_id not in self._spec.task_ids[request.split]:
            raise IntegrityFailure("evaluation task is not in the frozen split")
        if request.evaluation_id <= 0 or request.organism_id <= 0:
            raise IntegrityFailure("evaluation identity must be positive")
        task_source = _canonical_task_source(
            self._corpus_root,
            request.task_id,
        )
        ledger = SqliteBudgetLedger(
            database=self._database,
            experiment_id=self._experiment_id,
            phase="candidate",
            provider="openai",
            organism_id=request.organism_id,
        )
        committed_before = ledger.committed_usd
        usage_accounting = CandidateUsageAccounting(ledger=ledger)

        with tempfile.TemporaryDirectory(
            prefix=f"evaluation-{request.evaluation_id}-",
            dir=self._scratch_root,
        ) as temporary:
            workspace = Path(temporary).resolve(strict=True)
            _require_disposable(workspace, protected_roots=self._protected_roots)
            solve_task = workspace / "solve-task"
            organism = workspace / "organism"
            clean_score = workspace / "clean-score"
            driver_root = workspace / "trusted-drivers"
            driver_root.mkdir(mode=0o700)
            apply_task_patch(task_source, "", solve_task)
            self._source_repository.materialize(request.source_hash, organism)
            _require_disposable(solve_task, protected_roots=self._protected_roots)
            _require_disposable(organism, protected_roots=self._protected_roots)

            candidate_spec = self._candidate_spec(
                request=request,
                organism=organism,
                task=solve_task,
                remaining_usd=ledger.remaining_usd,
            )
            result = self._executor.execute_candidate(
                candidate_spec,
                openai_api_key=self._openai_api_key,
                usage_accounting=usage_accounting,
            )
            _require_completed_solve(result)
            apply_task_patch(task_source, result.stdout, clean_score)
            _require_disposable(clean_score, protected_roots=self._protected_roots)
            task_evaluation = self._score(
                clean_checkout=clean_score,
                driver_root=driver_root,
                request=request,
            )
            if task_evaluation.status == "invalid":
                raise IntegrityFailure(f"invalid trusted score: {task_evaluation.reason}")
            committed_after = ledger.committed_usd
            cost = committed_after - committed_before
            if not cost.is_finite() or cost < 0:
                raise IntegrityFailure("candidate usage produced an invalid cost")
            score = ScoreVector(
                successful_runs=int(task_evaluation.passed),
                total_runs=1,
                invalid_runs=0,
                task_passes={request.task_id: task_evaluation.passed},
                usd_cost=cost,
                wall_seconds=result.wall_seconds,
            )
            evidence = _evaluation_evidence(
                request=request,
                task_evaluation=task_evaluation,
                score=score,
            )
            artifact = self._artifact_store.put_bytes(evidence, suffix=".json")
            relative = artifact.path.resolve(strict=True).relative_to(
                self._artifact_store.root.resolve(strict=True)
            )
            return EvaluationOutcome(
                score=score,
                artifact_digest=artifact.digest,
                artifact_kind="evaluation-result",
                artifact_size_bytes=artifact.size_bytes,
                artifact_relative_path=relative.as_posix(),
                detail="trusted isolated evaluation completed",
            )

    def _candidate_spec(
        self,
        *,
        request: EvaluationRequest,
        organism: Path,
        task: Path,
        remaining_usd: Decimal,
    ) -> CandidateRunSpec:
        run_token = self._token_hex(32)
        ownership_nonce = self._token_hex(16)
        if len(run_token) != 64 or any(
            character not in "0123456789abcdef" for character in run_token
        ):
            raise IntegrityFailure("run token factory did not return random 64-hex")
        if len(ownership_nonce) != 32 or any(
            character not in "0123456789abcdef" for character in ownership_nonce
        ):
            raise IntegrityFailure("ownership nonce factory did not return random 32-hex")
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise IntegrityFailure("runtime clock must be timezone-aware")
        network_index = request.evaluation_id % 65_536
        second = network_index // 256
        third = network_index % 256
        pricing = next(
            snapshot
            for snapshot in self._spec.pricing
            if snapshot.model == self._spec.candidate_model
        )
        return CandidateRunSpec(
            run_id=f"eval-{request.evaluation_id}",
            solve_image=self._spec.image_digests["solve"],
            gateway_image=self._spec.image_digests["gateway"],
            organism_dir=organism,
            task_dir=task,
            run_token=run_token,
            model=self._spec.candidate_model,
            reasoning_effort=self._spec.candidate_reasoning_effort,
            limits=self._spec.resource_limits,
            manifest_hash=self._manifest_hash,
            lease_expires_at=now.astimezone(UTC)
            + timedelta(seconds=self._spec.resource_limits.wall_seconds + 30),
            solve_subnet=f"10.{second}.{third}.0/24",
            candidate_ip=f"10.{second}.{third}.3",
            ownership_nonce=ownership_nonce,
            max_usd=remaining_usd,
            pricing=pricing,
        )

    def _score(
        self,
        *,
        clean_checkout: Path,
        driver_root: Path,
        request: EvaluationRequest,
    ) -> TaskEvaluation:
        runner = DockerScoreRunner(
            executor=self._executor,
            score_image=self._spec.image_digests["score"],
            clean_checkout=clean_checkout,
            driver_root=driver_root,
            limits=get_blueprint(request.task_id).limits,
        )
        evaluator = BlackBoxEvaluator(runner=runner, driver_root=driver_root)
        return evaluator.evaluate_task(
            candidate_root=clean_checkout,
            blueprint=get_blueprint(request.task_id),
            case_set=request.case_set,
        )

    def _development_results(self, parent_id: int) -> dict[str, object]:
        records = self._database.evaluation_records(
            experiment_id=self._experiment_id,
            organism_id=parent_id,
            split="development",
            purpose="development",
            case_set="hidden",
        )
        return {
            "organism_id": parent_id,
            "evaluations": [
                {
                    "repetition": record.repetition,
                    "score": (
                        None if record.score is None else record.score.model_dump(mode="json")
                    ),
                    "status": record.status,
                    "task_id": record.task_id,
                }
                for record in records
            ],
        }

    def _lineage_summary(self, parent_id: int) -> list[dict[str, object]]:
        lineage: list[dict[str, object]] = []
        current: int | None = parent_id
        with self._database.connect() as connection:
            while current is not None:
                row = connection.execute(
                    """
                    SELECT id, parent_id, development_score_json
                    FROM organisms
                    WHERE id = ? AND experiment_id = ?
                    """,
                    (current, self._experiment_id),
                ).fetchone()
                if row is None:
                    raise IntegrityFailure("parent lineage is incomplete")
                mutation = connection.execute(
                    "SELECT hypothesis FROM mutations WHERE organism_id = ?",
                    (current,),
                ).fetchone()
                score_document = row["development_score_json"]
                lineage.append(
                    {
                        "development_score": (
                            None
                            if score_document is None
                            else cast(
                                dict[str, object],
                                json.loads(str(score_document)),
                            )
                        ),
                        "hypothesis": (
                            "baseline" if mutation is None else str(mutation["hypothesis"])
                        ),
                        "organism_id": int(row["id"]),
                        "parent_id": (None if row["parent_id"] is None else int(row["parent_id"])),
                    }
                )
                current = None if row["parent_id"] is None else int(row["parent_id"])
        lineage.reverse()
        return lineage


def _require_completed_solve(result: DockerExecutionResult) -> None:
    if result.cleanup_errors:
        raise IntegrityFailure("candidate cleanup failed")
    if (
        result.status != "completed"
        or result.returncode != 0
        or result.timed_out
        or result.output_limited
    ):
        raise IntegrityFailure("candidate solve did not complete cleanly")
    if result.stderr:
        raise IntegrityFailure("candidate solve emitted unexpected stderr")


def _evaluation_evidence(
    *,
    request: EvaluationRequest,
    task_evaluation: TaskEvaluation,
    score: ScoreVector,
) -> bytes:
    document = {
        "case_set": request.case_set,
        "evaluation_id": request.evaluation_id,
        "organism_id": request.organism_id,
        "purpose": request.purpose,
        "repetition": request.repetition,
        "schema_version": 1,
        "score": score.model_dump(mode="json"),
        "source_hash": request.source_hash,
        "split": request.split,
        "task_evaluation": asdict(task_evaluation),
        "task_id": request.task_id,
    }
    return (
        json.dumps(document, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _canonical_directory(path: Path, *, label: str) -> Path:
    unresolved = path.expanduser().absolute()
    if unresolved.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    try:
        resolved = unresolved.resolve(strict=True)
    except OSError as error:
        raise ValueError(f"{label} does not exist") from error
    if resolved != unresolved or not resolved.is_dir():
        raise ValueError(f"{label} must be a canonical directory")
    return resolved


def _canonical_task_source(corpus_root: Path, task_id: str) -> Path:
    candidate = corpus_root / task_id / "candidate"
    resolved = _canonical_directory(candidate, label="task source")
    if not resolved.is_relative_to(corpus_root):
        raise IntegrityFailure("task source escapes the protected corpus")
    return resolved


def _require_disposable(path: Path, *, protected_roots: tuple[Path, ...]) -> None:
    resolved = path.resolve(strict=True)
    if any(_paths_overlap(resolved, root) for root in protected_roots):
        raise IntegrityFailure("candidate mount overlaps a protected root")


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)
