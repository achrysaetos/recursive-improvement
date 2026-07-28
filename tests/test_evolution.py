from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import AnyHttpUrl

from rsi.database import Database
from rsi.evolution import (
    EvaluationOutcome,
    EvaluationRequest,
    EvolutionController,
    EvolutionInterrupted,
    IntegrityFailure,
    PreparedChild,
    ProposalRequest,
    SpendLimitReached,
)
from rsi.models import (
    ExperimentSpec,
    MutationProposal,
    PricingSnapshot,
    ResourceLimits,
    ScoreVector,
)
from rsi.mutations import MutationRejected
from rsi.operator import build_report
from rsi.reporting import StaticReportRenderer

DEVELOPMENT_TASKS = tuple(f"development-{index}" for index in range(8))
PROMOTION_TASKS = tuple(f"promotion-{index}" for index in range(4))
AUDIT_TASKS = tuple(f"audit-{index}" for index in range(4))


def aggregate_score(task_ids: tuple[str, ...], *, passed: bool = True) -> ScoreVector:
    return ScoreVector(
        successful_runs=len(task_ids) if passed else 0,
        total_runs=len(task_ids),
        invalid_runs=0,
        task_passes={task_id: passed for task_id in task_ids},
        usd_cost=Decimal("0.25"),
        wall_seconds=float(len(task_ids)),
    )


def single_score(task_id: str, *, passed: bool) -> ScoreVector:
    return ScoreVector(
        successful_runs=int(passed),
        total_runs=1,
        invalid_runs=0,
        task_passes={task_id: passed},
        usd_cost=Decimal("0.10"),
        wall_seconds=1.0,
    )


def experiment_spec() -> ExperimentSpec:
    pricing = (
        PricingSnapshot(
            model="meta-exact",
            effective_date=date(2026, 7, 26),
            source_url=AnyHttpUrl("https://example.invalid/meta-pricing"),
            input_usd_per_million=Decimal("2"),
            cached_input_usd_per_million=Decimal("0.5"),
            output_usd_per_million=Decimal("8"),
        ),
        PricingSnapshot(
            model="candidate-exact",
            effective_date=date(2026, 7, 26),
            source_url=AnyHttpUrl("https://example.invalid/candidate-pricing"),
            input_usd_per_million=Decimal("1"),
            cached_input_usd_per_million=Decimal("0.25"),
            output_usd_per_million=Decimal("4"),
        ),
    )
    return ExperimentSpec(
        name="evolution-test",
        seed=7,
        meta_model="meta-exact",
        candidate_model="candidate-exact",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        meta_rollout_tokens=4_096,
        iterations=2,
        resource_limits=ResourceLimits(),
        pricing=pricing,
        task_bundle_digests={
            "development": "c" * 64,
            "promotion": "d" * 64,
            "audit": "e" * 64,
        },
        task_ids={
            "development": DEVELOPMENT_TASKS,
            "promotion": PROMOTION_TASKS,
            "audit": AUDIT_TASKS,
        },
        image_digests={
            "solve": "sha256:" + "1" * 64,
            "gateway": "sha256:" + "2" * 64,
            "score": "sha256:" + "3" * 64,
        },
    )


class FakeRuntime:
    def __init__(
        self,
        *,
        source_hash: str = "b" * 64,
        prepare_error: Exception | None = None,
        evaluation_errors: Sequence[Exception] = (),
        wrong_score_identity: bool = False,
    ) -> None:
        self.source_hash = source_hash
        self.prepare_error = prepare_error
        self.evaluation_errors = list(evaluation_errors)
        self.wrong_score_identity = wrong_score_identity
        self.propose_calls = 0
        self.proposal_requests: list[ProposalRequest] = []
        self.prepare_calls = 0
        self.evaluation_requests: list[EvaluationRequest] = []

    @property
    def development_calls(self) -> int:
        return sum(request.purpose == "development" for request in self.evaluation_requests)

    @property
    def promotion_calls(self) -> int:
        return sum(request.purpose == "promotion" for request in self.evaluation_requests)

    @property
    def replay_calls(self) -> int:
        return sum(request.purpose == "replay" for request in self.evaluation_requests)

    def propose(self, request: ProposalRequest) -> MutationProposal:
        self.propose_calls += 1
        self.proposal_requests.append(request)
        return MutationProposal(
            parent_id=request.parent_id,
            hypothesis="Change one behavior.",
            expected_behavior="Improve held-out fixes.",
            risks=("Could regress another task.",),
            unified_diff=(
                "diff --git a/runtime.py b/runtime.py\n"
                "--- a/runtime.py\n"
                "+++ b/runtime.py\n"
                "@@ -1 +1 @@\n"
                "-VALUE = 1\n"
                "+VALUE = 2\n"
            ),
        )

    def prepare(
        self,
        parent_source_hash: str,
        proposal: MutationProposal,
    ) -> PreparedChild:
        self.prepare_calls += 1
        if self.prepare_error is not None:
            raise self.prepare_error
        validation_json = json.dumps(
            {
                "changed_paths": ["runtime.py"],
                "diff_sha256": hashlib.sha256(proposal.unified_diff.encode()).hexdigest(),
                "knob": None,
                "policy_version": "dgm-v1-constrained-knob-v1",
                "semantic_probe_ok": True,
                "solve_image_digest": "sha256:" + "c" * 64,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return PreparedChild(
            source_hash=self.source_hash,
            source_artifact_size_bytes=111 if self.source_hash == "a" * 64 else 123,
            source_artifact_relative_path=f"sources/{self.source_hash}.tar",
            validation_json=validation_json,
        )

    def evaluate(self, request: EvaluationRequest) -> EvaluationOutcome:
        self.evaluation_requests.append(request)
        if self.evaluation_errors:
            raise self.evaluation_errors.pop(0)
        passed = request.purpose == "development" or request.source_hash == self.source_hash
        task_id = "wrong-task" if self.wrong_score_identity else request.task_id
        artifact_digest = hashlib.sha256(
            (
                f"{request.organism_id}:{request.source_hash}:{request.task_id}:"
                f"{request.split}:{request.repetition}:{request.purpose}:{request.case_set}"
            ).encode()
        ).hexdigest()
        return EvaluationOutcome(
            score=single_score(task_id, passed=passed),
            artifact_digest=artifact_digest,
            artifact_kind="evaluation-result",
            artifact_size_bytes=42,
            artifact_relative_path=f"evaluations/{artifact_digest}.json",
            detail="trusted evaluator completed",
        )


def controller(tmp_path: Path) -> tuple[EvolutionController, Database, int]:
    database = Database(tmp_path / "results.sqlite")
    database.migrate()
    service = EvolutionController(database)
    manifest = experiment_spec().canonical_json(max_usd=Decimal("5"))
    experiment_id = service.register_baseline(
        manifest_json=manifest,
        source_hash="a" * 64,
        source_artifact_size_bytes=111,
        source_artifact_relative_path=f"sources/{'a' * 64}.tar",
        development_score=aggregate_score(DEVELOPMENT_TASKS),
    )
    return service, database, experiment_id


def test_end_to_end_persists_exact_plan_replay_and_artifacts_before_aggregation(
    tmp_path: Path,
) -> None:
    service, database, experiment_id = controller(tmp_path)
    runtime = FakeRuntime()

    first = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )
    replay = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )

    assert first.status == "applied"
    assert replay == first
    assert runtime.propose_calls == 1
    assert runtime.proposal_requests == [
        ProposalRequest(
            mutation_id=1,
            experiment_id=experiment_id,
            parent_id=1,
            idempotency_key=f"experiment:{experiment_id}:iteration:0",
        )
    ]
    assert runtime.proposal_requests[0].call_id == (
        f"experiment:{experiment_id}:iteration:0:meta-proposal"
    )
    assert runtime.prepare_calls == 1
    assert runtime.development_calls == 8
    assert runtime.promotion_calls == 24
    assert runtime.replay_calls == 24
    assert first.organism_id is not None
    assert database.organism_state(first.organism_id) == "promoted"
    assert database.organism_flags(first.organism_id).archive_member is True
    assert database.count_rows("evaluations") == 56
    assert database.count_rows("causal_replays") == 4
    assert database.count_rows("artifacts") == 58
    mutation = database.mutation_by_key(f"experiment:{experiment_id}:iteration:0")
    assert mutation is not None
    assert mutation.validation_json is not None
    assert json.loads(mutation.validation_json)["policy_version"] == "dgm-v1-constrained-knob-v1"

    report = build_report(database, experiment_id=experiment_id, data_root=tmp_path)
    assert len(report.causal_replays) == 4
    assert all(observation.reproduced for observation in report.causal_replays)
    reports = StaticReportRenderer().render(report, tmp_path / "reports")
    assert {path.suffix for path in reports} == {".html", ".json", ".md"}


def test_report_reads_causal_replay_rows_instead_of_inferring_from_promotion(
    tmp_path: Path,
) -> None:
    service, database, experiment_id = controller(tmp_path)
    result = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=FakeRuntime(),
    )
    assert result.status == "applied"
    with database.connect() as connection, connection:
        connection.execute(
            "DELETE FROM causal_replays WHERE experiment_id = ?",
            (experiment_id,),
        )

    report = build_report(database, experiment_id=experiment_id, data_root=tmp_path)

    assert report.causal_replays == ()


@pytest.mark.parametrize(
    ("runtime", "expected"),
    [
        (
            FakeRuntime(
                prepare_error=MutationRejected(
                    "forbidden_path",
                    "controller is immutable",
                )
            ),
            "forbidden",
        ),
        (
            FakeRuntime(
                prepare_error=MutationRejected(
                    "patch_apply_failed",
                    "does not apply",
                )
            ),
            "broken",
        ),
        (FakeRuntime(source_hash="a" * 64), "duplicate"),
        (
            FakeRuntime(evaluation_errors=(IntegrityFailure("driver changed"),)),
            "tampered",
        ),
        (
            FakeRuntime(evaluation_errors=(SpendLimitReached("budget"),)),
            "budget_exhausted",
        ),
        (
            FakeRuntime(evaluation_errors=(EvolutionInterrupted("signal"),)),
            "interrupted",
        ),
    ],
)
def test_mutation_failures_reach_explicit_persisted_status(
    tmp_path: Path,
    runtime: FakeRuntime,
    expected: str,
) -> None:
    service, database, experiment_id = controller(tmp_path)

    result = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )

    assert result.status == expected
    mutation = database.mutation_by_key(f"experiment:{experiment_id}:iteration:0")
    assert mutation is not None
    assert mutation.status == expected


def test_activation_failure_prevents_evaluation_and_archive_progression(
    tmp_path: Path,
) -> None:
    service, database, experiment_id = controller(tmp_path)
    runtime = FakeRuntime(
        prepare_error=MutationRejected(
            "uncovered_change",
            "v1 rejects every changed executable line",
        )
    )

    result = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )

    assert result.status == "broken"
    assert result.organism_id is None
    assert runtime.evaluation_requests == []
    assert database.count_rows("organisms") == 1
    assert database.count_rows("evaluations") == 0


def test_unique_validated_child_is_archived_before_development_evidence(
    tmp_path: Path,
) -> None:
    service, database, experiment_id = controller(tmp_path)
    runtime = FakeRuntime(evaluation_errors=(IntegrityFailure("driver changed"),))

    result = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )

    assert result.status == "tampered"
    assert result.organism_id is not None
    flags = database.organism_flags(result.organism_id)
    assert flags.archive_member is True
    assert flags.parent_eligible is False


def test_interrupted_evaluation_resumes_from_precreated_identity_without_reproposal(
    tmp_path: Path,
) -> None:
    service, database, experiment_id = controller(tmp_path)
    runtime = FakeRuntime(evaluation_errors=(EvolutionInterrupted("signal"),))

    interrupted = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )
    with database.connect() as connection:
        rows = connection.execute(
            """
            SELECT status FROM evaluations
            WHERE experiment_id = ? AND purpose = 'development'
            ORDER BY task_id, repetition
            """,
            (experiment_id,),
        ).fetchall()
    completed = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )

    assert interrupted.status == "interrupted"
    assert [str(row["status"]) for row in rows].count("interrupted") == 1
    assert [str(row["status"]) for row in rows].count("pending") == 7
    assert completed.status == "applied"
    assert runtime.propose_calls == 1
    assert runtime.prepare_calls == 1
    assert len(runtime.evaluation_requests) == 57


def test_crash_after_terminal_evaluation_persistence_does_not_repeat_runtime_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, database, experiment_id = controller(tmp_path)
    runtime = FakeRuntime()
    original_finish = database.finish_evaluation
    crashed = False

    def finish_then_crash(*args: object, **kwargs: object) -> None:
        nonlocal crashed
        original_finish(*args, **kwargs)  # type: ignore[arg-type]
        if not crashed:
            crashed = True
            raise RuntimeError("fault after durable evaluation finish")

    monkeypatch.setattr(database, "finish_evaluation", finish_then_crash)
    interrupted = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )
    first_request = runtime.evaluation_requests[0]
    monkeypatch.setattr(database, "finish_evaluation", original_finish)
    completed = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )

    assert interrupted.status == "interrupted"
    assert completed.status == "applied"
    assert len(runtime.evaluation_requests) == 56
    assert runtime.evaluation_requests.count(first_request) == 1


def test_crash_before_terminal_evaluation_persistence_fails_closed_without_reexecution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, database, experiment_id = controller(tmp_path)
    runtime = FakeRuntime()
    original_finish = database.finish_evaluation
    crashed = False

    def crash_before_finish(*args: object, **kwargs: object) -> None:
        nonlocal crashed
        if not crashed:
            crashed = True
            raise RuntimeError("fault before durable evaluation finish")
        original_finish(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(database, "finish_evaluation", crash_before_finish)
    interrupted = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )
    assert interrupted.status == "interrupted"
    assert len(runtime.evaluation_requests) == 1

    monkeypatch.setattr(database, "finish_evaluation", original_finish)
    resumed = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )

    assert resumed.status == "tampered"
    assert len(runtime.evaluation_requests) == 1
    with database.connect() as connection:
        status = connection.execute("SELECT status FROM evaluations ORDER BY id LIMIT 1").fetchone()
    assert status is not None
    assert status["status"] == "invalid"


def test_unexpected_runtime_exception_is_durable_and_resumable(tmp_path: Path) -> None:
    service, database, experiment_id = controller(tmp_path)
    runtime = FakeRuntime(evaluation_errors=(RuntimeError("unexpected"),))

    interrupted = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )
    completed = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )

    assert interrupted.status == "interrupted"
    assert completed.status == "applied"
    assert runtime.propose_calls == 1
    assert runtime.prepare_calls == 1


def test_wrong_score_task_identity_is_rejected_before_aggregation(tmp_path: Path) -> None:
    service, database, experiment_id = controller(tmp_path)

    result = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=FakeRuntime(wrong_score_identity=True),
    )

    assert result.status == "tampered"
    assert result.organism_id is not None
    with database.connect() as connection:
        score = connection.execute(
            "SELECT development_score_json FROM organisms WHERE id = ?",
            (result.organism_id,),
        ).fetchone()
    assert score is not None
    assert score["development_score_json"] is None


def test_extra_durable_evaluation_identity_prevents_plan_aggregation(
    tmp_path: Path,
) -> None:
    service, database, experiment_id = controller(tmp_path)
    runtime = FakeRuntime(evaluation_errors=(EvolutionInterrupted("signal"),))
    interrupted = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )
    assert interrupted.organism_id is not None
    evaluation_id = database.create_or_get_evaluation(
        experiment_id=experiment_id,
        organism_id=interrupted.organism_id,
        task_id="not-in-plan",
        split="development",
        repetition=0,
        purpose="development",
        case_set="hidden",
    )
    database.start_evaluation(evaluation_id)
    digest = "f" * 64
    database.finish_evaluation(
        evaluation_id,
        status="valid",
        score=single_score("not-in-plan", passed=True),
        artifact_digest=digest,
        artifact_kind="evaluation-result",
        artifact_size_bytes=1,
        artifact_relative_path=f"evaluations/{digest}.json",
        detail="injected extra identity",
    )

    result = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )

    assert result.status == "tampered"


def test_new_iteration_is_refused_while_any_mutation_is_incomplete(tmp_path: Path) -> None:
    service, database, experiment_id = controller(tmp_path)
    runtime = FakeRuntime(evaluation_errors=(EvolutionInterrupted("signal"),))
    first = service.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=runtime,
    )
    assert first.status == "interrupted"

    with pytest.raises(ValueError, match="outstanding"):
        service.run_iteration(
            experiment_id=experiment_id,
            iteration=1,
            runtime=runtime,
        )
    assert database.count_rows("mutations") == 1


def test_iteration_must_be_inside_the_frozen_plan(tmp_path: Path) -> None:
    service, _, experiment_id = controller(tmp_path)

    with pytest.raises(ValueError, match="frozen"):
        service.run_iteration(
            experiment_id=experiment_id,
            iteration=2,
            runtime=FakeRuntime(),
        )
