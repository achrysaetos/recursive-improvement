from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import AnyHttpUrl

from rsi.application import ExperimentApplication
from rsi.database import Database
from rsi.evolution import (
    EvaluationOutcome,
    EvaluationRequest,
    EvolutionController,
    EvolutionInterrupted,
    PreparedChild,
    ProposalRequest,
)
from rsi.models import (
    ExperimentSpec,
    MutationProposal,
    PricingSnapshot,
    ResourceLimits,
    ScoreVector,
)
from rsi.operator import ExperimentContext, build_report, inspection
from rsi.source_repository import SourceSnapshot

DEVELOPMENT_TASKS = tuple(f"development-{index}" for index in range(8))
PROMOTION_TASKS = tuple(f"promotion-{index}" for index in range(4))
AUDIT_TASKS = tuple(f"audit-{index}" for index in range(4))


def _spec() -> ExperimentSpec:
    prices = (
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
        name="application-test",
        seed=7,
        meta_model="meta-exact",
        candidate_model="candidate-exact",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        meta_rollout_tokens=4_096,
        iterations=2,
        resource_limits=ResourceLimits(),
        pricing=prices,
        task_bundle_digests={
            "development": "a" * 64,
            "promotion": "b" * 64,
            "audit": "c" * 64,
        },
        task_ids={
            "development": DEVELOPMENT_TASKS,
            "promotion": PROMOTION_TASKS,
            "audit": AUDIT_TASKS,
        },
        image_digests={
            "solve": "sha256:" + "d" * 64,
            "gateway": "sha256:" + "e" * 64,
            "score": "sha256:" + "f" * 64,
        },
    )


def _context(*, experiment_id: int | None = None, status: str = "new") -> ExperimentContext:
    spec = _spec()
    manifest = spec.canonical_json(max_usd=Decimal("5"))
    return ExperimentContext(
        experiment_id=experiment_id,
        status=status,
        spec=spec,
        max_usd=Decimal("5"),
        manifest_hash=hashlib.sha256(manifest.encode()).hexdigest(),
        manifest_json=manifest,
    )


def _single_score(task_id: str, *, passed: bool = True) -> ScoreVector:
    return ScoreVector(
        successful_runs=int(passed),
        total_runs=1,
        invalid_runs=0,
        task_passes={task_id: passed},
        usd_cost=Decimal("0.01"),
        wall_seconds=0.1,
    )


class FakeSourceRepository:
    def __init__(self) -> None:
        self.calls = 0

    def create_baseline(self) -> SourceSnapshot:
        self.calls += 1
        return SourceSnapshot(digest="1" * 64, size_bytes=123)


class DeterministicRuntime:
    def __init__(self, database: Database) -> None:
        self.database = database
        self.proposals = 0
        self.prepares = 0
        self.requests: list[EvaluationRequest] = []
        self.errors: list[Exception] = []
        self.baseline_plan_was_durable = False

    def propose(self, request: ProposalRequest) -> MutationProposal:
        self.proposals += 1
        return MutationProposal(
            parent_id=request.parent_id,
            hypothesis="Change one prompt behavior.",
            expected_behavior="Solve one more held-out case.",
            risks=("May not generalize.",),
            unified_diff=(
                "diff --git a/prompts.py b/prompts.py\n"
                "--- a/prompts.py\n"
                "+++ b/prompts.py\n"
                "@@ -1 +1 @@\n"
                "-old\n"
                "+new\n"
            ),
        )

    def prepare(
        self,
        parent_source_hash: str,
        proposal: MutationProposal,
    ) -> PreparedChild:
        del parent_source_hash, proposal
        self.prepares += 1
        digest = f"{self.prepares + 1:064x}"
        proposal_diff = (
            "diff --git a/prompts.py b/prompts.py\n"
            "--- a/prompts.py\n"
            "+++ b/prompts.py\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n"
        )
        return PreparedChild(
            source_hash=digest,
            source_artifact_size_bytes=100 + self.prepares,
            source_artifact_relative_path=f"sha256/{digest[:2]}/{digest}.tar",
            validation_json=json.dumps(
                {
                    "changed_paths": ["prompts.py"],
                    "diff_sha256": hashlib.sha256(proposal_diff.encode()).hexdigest(),
                    "knob": None,
                    "policy_version": "dgm-v1-constrained-knob-v1",
                    "semantic_probe_ok": True,
                    "solve_image_digest": "sha256:" + "d" * 64,
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
        )

    def evaluate(self, request: EvaluationRequest) -> EvaluationOutcome:
        if request.purpose == "development" and not self.requests:
            with self.database.connect() as connection:
                plan_size = int(
                    connection.execute(
                        """
                        SELECT COUNT(*) FROM evaluations
                        WHERE experiment_id = ? AND organism_id = ?
                          AND split = 'development' AND purpose = 'development'
                        """,
                        (request.evaluation_id and 1, request.organism_id),
                    ).fetchone()[0]
                )
                baseline = connection.execute(
                    """
                    SELECT state, archive_member, parent_eligible
                    FROM organisms WHERE id = ?
                    """,
                    (request.organism_id,),
                ).fetchone()
            self.baseline_plan_was_durable = (
                plan_size == 8
                and baseline is not None
                and baseline["state"] == "proposed"
                and baseline["archive_member"] == 0
                and baseline["parent_eligible"] == 0
            )
        self.requests.append(request)
        if self.errors:
            raise self.errors.pop(0)
        passed = not (
            request.source_hash != "1" * 64
            and (
                (request.purpose == "promotion" and request.task_id == "promotion-0")
                or (request.purpose == "audit" and request.task_id == "audit-0")
            )
        )
        digest = hashlib.sha256(
            (
                f"{request.evaluation_id}:{request.organism_id}:{request.task_id}:"
                f"{request.split}:{request.repetition}:{request.purpose}:{request.case_set}"
            ).encode()
        ).hexdigest()
        return EvaluationOutcome(
            score=_single_score(request.task_id, passed=passed),
            artifact_digest=digest,
            artifact_kind="evaluation-result",
            artifact_size_bytes=42,
            artifact_relative_path=f"evaluations/{digest}.json",
            detail="deterministic evaluation completed",
        )


def _application(
    tmp_path: Path,
) -> tuple[ExperimentApplication, Database, DeterministicRuntime, FakeSourceRepository]:
    database = Database(tmp_path / "results.sqlite")
    database.migrate()
    runtime = DeterministicRuntime(database)
    source_repository = FakeSourceRepository()
    application = ExperimentApplication(
        database=database,
        controller=EvolutionController(database),
        source_repository=source_repository,
        runtime_factory=lambda _context, _experiment_id: runtime,
    )
    return application, database, runtime, source_repository


def test_baseline_persists_frozen_plan_before_work_and_enables_only_after_aggregate(
    tmp_path: Path,
) -> None:
    application, database, runtime, source_repository = _application(tmp_path)

    experiment_id = application.baseline(_context())
    replayed_id = application.baseline(_context())

    assert replayed_id == experiment_id
    assert source_repository.calls == 1
    assert runtime.baseline_plan_was_durable is True
    assert len(runtime.requests) == 8
    assert {request.task_id for request in runtime.requests} == set(DEVELOPMENT_TASKS)
    assert database.count_rows("evaluations") == 8
    assert database.count_rows("artifacts") == 9
    with database.connect() as connection:
        baseline = connection.execute(
            """
            SELECT state, archive_member, parent_eligible, development_score_json
            FROM organisms WHERE experiment_id = ? AND parent_id IS NULL
            """,
            (experiment_id,),
        ).fetchone()
    assert baseline is not None
    assert tuple(baseline[:3]) == ("archived", 1, 1)
    assert baseline["development_score_json"] is not None


def test_evolve_runs_contiguous_iterations_and_closes_exactly_once(tmp_path: Path) -> None:
    application, database, runtime, _ = _application(tmp_path)
    experiment_id = application.baseline(_context())
    context = _context(experiment_id=experiment_id, status="open")

    results = application.evolve(context, iterations=2)
    database.close_experiment(experiment_id, expected_iterations=2)

    assert [result.status for result in results] == ["applied", "applied"]
    assert runtime.proposals == 2
    with database.connect() as connection:
        iterations = connection.execute(
            "SELECT iteration FROM mutations ORDER BY iteration"
        ).fetchall()
        status = connection.execute(
            "SELECT status FROM experiments WHERE id = ?",
            (experiment_id,),
        ).fetchone()
        closes = int(
            connection.execute(
                """
                SELECT COUNT(*) FROM experiment_transitions
                WHERE experiment_id = ? AND to_status = 'closed'
                """,
                (experiment_id,),
            ).fetchone()[0]
        )
    assert [row["iteration"] for row in iterations] == [0, 1]
    assert status is not None and status["status"] == "closed"
    assert closes == 1
    with pytest.raises(ValueError, match="open"):
        application.baseline(_context())

    inspected = inspection(database, experiment_id)
    assert inspected["mutations"][0]["proposal"]["parent_id"] == 1  # type: ignore[index]
    assert inspected["mutations"][0]["selection"]["organism_id"] == 1  # type: ignore[index]
    assert (
        inspected["mutations"][0]["validation"]["policy_version"]  # type: ignore[index]
        == "dgm-v1-constrained-knob-v1"
    )
    evidence = inspected["evaluations"][0]  # type: ignore[index]
    assert evidence["purpose"] == "development"
    assert evidence["case_set"] == "hidden"
    assert evidence["artifact_kind"] == "evaluation-result"
    assert evidence["artifact_relative_path"].startswith("evaluations/")

    report = build_report(database, experiment_id=experiment_id, data_root=tmp_path)
    assert report.mutations[0].proposal["parent_id"] == 1
    assert report.mutations[0].selection["organism_id"] == 1
    assert report.mutations[0].validation is not None
    assert report.evaluation_evidence[0].artifact_kind == "evaluation-result"
    assert report.transitions
    assert report.model_calls == ()
    assert all(
        not regression.startswith("development-")
        for summary in report.evaluations
        if summary.split == "promotion"
        for regression in summary.regressions
    )


def test_resume_advances_only_the_single_outstanding_iteration(tmp_path: Path) -> None:
    application, database, runtime, _ = _application(tmp_path)
    experiment_id = application.baseline(_context())
    context = _context(experiment_id=experiment_id, status="open")
    runtime.errors.append(EvolutionInterrupted("operator interrupted"))

    interrupted = application.evolve(context, iterations=1)
    resumed = application.resume(context)

    assert [result.status for result in interrupted] == ["interrupted"]
    assert resumed.status == "applied"
    assert runtime.proposals == 1
    with database.connect() as connection:
        rows = connection.execute("SELECT iteration FROM mutations ORDER BY iteration").fetchall()
    assert [row["iteration"] for row in rows] == [0]


def test_audit_precreates_baseline_first_exact_plan_and_changes_no_evolution_state(
    tmp_path: Path,
) -> None:
    application, database, runtime, _ = _application(tmp_path)
    experiment_id = application.baseline(_context())
    intermediary_id = database.create_organism(
        experiment_id,
        "8" * 64,
        1,
        "rejected",
    )
    candidate_id = database.create_organism(
        experiment_id,
        "9" * 64,
        intermediary_id,
        "promoted",
    )
    with database.connect() as connection, connection:
        connection.execute(
            "UPDATE experiments SET status = 'closed' WHERE id = ?",
            (experiment_id,),
        )
    context = replace(_context(experiment_id=experiment_id), status="closed")
    with database.connect() as connection:
        flags_before = connection.execute(
            """
            SELECT id, state, archive_member, parent_eligible
            FROM organisms ORDER BY id
            """
        ).fetchall()
        promotions_before = connection.execute("SELECT * FROM promotions ORDER BY id").fetchall()

    application.audit(context, candidate_id=candidate_id)
    application.audit(context, candidate_id=candidate_id)

    audit_requests = [request for request in runtime.requests if request.purpose == "audit"]
    assert len(audit_requests) == 8
    assert [request.organism_id for request in audit_requests[:4]] == [1] * 4
    assert [request.organism_id for request in audit_requests[4:]] == [candidate_id] * 4
    with database.connect() as connection:
        audit_rows = connection.execute(
            """
            SELECT split, purpose, case_set, status
            FROM evaluations WHERE purpose = 'audit' ORDER BY id
            """
        ).fetchall()
        flags_after = connection.execute(
            """
            SELECT id, state, archive_member, parent_eligible
            FROM organisms ORDER BY id
            """
        ).fetchall()
        promotions_after = connection.execute("SELECT * FROM promotions ORDER BY id").fetchall()
    assert [tuple(row) for row in audit_rows] == [("audit", "audit", "hidden", "valid")] * 8
    assert [tuple(row) for row in flags_after] == [tuple(row) for row in flags_before]
    assert [tuple(row) for row in promotions_after] == [tuple(row) for row in promotions_before]
    report = build_report(database, experiment_id=experiment_id, data_root=tmp_path)
    candidate_audit = next(
        summary
        for summary in report.evaluations
        if summary.organism_id == candidate_id and summary.split == "audit"
    )
    assert candidate_audit.regressions == ("audit-0",)
