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
from rsi.operator import ExperimentContext, build_report, inspection
from rsi.reporting import StaticReportRenderer
from rsi.source_repository import SourceSnapshot

DEVELOPMENT = tuple(f"development-{index}" for index in range(8))
PROMOTION = tuple(f"promotion-{index}" for index in range(4))
AUDIT = tuple(f"audit-{index}" for index in range(4))
BASELINE_HASH = "1" * 64
PROMPT_HASH = "2" * 64
KNOB_HASH = "3" * 64


def _spec(*, iterations: int = 2) -> ExperimentSpec:
    pricing = (
        PricingSnapshot(
            model="meta-exact",
            effective_date=date(2026, 7, 27),
            source_url=AnyHttpUrl("https://example.invalid/meta"),
            input_usd_per_million=Decimal("2"),
            cached_input_usd_per_million=Decimal("0.5"),
            output_usd_per_million=Decimal("8"),
        ),
        PricingSnapshot(
            model="candidate-exact",
            effective_date=date(2026, 7, 27),
            source_url=AnyHttpUrl("https://example.invalid/candidate"),
            input_usd_per_million=Decimal("1"),
            cached_input_usd_per_million=Decimal("0.25"),
            output_usd_per_million=Decimal("4"),
        ),
    )
    return ExperimentSpec(
        name="no-spend-mvp-acceptance",
        seed=27,
        meta_model="meta-exact",
        candidate_model="candidate-exact",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        meta_rollout_tokens=4096,
        iterations=iterations,
        resource_limits=ResourceLimits(
            cpus=1,
            memory_mib=512,
            disk_mib=256,
            pids=32,
            wall_seconds=30,
            output_bytes=64_000,
            model_calls=4,
            model_output_tokens=1024,
        ),
        pricing=pricing,
        task_bundle_digests={
            "development": "a" * 64,
            "promotion": "b" * 64,
            "audit": "c" * 64,
        },
        task_ids={
            "development": DEVELOPMENT,
            "promotion": PROMOTION,
            "audit": AUDIT,
        },
        image_digests={
            "solve": "sha256:" + "d" * 64,
            "gateway": "sha256:" + "e" * 64,
            "score": "sha256:" + "f" * 64,
        },
    )


def _context(
    *,
    spec: ExperimentSpec,
    experiment_id: int | None = None,
    status: str = "new",
) -> ExperimentContext:
    manifest = spec.canonical_json(max_usd=Decimal("100"))
    return ExperimentContext(
        experiment_id=experiment_id,
        status=status,
        spec=spec,
        max_usd=Decimal("100"),
        manifest_hash=hashlib.sha256(manifest.encode()).hexdigest(),
        manifest_json=manifest,
    )


def _score(task_id: str, *, passed: bool) -> ScoreVector:
    return ScoreVector(
        successful_runs=int(passed),
        total_runs=1,
        invalid_runs=0,
        task_passes={task_id: passed},
        usd_cost=Decimal("0.000001"),
        wall_seconds=0.01,
    )


class BaselineRepository:
    def create_baseline(self) -> SourceSnapshot:
        return SourceSnapshot(digest=BASELINE_HASH, size_bytes=128)


class DeterministicAdapters:
    """Deterministic meta, gateway-usage, candidate, Docker, and scorer boundary."""

    _PROMPT_DIFF = (
        "diff --git a/runtime.py b/runtime.py\n"
        "--- a/runtime.py\n"
        "+++ b/runtime.py\n"
        "@@ -1 +1 @@\n"
        "-TASK_PROMPT = 'old'\n"
        "+TASK_PROMPT = 'clearer'\n"
    )
    _KNOB_DIFF = (
        "diff --git a/runtime.py b/runtime.py\n"
        "--- a/runtime.py\n"
        "+++ b/runtime.py\n"
        "@@ -1 +1 @@\n"
        "-    max_output_chars: int = 10000\n"
        "+    max_output_chars: int = 5000\n"
    )

    def __init__(self) -> None:
        self.proposal_calls: list[str] = []
        self.external_call_ids: list[str] = []
        self.cached_evaluations: dict[int, EvaluationOutcome] = {}
        self.interrupt_source_once: str | None = None
        self._interrupted_sources: set[str] = set()
        self.prepares = 0

    def propose(self, request: ProposalRequest) -> MutationProposal:
        if request.call_id in self.proposal_calls:
            raise AssertionError("meta adapter received a duplicate call identity")
        self.proposal_calls.append(request.call_id)
        diff = self._PROMPT_DIFF if len(self.proposal_calls) == 1 else self._KNOB_DIFF
        return MutationProposal(
            parent_id=request.parent_id,
            hypothesis="Exercise one frozen v1 mutation surface.",
            expected_behavior="Preserve development tasks and gain one promotion task.",
            risks=("The constrained change may not generalize.",),
            unified_diff=diff,
        )

    def prepare(
        self,
        parent_source_hash: str,
        proposal: MutationProposal,
    ) -> PreparedChild:
        del parent_source_hash
        self.prepares += 1
        source_hash = PROMPT_HASH if self.prepares == 1 else KNOB_HASH
        knob = (
            None
            if self.prepares == 1
            else {
                "name": "OrganismConfig.max_output_chars",
                "new_value": 5000,
                "old_value": 10000,
            }
        )
        return PreparedChild(
            source_hash=source_hash,
            source_artifact_size_bytes=128 + self.prepares,
            source_artifact_relative_path=f"sha256/{source_hash[:2]}/{source_hash}.tar",
            validation_json=json.dumps(
                {
                    "changed_paths": ["runtime.py"],
                    "diff_sha256": hashlib.sha256(proposal.unified_diff.encode()).hexdigest(),
                    "knob": knob,
                    "policy_version": "dgm-v1-constrained-knob-v1",
                    "semantic_probe_ok": True,
                    "solve_image_digest": "sha256:" + "d" * 64,
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
        )

    def evaluate(self, request: EvaluationRequest) -> EvaluationOutcome:
        cached = self.cached_evaluations.get(request.evaluation_id)
        if cached is not None:
            return cached
        call_id = f"evaluation:{request.evaluation_id}:candidate"
        if call_id in self.external_call_ids:
            raise AssertionError("candidate adapter received a duplicate call identity")
        self.external_call_ids.append(call_id)
        passed = self._passed(request)
        digest = hashlib.sha256(
            (
                f"{request.evaluation_id}:{request.organism_id}:{request.task_id}:"
                f"{request.purpose}:{request.repetition}:{passed}"
            ).encode()
        ).hexdigest()
        outcome = EvaluationOutcome(
            score=_score(request.task_id, passed=passed),
            artifact_digest=digest,
            artifact_kind="evaluation-result",
            artifact_size_bytes=64,
            artifact_relative_path=f"evaluations/{digest}.json",
            detail="deterministic Docker/gateway/scorer adapters completed",
        )
        self.cached_evaluations[request.evaluation_id] = outcome
        if (
            request.source_hash == self.interrupt_source_once
            and request.source_hash not in self._interrupted_sources
        ):
            self._interrupted_sources.add(request.source_hash)
            raise EvolutionInterrupted("simulated host interruption after durable response")
        return outcome

    @staticmethod
    def _passed(request: EvaluationRequest) -> bool:
        if request.purpose == "development":
            return True
        generation = {
            BASELINE_HASH: 0,
            PROMPT_HASH: 1,
            KNOB_HASH: 1,
        }[request.source_hash]
        task_index = int(request.task_id.rsplit("-", 1)[1])
        if request.purpose in {"promotion", "replay"}:
            return task_index < generation
        return request.purpose == "audit" and task_index != generation


def _application(
    tmp_path: Path,
) -> tuple[ExperimentApplication, Database, DeterministicAdapters]:
    database = Database(tmp_path / "results.sqlite")
    database.migrate()
    adapters = DeterministicAdapters()
    return (
        ExperimentApplication(
            database=database,
            controller=EvolutionController(database),
            source_repository=BaselineRepository(),
            runtime_factory=lambda _context, _experiment_id: adapters,
        ),
        database,
        adapters,
    )


def test_no_spend_application_acceptance_covers_resume_close_audit_and_reports(
    tmp_path: Path,
) -> None:
    spec = _spec()
    application, database, adapters = _application(tmp_path)

    experiment_id = application.baseline(_context(spec=spec))
    open_context = _context(spec=spec, experiment_id=experiment_id, status="open")
    first = application.evolve(open_context, iterations=1)
    adapters.interrupt_source_once = KNOB_HASH
    interrupted = application.evolve(open_context, iterations=1)
    resumed = application.resume(open_context)

    assert [result.status for result in first] == ["applied"]
    assert [result.status for result in interrupted] == ["interrupted"]
    assert resumed.status == "applied"
    assert inspection(database, experiment_id)["experiment"]["status"] == "closed"
    assert adapters.proposal_calls == [
        f"experiment:{experiment_id}:iteration:0:meta-proposal",
        f"experiment:{experiment_id}:iteration:1:meta-proposal",
    ]
    assert len(adapters.external_call_ids) == len(set(adapters.external_call_ids))
    assert len(adapters.cached_evaluations) == len(adapters.external_call_ids)

    with database.connect() as connection:
        promoted = connection.execute(
            """
            SELECT id FROM organisms
            WHERE experiment_id = ? AND state = 'promoted'
            ORDER BY id DESC LIMIT 1
            """,
            (experiment_id,),
        ).fetchone()
        validations = connection.execute(
            "SELECT validation_json FROM mutations ORDER BY iteration"
        ).fetchall()
    assert promoted is not None
    assert [json.loads(row["validation_json"])["knob"] for row in validations] == [
        None,
        {
            "name": "OrganismConfig.max_output_chars",
            "new_value": 5000,
            "old_value": 10000,
        },
    ]

    closed_context = replace(open_context, status="closed")
    candidate_id = int(promoted["id"])
    application.audit(closed_context, candidate_id=candidate_id)
    application.audit(closed_context, candidate_id=candidate_id)
    audit_identities = database.audit_evaluation_identities(experiment_id)
    assert len(audit_identities) == 8
    assert len(set(audit_identities)) == 8

    report = build_report(database, experiment_id=experiment_id, data_root=tmp_path)
    rendered = StaticReportRenderer().render(report, tmp_path / "reports")
    assert {path.suffix for path in rendered} == {".html", ".json", ".md"}
    assert all(path.read_text(encoding="utf-8") for path in rendered)
    assert report.promotion_reasons
    assert len(report.evaluation_evidence) == database.count_rows("evaluations")


class FailureRuntime:
    def __init__(self, failure: str) -> None:
        self.failure = failure

    def propose(self, request: ProposalRequest) -> MutationProposal:
        if self.failure == "budget_exhausted":
            raise SpendLimitReached("deterministic budget exhausted")
        return MutationProposal(
            parent_id=request.parent_id,
            hypothesis="Exercise a fail-closed mutation case.",
            expected_behavior="Persist an explicit terminal status.",
            risks=("The mutation is intentionally adversarial.",),
            unified_diff=DeterministicAdapters._PROMPT_DIFF,
        )

    def prepare(
        self,
        parent_source_hash: str,
        proposal: MutationProposal,
    ) -> PreparedChild:
        del parent_source_hash
        if self.failure == "forbidden":
            raise MutationRejected("forbidden_path", "controller.py is immutable")
        if self.failure == "broken":
            raise MutationRejected("patch_apply_failed", "patch does not apply")
        source_hash = BASELINE_HASH if self.failure == "duplicate" else PROMPT_HASH
        artifact_size = 128 if self.failure == "duplicate" else 129
        artifact_path = (
            f"sha256/11/{BASELINE_HASH}.tar"
            if self.failure == "duplicate"
            else f"sha256/{source_hash[:2]}/{source_hash}.tar"
        )
        return PreparedChild(
            source_hash=source_hash,
            source_artifact_size_bytes=artifact_size,
            source_artifact_relative_path=artifact_path,
            validation_json=json.dumps(
                {
                    "changed_paths": ["runtime.py"],
                    "diff_sha256": hashlib.sha256(proposal.unified_diff.encode()).hexdigest(),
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
        if self.failure == "tampered":
            raise IntegrityFailure("deterministic scorer driver tampering")
        if self.failure == "interrupted":
            raise EvolutionInterrupted("deterministic container interruption")
        digest = hashlib.sha256(str(request.evaluation_id).encode()).hexdigest()
        return EvaluationOutcome(
            score=_score(request.task_id, passed=True),
            artifact_digest=digest,
            artifact_kind="evaluation-result",
            artifact_size_bytes=1,
            artifact_relative_path=f"evaluations/{digest}.json",
            detail="matrix evaluation",
        )


@pytest.mark.parametrize(
    "expected",
    ("forbidden", "broken", "duplicate", "interrupted", "tampered", "budget_exhausted"),
)
def test_no_spend_mutation_acceptance_matrix_persists_exact_status(
    tmp_path: Path,
    expected: str,
) -> None:
    database = Database(tmp_path / expected / "results.sqlite")
    database.migrate()
    controller = EvolutionController(database)
    spec = _spec(iterations=1)
    experiment_id = controller.register_baseline(
        manifest_json=_context(spec=spec).manifest_json,
        source_hash=BASELINE_HASH,
        source_artifact_size_bytes=128,
        source_artifact_relative_path=f"sha256/11/{BASELINE_HASH}.tar",
        development_score=ScoreVector(
            successful_runs=8,
            total_runs=8,
            invalid_runs=0,
            task_passes={task_id: True for task_id in DEVELOPMENT},
            usd_cost=Decimal("0"),
            wall_seconds=0.1,
        ),
    )

    result = controller.run_iteration(
        experiment_id=experiment_id,
        iteration=0,
        runtime=FailureRuntime(expected),
    )

    assert result.status == expected
    mutation = database.mutation_by_key(f"experiment:{experiment_id}:iteration:0")
    assert mutation is not None
    assert mutation.status == expected
