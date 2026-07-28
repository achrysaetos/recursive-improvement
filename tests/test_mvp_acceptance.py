from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import AnyHttpUrl

from rsi.application import ExperimentApplication
from rsi.artifacts import FilesystemArtifactStore
from rsi.budget import TokenUsage
from rsi.candidate_usage import CandidateUsageAccounting
from rsi.codex_improver import BackendResult, CodexImprover, CodexRunRequest
from rsi.container_solve import export_unified_patch
from rsi.corpus import get_blueprint, materialize_corpus, profile_blueprints
from rsi.database import Database
from rsi.docker_executor import CandidateRunSpec, DockerExecutionResult, ScoreRunSpec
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
from rsi.meta_improver import BudgetedImprover
from rsi.models import (
    ExperimentSpec,
    MutationProposal,
    PricingSnapshot,
    ResourceLimits,
    ScoreVector,
)
from rsi.mutations import ActivationReport, MutationRejected, ValidatedMutation
from rsi.operator import ExperimentContext, build_report, inspection
from rsi.production_runtime import ProductionEvolutionRuntime
from rsi.reporting import StaticReportRenderer
from rsi.source_repository import OrganismSourceRepository, SourceSnapshot
from rsi.sqlite_budget import SqliteBudgetLedger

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


class _DeterministicActivation:
    def probe(
        self,
        *,
        parent_root: Path,
        candidate_root: Path,
        mutation: ValidatedMutation,
    ) -> ActivationReport:
        del parent_root, candidate_root
        return ActivationReport(
            imports_ok=True,
            scripted_probe_ok=True,
            executable_lines={path: frozenset() for path in mutation.changed_paths},
            covered_lines={path: frozenset() for path in mutation.changed_paths},
            rendered_prompt_paths=frozenset(mutation.changed_paths),
        )


class _DeterministicCodexBackend:
    _DIFF = (
        "diff --git a/runtime.py b/runtime.py\n"
        "--- a/runtime.py\n"
        "+++ b/runtime.py\n"
        "@@ -18,7 +18,7 @@ from .contracts import (\n"
        " \n"
        ' SUBMISSION_COMMAND = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"\n'
        ' DEFAULT_SYSTEM_TEMPLATE = """\\\n'
        "-You are a coding agent working inside an isolated repository.\n"
        "+You are a careful coding agent working inside an isolated repository.\n"
        " Respond with exactly one JSON object containing exactly one string field:\n"
        ' {"command":"..."}\n'
        " Do not use Markdown or include any other text.\n"
    )

    def run(self, request: CodexRunRequest) -> BackendResult:
        match = re.search(r"Selected parent ID: ([1-9][0-9]*)", request.prompt)
        assert match is not None
        proposal = MutationProposal(
            parent_id=int(match.group(1)),
            hypothesis="Make the editable system prompt more deliberate.",
            expected_behavior="Solve every deterministic acceptance task.",
            risks=("The additional instruction may be overly cautious.",),
            unified_diff=self._DIFF,
        )
        return BackendResult(
            final_response=proposal.model_dump_json(),
            usage=TokenUsage(
                input_tokens=12,
                cached_input_tokens=3,
                output_tokens=6,
            ),
        )


def _attested_gateway_report(
    *,
    call_id: str,
    model: str,
    pricing: PricingSnapshot,
    attestation_key: str,
) -> str:
    max_input_tokens = 262_400
    max_output_tokens = 50
    usage = TokenUsage(
        input_tokens=10,
        cached_input_tokens=2,
        output_tokens=5,
    )
    call = {
        "actual_usd": str(
            pricing.cost(
                input_tokens=usage.input_tokens,
                cached_input_tokens=usage.cached_input_tokens,
                output_tokens=usage.output_tokens,
            )
        ),
        "call_id": call_id,
        "max_input_tokens": max_input_tokens,
        "max_output_tokens": max_output_tokens,
        "model": model,
        "reserved_usd": str(
            pricing.cost(
                input_tokens=max_input_tokens,
                cached_input_tokens=0,
                output_tokens=max_output_tokens,
            )
        ),
        "status": "settled",
        "usage": {
            "cached_input_tokens": usage.cached_input_tokens,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
        },
    }
    body: dict[str, object] = {
        "calls": [call],
        "terminal_call_count": 1,
        "version": 2,
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    attestation = hmac.new(
        bytes.fromhex(attestation_key),
        canonical,
        hashlib.sha256,
    ).hexdigest()
    return (
        json.dumps(
            {**body, "attestation": attestation},
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )


class _DeterministicSignedExecutor:
    _ATTESTATION_KEY = "9" * 64

    def __init__(self, corpus_root: Path) -> None:
        self.external_run_ids: list[str] = []
        self._candidate_results: dict[str, DockerExecutionResult] = {}
        self._interrupted_child = False
        self._patches: dict[str, str] = {}
        self._gold_roots: dict[str, Path] = {}
        self._case_tasks: dict[str, str] = {}
        for blueprint in profile_blueprints("full"):
            task_root = corpus_root / blueprint.id
            self._patches[blueprint.id] = export_unified_patch(
                task_root / "candidate",
                task_root / "gold",
            )
            self._gold_roots[blueprint.id] = task_root / "gold"
            for case in (*blueprint.hidden_cases, *blueprint.reserved_cases):
                assert case.id not in self._case_tasks
                self._case_tasks[case.id] = blueprint.id

    def execute_candidate(
        self,
        spec: CandidateRunSpec,
        *,
        openai_api_key: str,
        usage_accounting: CandidateUsageAccounting,
    ) -> DockerExecutionResult:
        assert openai_api_key == "sk-no-spend-production-acceptance"
        cached = self._candidate_results.get(spec.run_id)
        if cached is not None:
            return cached

        reservation_call_id = usage_accounting.reserve_run(
            manifest_hash=spec.manifest_hash,
            run_id=spec.run_id,
            model=spec.model,
            max_calls=spec.limits.model_calls,
            max_output_tokens=spec.limits.model_output_tokens,
        )
        usage_accounting.mark_run_inflight(
            reservation_call_id=reservation_call_id,
        )
        report = _attested_gateway_report(
            call_id=f"gateway-{spec.run_id}-1",
            model=spec.model,
            pricing=spec.pricing,
            attestation_key=self._ATTESTATION_KEY,
        )
        usage_accounting.reconcile_export(
            reservation_call_id=reservation_call_id,
            report=report,
            attestation_key=self._ATTESTATION_KEY,
            max_calls=spec.limits.model_calls,
            max_output_tokens=spec.limits.model_output_tokens,
        )

        task_id = (spec.task_dir / "README.md").read_text(encoding="utf-8").splitlines()[0][2:]
        child = "You are a careful coding agent" in (spec.organism_dir / "runtime.py").read_text(
            encoding="utf-8"
        )
        result = DockerExecutionResult(
            status="completed",
            returncode=0,
            stdout=self._patches[task_id] if child else "",
            stderr="",
            wall_seconds=0.01,
            timed_out=False,
            output_limited=False,
            cleanup_errors=(),
        )
        self.external_run_ids.append(spec.run_id)
        self._candidate_results[spec.run_id] = result
        if child and not self._interrupted_child:
            self._interrupted_child = True
            raise RuntimeError("simulated host interruption after durable gateway response")
        return result

    def execute_score(self, spec: ScoreRunSpec) -> DockerExecutionResult:
        request = json.loads(spec.case_input)
        task_id = self._case_tasks[str(request["id"])]
        blueprint = get_blueprint(task_id)
        passed = self._matches_gold(spec.clean_checkout, self._gold_roots[task_id])
        output = (
            blueprint.oracle(request["input"]) if passed else {"deterministic_wrong_answer": True}
        )
        response = {
            "id": request["id"],
            "output": output,
        }
        return DockerExecutionResult(
            status="completed",
            returncode=0,
            stdout=json.dumps(response, sort_keys=True, separators=(",", ":")) + "\n",
            stderr="",
            wall_seconds=0.001,
            timed_out=False,
            output_limited=False,
            cleanup_errors=(),
        )

    @staticmethod
    def _matches_gold(candidate: Path, gold: Path) -> bool:
        candidate_files = {
            path.relative_to(candidate): path.read_bytes()
            for path in candidate.rglob("*")
            if path.is_file()
        }
        gold_files = {
            path.relative_to(gold): path.read_bytes() for path in gold.rglob("*") if path.is_file()
        }
        return candidate_files == gold_files


@dataclass
class _ProductionAcceptanceFixture:
    application: ExperimentApplication
    database: Database
    executor: _DeterministicSignedExecutor
    store: FilesystemArtifactStore
    new_context: ExperimentContext

    def model_call_ids(self) -> list[str]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT idempotency_key FROM model_calls ORDER BY idempotency_key"
            ).fetchall()
        return [str(row["idempotency_key"]) for row in rows]


def _production_application(tmp_path: Path) -> _ProductionAcceptanceFixture:
    project_root = tmp_path / "project"
    runtime_root = tmp_path / "runtime"
    corpus_root = runtime_root / "private-corpus"
    archive_root = runtime_root / "archive"
    scratch_root = tmp_path / "evaluation-scratch"
    source_scratch = tmp_path / "source-scratch"
    codex_homes = tmp_path / "codex-homes"
    for path in (
        project_root,
        runtime_root,
        archive_root,
        scratch_root,
        source_scratch,
        codex_homes,
    ):
        path.mkdir(parents=True, exist_ok=True)

    corpus = materialize_corpus(
        corpus_root,
        project_root=project_root,
        profile="full",
    )
    by_split = {
        split: tuple(
            blueprint.id for blueprint in profile_blueprints("full") if blueprint.split == split
        )
        for split in ("development", "promotion", "audit")
    }
    split_digests = {
        split: hashlib.sha256(
            "".join(
                task.bundle_digest for task in corpus.tasks if get_blueprint(task.id).split == split
            ).encode()
        ).hexdigest()
        for split in ("development", "promotion", "audit")
    }
    spec = ExperimentSpec.model_validate(
        {
            **_spec(iterations=1).model_dump(mode="python"),
            "task_bundle_digests": split_digests,
            "task_ids": by_split,
        }
    )
    context = _context(spec=spec)
    database = Database(runtime_root / "results.sqlite")
    database.migrate()
    store = FilesystemArtifactStore(archive_root)
    source_repository = OrganismSourceRepository(
        store=store,
        database=database,
        scratch_root=source_scratch,
        activation=_DeterministicActivation(),
        solve_image_digest=spec.image_digests["solve"],
    )
    executor = _DeterministicSignedExecutor(corpus_root)

    def runtime_factory(
        selected_context: ExperimentContext,
        experiment_id: int,
    ) -> ProductionEvolutionRuntime:
        ledger = SqliteBudgetLedger(
            database=database,
            experiment_id=experiment_id,
            phase="meta",
            provider="openai",
        )
        improver = BudgetedImprover(
            ledger=ledger,
            improver=CodexImprover(
                backend=_DeterministicCodexBackend(),
                homes_root=codex_homes,
            ),
            spec=selected_context.spec,
            api_key="sk-no-spend-production-acceptance",
        )
        return ProductionEvolutionRuntime(
            database=database,
            experiment_id=experiment_id,
            spec=selected_context.spec,
            max_usd=selected_context.max_usd,
            manifest_hash=selected_context.manifest_hash,
            source_repository=source_repository,
            improver=improver,
            executor=executor,
            artifact_store=store,
            corpus_root=corpus_root,
            scratch_root=scratch_root,
            protected_roots=(project_root, runtime_root),
            openai_api_key="sk-no-spend-production-acceptance",
            clock=lambda: datetime(2026, 7, 27, 12, tzinfo=UTC),
        )

    application = ExperimentApplication(
        database=database,
        controller=EvolutionController(database),
        source_repository=source_repository,
        runtime_factory=runtime_factory,
    )
    return _ProductionAcceptanceFixture(
        application=application,
        database=database,
        executor=executor,
        store=store,
        new_context=context,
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


def test_no_spend_production_runtime_persists_attested_calls_and_physical_artifacts(
    tmp_path: Path,
) -> None:
    fixture = _production_application(tmp_path)

    experiment_id = fixture.application.baseline(fixture.new_context)
    open_context = replace(
        fixture.new_context,
        experiment_id=experiment_id,
        status="open",
    )
    interrupted = fixture.application.evolve(open_context, iterations=1)
    assert [result.status for result in interrupted] == ["interrupted"]
    call_ids_after_interruption = fixture.model_call_ids()
    resumed = fixture.application.resume(open_context)

    assert resumed.status == "applied"
    assert fixture.database.experiment_status(experiment_id) == "closed"
    assert len(call_ids_after_interruption) == len(set(call_ids_after_interruption))
    final_call_ids = fixture.model_call_ids()
    assert set(call_ids_after_interruption) <= set(final_call_ids)
    assert len(final_call_ids) == len(set(final_call_ids))
    assert len(fixture.executor.external_run_ids) == len(set(fixture.executor.external_run_ids))

    with fixture.database.connect() as connection:
        provider_calls = connection.execute(
            """
            SELECT idempotency_key, status, input_tokens, output_tokens
            FROM model_calls
            WHERE idempotency_key LIKE 'gateway-%'
            ORDER BY idempotency_key
            """
        ).fetchall()
        physical_artifacts = connection.execute(
            """
            SELECT digest, kind, relative_path
            FROM artifacts
            WHERE kind IN ('organism-source', 'evaluation-result')
            ORDER BY digest
            """
        ).fetchall()
        promoted = connection.execute(
            """
            SELECT id FROM organisms
            WHERE experiment_id = ? AND state = 'promoted'
            ORDER BY id DESC LIMIT 1
            """,
            (experiment_id,),
        ).fetchone()
    assert provider_calls
    assert all(
        (row["status"], row["input_tokens"], row["output_tokens"]) == ("settled", 10, 5)
        for row in provider_calls
    )
    assert len(provider_calls) == len(fixture.executor.external_run_ids)
    assert physical_artifacts
    for row in physical_artifacts:
        suffix = ".tar" if row["kind"] == "organism-source" else ".json"
        path = fixture.store.root / str(row["relative_path"])
        assert path.is_file()
        assert path.suffix == suffix
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["digest"]

    assert promoted is not None
    closed_context = replace(open_context, status="closed")
    fixture.application.audit(closed_context, candidate_id=int(promoted["id"]))
    report = build_report(
        fixture.database,
        experiment_id=experiment_id,
        data_root=tmp_path,
    )
    rendered = StaticReportRenderer().render(report, tmp_path / "production-reports")
    assert {path.suffix for path in rendered} == {".html", ".json", ".md"}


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
