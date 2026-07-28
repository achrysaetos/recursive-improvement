from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import AnyHttpUrl

from rsi.artifacts import FilesystemArtifactStore
from rsi.candidate_usage import CandidateUsageAccounting, CandidateUsageError
from rsi.container_solve import export_unified_patch
from rsi.corpus import MaterializedTask, get_blueprint, materialize_corpus, profile_blueprints
from rsi.database import Database
from rsi.docker_executor import CandidateRunSpec, DockerExecutionResult, ScoreRunSpec
from rsi.evolution import (
    EvaluationRequest,
    IntegrityFailure,
    ProposalRequest,
)
from rsi.models import (
    ExperimentSpec,
    MutationProposal,
    PricingSnapshot,
    ResourceLimits,
    ScoreVector,
)
from rsi.production_runtime import ProductionEvolutionRuntime
from rsi.source_repository import SourceSnapshot

_API_KEY = "sk-memory-only-production-secret"
_NOW = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)


def _pricing(model: str, output_rate: str) -> PricingSnapshot:
    return PricingSnapshot(
        model=model,
        effective_date=date(2026, 7, 27),
        source_url=AnyHttpUrl(f"https://example.invalid/{model}"),
        input_usd_per_million=Decimal("1"),
        cached_input_usd_per_million=Decimal("0.25"),
        output_usd_per_million=Decimal(output_rate),
    )


def _spec() -> ExperimentSpec:
    by_split = {
        split: tuple(
            blueprint.id for blueprint in profile_blueprints("full") if blueprint.split == split
        )
        for split in ("development", "promotion", "audit")
    }
    return ExperimentSpec(
        name="production-runtime-test",
        seed=17,
        meta_model="meta-frozen",
        candidate_model="candidate-frozen",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        meta_rollout_tokens=4096,
        iterations=2,
        resource_limits=ResourceLimits(
            cpus=1.5,
            memory_mib=384,
            disk_mib=192,
            pids=48,
            wall_seconds=17,
            output_bytes=32768,
            model_calls=6,
            model_output_tokens=3072,
        ),
        pricing=(_pricing("meta-frozen", "8"), _pricing("candidate-frozen", "4")),
        task_bundle_digests={
            "development": "a" * 64,
            "promotion": "b" * 64,
            "audit": "c" * 64,
        },
        task_ids=by_split,  # type: ignore[arg-type]
        image_digests={
            "solve": "sha256:" + "1" * 64,
            "gateway": "sha256:" + "2" * 64,
            "score": "sha256:" + "3" * 64,
        },
    )


@dataclass
class RuntimeFixture:
    runtime: ProductionEvolutionRuntime
    database: Database
    experiment_id: int
    mutation_id: int
    task: MaterializedTask
    source_repository: FakeSourceRepository
    improver: FakeImprover
    executor: FakeExecutor
    store: FilesystemArtifactStore
    scratch: Path
    protected_roots: tuple[Path, ...]
    spec: ExperimentSpec
    manifest_hash: str


class FakeSourceRepository:
    def __init__(self, source_root: Path, *, digest: str) -> None:
        self.source_root = source_root
        self.digest = digest
        self.parent_exports: list[Path] = []
        self.materializations: list[Path] = []
        self.prepare_calls: list[tuple[str, MutationProposal, int]] = []

    @contextmanager
    def parent_export(self, digest: str) -> Iterator[Path]:
        assert digest == self.digest
        destination = self.source_root / "parent-export"
        destination.mkdir()
        (destination / "agent.py").write_text("VALUE = 1\n", encoding="utf-8")
        self.parent_exports.append(destination)
        try:
            yield destination
        finally:
            for path in sorted(destination.rglob("*"), reverse=True):
                path.unlink() if path.is_file() else path.rmdir()
            destination.rmdir()

    def prepare_child(
        self,
        *,
        parent_digest: str,
        proposal: MutationProposal,
        expected_parent_id: int,
    ) -> SourceSnapshot:
        self.prepare_calls.append((parent_digest, proposal, expected_parent_id))
        return SourceSnapshot(
            digest="d" * 64,
            size_bytes=321,
            changed_paths=("runtime.py",),
            validation_json='{"validated":true}',
        )

    def materialize(self, digest: str, destination: Path) -> None:
        assert digest in {self.digest, "d" * 64}
        destination.mkdir()
        (destination / "agent.py").write_text("VALUE = 1\n", encoding="utf-8")
        self.materializations.append(destination)


class FakeImprover:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def propose(self, **kwargs: object) -> MutationProposal:
        self.calls.append(kwargs)
        return MutationProposal(
            parent_id=int(kwargs["parent_id"]),
            hypothesis="Bound repeated output.",
            expected_behavior="Reduce candidate cost.",
            risks=("May truncate a useful trace.",),
            unified_diff=(
                "diff --git a/runtime.py b/runtime.py\n"
                "--- a/runtime.py\n"
                "+++ b/runtime.py\n"
                "@@ -1 +1 @@\n"
                "-VALUE = 1\n"
                "+VALUE = 2\n"
            ),
        )


class FakeExecutor:
    def __init__(
        self, patch: str, *, candidate_result: DockerExecutionResult | None = None
    ) -> None:
        self.patch = patch
        self.candidate_result = candidate_result
        self.candidate_specs: list[CandidateRunSpec] = []
        self.score_specs: list[ScoreRunSpec] = []
        self.api_keys: list[str] = []
        self.usage_objects: list[object] = []
        self.fail_usage = False
        self.invalid_score = False
        self.score_cleanup_error = False

    def execute_candidate(
        self,
        spec: CandidateRunSpec,
        *,
        openai_api_key: str,
        usage_accounting: object,
    ) -> DockerExecutionResult:
        self.candidate_specs.append(spec)
        self.api_keys.append(openai_api_key)
        self.usage_objects.append(usage_accounting)
        if self.fail_usage:
            raise CandidateUsageError("simulated usage failure")
        return self.candidate_result or _result(stdout=self.patch)

    def execute_score(self, spec: ScoreRunSpec) -> DockerExecutionResult:
        self.score_specs.append(spec)
        if self.score_cleanup_error:
            request = json.loads(spec.case_input)
            blueprint = get_blueprint("csv_fields")
            response = {"id": request["id"], "output": blueprint.oracle(request["input"])}
            return _result(
                stdout=json.dumps(response, sort_keys=True, separators=(",", ":")) + "\n",
                cleanup_errors=("score residue",),
            )
        if self.invalid_score:
            return _result(stdout="debug output\n")
        request = json.loads(spec.case_input)
        blueprint = get_blueprint("csv_fields")
        response = {"id": request["id"], "output": blueprint.oracle(request["input"])}
        return _result(stdout=json.dumps(response, sort_keys=True, separators=(",", ":")) + "\n")


def _result(
    *,
    stdout: str,
    status: str = "completed",
    returncode: int = 0,
    cleanup_errors: tuple[str, ...] = (),
) -> DockerExecutionResult:
    return DockerExecutionResult(
        status=status,  # type: ignore[arg-type]
        returncode=returncode,
        stdout=stdout,
        stderr="",
        wall_seconds=1.25,
        timed_out=status == "timed_out",
        output_limited=status == "output_limited",
        cleanup_errors=cleanup_errors,
    )


def _runtime_fixture(tmp_path: Path) -> RuntimeFixture:
    project = tmp_path / "project"
    runtime_root = tmp_path / "runtime"
    corpus_root = runtime_root / "private-corpus" / "full"
    archive = runtime_root / "archive"
    scratch = tmp_path / "scratch"
    source_scratch = tmp_path / "source-scratch"
    for path in (project, archive, scratch, source_scratch):
        path.mkdir(parents=True)
    corpus = materialize_corpus(corpus_root, project_root=project, profile="full")
    task = next(item for item in corpus.tasks if item.id == "csv_fields")
    patch = export_unified_patch(task.candidate_root, task.gold_root)

    database = Database(runtime_root / "results.sqlite")
    database.migrate()
    spec = _spec()
    manifest = spec.canonical_json(max_usd=Decimal("5"))
    experiment_id = database.create_experiment(spec.manifest_hash(max_usd=Decimal("5")), manifest)
    source_digest = "e" * 64
    database.register_artifact(
        digest=source_digest,
        kind="organism-source",
        size_bytes=111,
        relative_path=f"sha256/{source_digest[:2]}/{source_digest}.tar",
    )
    organism_id = database.create_organism(
        experiment_id=experiment_id,
        source_hash=source_digest,
        parent_id=None,
        state="proposed",
    )
    database.transition_organism(organism_id, "validated", reason="baseline")
    database.transition_organism(organism_id, "screened", reason="baseline")
    database.transition_organism(organism_id, "archived", reason="baseline")
    mutation = database.create_or_get_mutation(
        experiment_id=experiment_id,
        parent_id=organism_id,
        iteration=0,
        idempotency_key=f"experiment:{experiment_id}:iteration:0",
        selection_json="{}",
    )

    source_repository = FakeSourceRepository(source_scratch, digest=source_digest)
    improver = FakeImprover()
    executor = FakeExecutor(patch)
    store = FilesystemArtifactStore(archive)
    protected_roots = (project, runtime_root, corpus_root, archive)
    runtime = ProductionEvolutionRuntime(
        database=database,
        experiment_id=experiment_id,
        spec=spec,
        max_usd=Decimal("5"),
        manifest_hash=spec.manifest_hash(max_usd=Decimal("5")),
        source_repository=source_repository,  # type: ignore[arg-type]
        improver=improver,  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        artifact_store=store,
        corpus_root=corpus_root,
        scratch_root=scratch,
        protected_roots=protected_roots,
        openai_api_key=_API_KEY,
        clock=lambda: _NOW,
        token_hex=lambda size: "a" * (size * 2) if size == 32 else "b" * (size * 2),
    )
    return RuntimeFixture(
        runtime=runtime,
        database=database,
        experiment_id=experiment_id,
        mutation_id=mutation.id,
        task=task,
        source_repository=source_repository,
        improver=improver,
        executor=executor,
        store=store,
        scratch=scratch,
        protected_roots=protected_roots,
        spec=spec,
        manifest_hash=spec.manifest_hash(max_usd=Decimal("5")),
    )


def _construct_runtime(
    fixture: RuntimeFixture,
    *,
    scratch_root: Path,
    artifact_store: FilesystemArtifactStore | None = None,
) -> ProductionEvolutionRuntime:
    return ProductionEvolutionRuntime(
        database=fixture.database,
        experiment_id=fixture.experiment_id,
        spec=fixture.spec,
        max_usd=Decimal("5"),
        manifest_hash=fixture.manifest_hash,
        source_repository=fixture.source_repository,  # type: ignore[arg-type]
        improver=fixture.improver,  # type: ignore[arg-type]
        executor=fixture.executor,  # type: ignore[arg-type]
        artifact_store=artifact_store or fixture.store,
        corpus_root=fixture.task.candidate_root.parents[1],
        scratch_root=scratch_root,
        protected_roots=fixture.protected_roots,
        openai_api_key=_API_KEY,
        clock=lambda: _NOW,
        token_hex=lambda size: "a" * (size * 2) if size == 32 else "b" * (size * 2),
    )


@pytest.mark.parametrize("root_name", ["project", "runtime", "corpus", "artifact"])
@pytest.mark.parametrize("relation", ["equal", "inside", "containing"])
def test_constructor_rejects_scratch_equal_inside_or_containing_every_protected_root(
    tmp_path: Path,
    root_name: str,
    relation: str,
) -> None:
    fixture = _runtime_fixture(tmp_path)
    artifact_store: FilesystemArtifactStore | None = None
    roots = {
        "project": fixture.protected_roots[0],
        "runtime": fixture.protected_roots[1],
        "corpus": fixture.protected_roots[2],
        "artifact": fixture.protected_roots[3],
    }
    selected = roots[root_name]
    if root_name == "artifact":
        artifact_container = tmp_path / "external-artifact-container"
        selected = artifact_container / "store"
        selected.mkdir(parents=True)
        artifact_store = FilesystemArtifactStore(selected)
    if relation == "equal":
        scratch = selected
    elif relation == "inside":
        scratch = selected / "nested-scratch"
        scratch.mkdir()
    else:
        scratch = selected.parent

    with pytest.raises(ValueError, match="scratch root"):
        _construct_runtime(
            fixture,
            scratch_root=scratch,
            artifact_store=artifact_store,
        )


def test_propose_exports_only_disposable_parent_and_development_lineage_summaries(
    tmp_path: Path,
) -> None:
    fixture = _runtime_fixture(tmp_path)
    request = ProposalRequest(
        mutation_id=fixture.mutation_id,
        experiment_id=fixture.experiment_id,
        parent_id=1,
        idempotency_key=f"experiment:{fixture.experiment_id}:iteration:0",
    )

    proposal = fixture.runtime.propose(request)

    assert proposal.parent_id == 1
    call = fixture.improver.calls[0]
    assert call["call_id"] == request.call_id
    assert call["parent_id"] == 1
    assert call["parent_export"] == fixture.source_repository.parent_exports[0]
    assert not fixture.source_repository.parent_exports[0].exists()
    summaries = json.dumps(
        {
            "development": call["development_results"],
            "lineage": call["lineage_summary"],
        },
        sort_keys=True,
    )
    assert "promotion" not in summaries
    assert "audit" not in summaries
    assert "hidden" not in summaries
    assert _API_KEY not in summaries


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mutation_id", 999_999),
        ("experiment_id", 999_999),
        ("parent_id", 999_999),
        ("idempotency_key", "forged-not-persisted"),
    ],
)
def test_propose_rejects_every_durable_mutation_identity_mismatch_before_paid_boundary(
    tmp_path: Path,
    field: str,
    value: int | str,
) -> None:
    fixture = _runtime_fixture(tmp_path)
    values: dict[str, int | str] = {
        "mutation_id": fixture.mutation_id,
        "experiment_id": fixture.experiment_id,
        "parent_id": 1,
        "idempotency_key": f"experiment:{fixture.experiment_id}:iteration:0",
    }
    values[field] = value
    request = ProposalRequest(
        mutation_id=int(values["mutation_id"]),
        experiment_id=int(values["experiment_id"]),
        parent_id=int(values["parent_id"]),
        idempotency_key=str(values["idempotency_key"]),
    )

    with pytest.raises(IntegrityFailure, match="mutation"):
        fixture.runtime.propose(request)

    assert fixture.source_repository.parent_exports == []
    assert fixture.improver.calls == []


def test_prepare_delegates_validation_activation_and_returns_artifact_provenance(
    tmp_path: Path,
) -> None:
    fixture = _runtime_fixture(tmp_path)
    proposal = fixture.improver.propose(parent_id=1)

    prepared = fixture.runtime.prepare("e" * 64, proposal)

    assert fixture.source_repository.prepare_calls == [(("e" * 64), proposal, 1)]
    assert prepared.source_hash == "d" * 64
    assert prepared.source_artifact_size_bytes == 321
    assert prepared.source_artifact_relative_path == (f"sha256/{'d' * 2}/{'d' * 64}.tar")
    assert prepared.validation_json == '{"validated":true}'


@pytest.mark.parametrize("case_set", ["hidden", "reserved"])
def test_evaluate_records_candidate_solve_wall_time_only_and_uses_clean_score_copy(
    tmp_path: Path,
    case_set: str,
) -> None:
    fixture = _runtime_fixture(tmp_path)
    request = EvaluationRequest(
        evaluation_id=41,
        organism_id=1,
        source_hash="e" * 64,
        task_id=fixture.task.id,
        split="development",
        repetition=0,
        purpose="development",
        case_set=case_set,  # type: ignore[arg-type]
    )

    outcome = fixture.runtime.evaluate(request)

    assert outcome.score == ScoreVector(
        successful_runs=1,
        total_runs=1,
        invalid_runs=0,
        task_passes={"csv_fields": True},
        usd_cost=Decimal("0"),
        wall_seconds=1.25,
    )
    candidate = fixture.executor.candidate_specs[0]
    assert candidate.run_id == "eval-41"
    assert candidate.solve_image == fixture.spec.image_digests["solve"]
    assert candidate.gateway_image == fixture.spec.image_digests["gateway"]
    assert candidate.run_token == "a" * 64
    assert candidate.model == fixture.spec.candidate_model
    assert candidate.reasoning_effort == fixture.spec.candidate_reasoning_effort
    assert candidate.limits == fixture.spec.resource_limits
    assert candidate.manifest_hash == fixture.manifest_hash
    assert candidate.lease_expires_at == datetime(2026, 7, 27, 12, 0, 47, tzinfo=UTC)
    assert candidate.solve_subnet == "10.0.41.0/24"
    assert candidate.candidate_ip == "10.0.41.3"
    assert candidate.ownership_nonce == "b" * 32
    assert candidate.max_usd == Decimal("5")
    assert candidate.pricing == _pricing("candidate-frozen", "4")
    assert fixture.executor.api_keys == [_API_KEY]
    assert isinstance(fixture.executor.usage_objects[0], CandidateUsageAccounting)
    assert candidate.task_dir != fixture.task.candidate_root
    assert candidate.organism_dir == fixture.source_repository.materializations[0]
    score_roots = {spec.clean_checkout for spec in fixture.executor.score_specs}
    assert score_roots and score_roots == {next(iter(score_roots))}
    assert next(iter(score_roots)) != candidate.task_dir
    expected_cases = (
        get_blueprint("csv_fields").hidden_cases
        if case_set == "hidden"
        else get_blueprint("csv_fields").reserved_cases
    )
    assert len(fixture.executor.score_specs) == len(expected_cases)
    assert all(
        spec.score_image == fixture.spec.image_digests["score"]
        for spec in fixture.executor.score_specs
    )
    assert all(
        spec.limits == get_blueprint("csv_fields").limits for spec in fixture.executor.score_specs
    )

    artifact_path = fixture.store.root / outcome.artifact_relative_path
    artifact_bytes = artifact_path.read_bytes()
    assert len(artifact_bytes) == outcome.artifact_size_bytes
    evidence = json.loads(artifact_bytes)
    assert evidence["evaluation_id"] == 41
    assert evidence["case_set"] == case_set
    assert evidence["task_evaluation"]["expected_case_count"] == len(expected_cases)
    assert _API_KEY.encode() not in artifact_bytes
    assert repr(fixture.runtime).find(_API_KEY) == -1
    assert not candidate.task_dir.exists()
    assert not candidate.organism_dir.exists()
    assert all(not path.exists() for path in score_roots)
    assert list(fixture.scratch.iterdir()) == []
    for mount in (candidate.task_dir, candidate.organism_dir, *score_roots):
        assert not any(
            mount == root or mount.is_relative_to(root) for root in fixture.protected_roots
        )


@pytest.mark.parametrize(
    ("candidate_result", "patch_override", "score_invalid", "usage_failure", "message"),
    [
        (_result(stdout="", status="failed", returncode=1), None, False, False, "complete"),
        (None, "not a patch", False, False, "patch"),
        (None, None, True, False, "invalid"),
        (None, None, False, True, "usage"),
        (
            _result(stdout="", cleanup_errors=("network cleanup failed",)),
            None,
            False,
            False,
            "cleanup",
        ),
    ],
)
def test_evaluate_maps_boundary_failures_to_integrity_and_removes_all_exports(
    tmp_path: Path,
    candidate_result: DockerExecutionResult | None,
    patch_override: str | None,
    score_invalid: bool,
    usage_failure: bool,
    message: str,
) -> None:
    fixture = _runtime_fixture(tmp_path)
    if candidate_result is not None:
        fixture.executor.candidate_result = candidate_result
    if patch_override is not None:
        fixture.executor.patch = patch_override
    fixture.executor.invalid_score = score_invalid
    fixture.executor.fail_usage = usage_failure

    with pytest.raises(IntegrityFailure, match=message):
        fixture.runtime.evaluate(
            EvaluationRequest(
                evaluation_id=7,
                organism_id=1,
                source_hash="e" * 64,
                task_id="csv_fields",
                split="development",
                repetition=0,
                purpose="development",
                case_set="hidden",
            )
        )

    assert list(fixture.scratch.iterdir()) == []


def test_evaluate_rejects_score_cleanup_residue_and_removes_all_exports(
    tmp_path: Path,
) -> None:
    fixture = _runtime_fixture(tmp_path)
    fixture.executor.score_cleanup_error = True

    with pytest.raises(IntegrityFailure):
        fixture.runtime.evaluate(
            EvaluationRequest(
                evaluation_id=8,
                organism_id=1,
                source_hash="e" * 64,
                task_id="csv_fields",
                split="development",
                repetition=0,
                purpose="development",
                case_set="hidden",
            )
        )

    assert list(fixture.scratch.iterdir()) == []
