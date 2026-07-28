from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import AnyHttpUrl
from typer.testing import CliRunner

from rsi.budget import TokenUsage
from rsi.cli import app, create_cli, production_application
from rsi.database import Database
from rsi.docker_executor import CapabilityReport
from rsi.evolution import IterationResult
from rsi.models import ExperimentSpec, PricingSnapshot, ResourceLimits, ScoreVector
from rsi.operator import (
    ExperimentContext,
    OperatorValidationError,
    preflight_audit,
    preflight_evolve,
    preflight_resume,
)
from rsi.paths import RuntimePaths
from rsi.sqlite_budget import SqliteBudgetLedger

runner = CliRunner()


class InstrumentedEnvironment(dict[str, str]):
    def __init__(self, values: dict[str, str]) -> None:
        super().__init__(values)
        self.contains_calls = 0
        self.iteration_calls = 0
        self.get_calls = 0

    def __contains__(self, key: object) -> bool:
        if key == "OPENAI_API_KEY":
            self.contains_calls += 1
        return super().__contains__(key)

    def __iter__(self) -> Iterator[str]:
        self.iteration_calls += 1
        return super().__iter__()

    def get(self, key: str, default: str | None = None) -> str | None:
        if key == "OPENAI_API_KEY":
            self.get_calls += 1
        return super().get(key, default)


def _score() -> ScoreVector:
    return ScoreVector(
        successful_runs=1,
        total_runs=1,
        invalid_runs=0,
        task_passes={"dev-task": True},
        usd_cost=Decimal("0.25"),
        wall_seconds=1.0,
    )


def _persisted_experiment(data_root: Path, *, max_usd: str = "5") -> tuple[Database, int]:
    database = Database(data_root / "results.sqlite")
    database.migrate()
    manifest = _spec().canonical_json(max_usd=Decimal(max_usd))
    experiment_id = database.create_experiment(
        hashlib.sha256(manifest.encode()).hexdigest(),
        manifest,
    )
    return database, experiment_id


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
        name="cli-test",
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
            "development": tuple(f"development-{index}" for index in range(8)),
            "promotion": tuple(f"promotion-{index}" for index in range(4)),
            "audit": tuple(f"audit-{index}" for index in range(4)),
        },
        image_digests={
            "solve": "sha256:" + "d" * 64,
            "gateway": "sha256:" + "e" * 64,
            "score": "sha256:" + "f" * 64,
        },
    )


def test_help_exposes_the_complete_operator_workflow() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command in (
        "doctor",
        "corpus",
        "baseline",
        "evolve",
        "resume",
        "audit",
        "inspect",
        "report",
    ):
        assert command in result.stdout


def test_api_bearing_commands_have_no_implicit_spend_default(tmp_path: Path) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text("{}")

    baseline = runner.invoke(app, ["baseline", "--spec", str(spec)])
    evolve = runner.invoke(app, ["evolve", "--experiment", "1", "--iterations", "2"])
    resume = runner.invoke(app, ["resume", "--experiment", "1"])
    audit = runner.invoke(
        app,
        ["audit", "--experiment", "1", "--candidate", "2"],
    )

    for result in (baseline, evolve, resume, audit):
        assert result.exit_code == 2
        assert "--max-usd" in result.output


def test_evolve_requires_positive_iteration_count() -> None:
    result = runner.invoke(
        app,
        [
            "evolve",
            "--experiment",
            "1",
            "--iterations",
            "0",
            "--max-usd",
            "1.00",
        ],
    )

    assert result.exit_code == 2
    assert "--iterations" in result.output


def test_corpus_verify_materializes_and_rechecks_only_trusted_smoke_blueprints(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "runtime"

    first = runner.invoke(
        app,
        [
            "corpus",
            "verify",
            "--profile",
            "smoke",
            "--data-root",
            str(data_root),
        ],
    )
    second = runner.invoke(
        app,
        [
            "corpus",
            "verify",
            "--profile",
            "smoke",
            "--data-root",
            str(data_root),
        ],
    )

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    payload = json.loads(first.stdout)
    assert payload["profile"] == "smoke"
    assert payload["task_counts"] == {
        "audit": 0,
        "development": 2,
        "promotion": 1,
    }
    assert payload["installed"] is True
    assert json.loads(second.stdout)["installed"] is False
    assert (data_root / "private-corpus" / "smoke" / "manifest.json").is_file()


def test_corpus_verify_fails_closed_when_installed_bundle_was_tampered(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "runtime"
    arguments = [
        "corpus",
        "verify",
        "--profile",
        "smoke",
        "--data-root",
        str(data_root),
    ]
    assert runner.invoke(app, arguments).exit_code == 0
    target = data_root / "private-corpus" / "smoke" / "csv_fields" / "candidate" / "README.md"
    target.write_text("tampered\n", encoding="utf-8")

    result = runner.invoke(app, arguments)

    assert result.exit_code == 2
    assert "differs from the trusted blueprint" in result.stderr


def test_corpus_verify_rejects_file_or_symlink_destinations(tmp_path: Path) -> None:
    for kind in ("file", "symlink"):
        data_root = tmp_path / kind / "runtime"
        destination = data_root / "private-corpus" / "smoke"
        destination.parent.mkdir(parents=True)
        if kind == "file":
            destination.write_text("not a corpus\n", encoding="utf-8")
        else:
            target = tmp_path / kind / "external"
            target.mkdir()
            destination.symlink_to(target, target_is_directory=True)

        result = runner.invoke(
            app,
            [
                "corpus",
                "verify",
                "--profile",
                "smoke",
                "--data-root",
                str(data_root),
            ],
        )

        assert result.exit_code == 2
        assert "destination" in result.stderr


def test_inspect_emits_persisted_lifecycle_as_machine_readable_json(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "runtime"
    database, experiment_id = _persisted_experiment(data_root)
    database.register_baseline_organism(
        experiment_id=experiment_id,
        source_hash="a" * 64,
        source_artifact_size_bytes=1,
        source_artifact_relative_path=f"sources/{'a' * 64}.tar",
        development_score=_score(),
    )
    ledger = SqliteBudgetLedger(
        database=database,
        experiment_id=experiment_id,
        phase="baseline",
        provider="openai",
    )
    ledger.reserve(
        call_id="inspect-call",
        model="candidate-exact",
        max_input_tokens=100,
        max_output_tokens=100,
    )
    ledger.settle(
        call_id="inspect-call",
        usage=TokenUsage(
            input_tokens=80,
            cached_input_tokens=20,
            output_tokens=40,
        ),
    )

    result = runner.invoke(
        app,
        [
            "inspect",
            "--experiment",
            str(experiment_id),
            "--data-root",
            str(data_root),
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["experiment"]["id"] == experiment_id
    assert payload["organisms"][0]["state"] == "archived"
    assert payload["organisms"][0]["archive_member"] is True
    assert payload["row_counts"]["organisms"] == 1
    assert payload["model_calls"][0]["status"] == "settled"
    assert payload["model_calls"][0]["input_tokens"] == 80
    assert payload["experiment_transitions"][0]["to_status"] == "open"
    assert "manifest_json" not in payload["experiment"]


def test_report_renders_database_evidence_to_trusted_runtime_root(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "runtime"
    database, experiment_id = _persisted_experiment(data_root)
    database.register_baseline_organism(
        experiment_id=experiment_id,
        source_hash="a" * 64,
        source_artifact_size_bytes=1,
        source_artifact_relative_path=f"sources/{'a' * 64}.tar",
        development_score=_score(),
    )

    result = runner.invoke(
        app,
        [
            "report",
            "--experiment",
            str(experiment_id),
            "--data-root",
            str(data_root),
        ],
    )

    assert result.exit_code == 0, result.output
    paths = [Path(line) for line in result.stdout.splitlines()]
    assert {path.suffix for path in paths} == {".json", ".md", ".html"}
    payload = json.loads((data_root / "reports" / f"experiment-{experiment_id}.json").read_text())
    assert payload["experiment_id"] == experiment_id
    assert payload["lineage"][0]["mutation_hypothesis"] == "Original baseline"
    assert payload["evaluations"][0]["split"] == "development"


def test_baseline_rejects_invalid_spec_without_creating_an_experiment(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "runtime"
    spec = tmp_path / "spec.json"
    spec.write_text("{}\n", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "baseline",
            "--spec",
            str(spec),
            "--max-usd",
            "5",
            "--data-root",
            str(data_root),
        ],
    )

    assert result.exit_code == 2
    assert "invalid experiment spec" in result.stderr
    database = Database(data_root / "results.sqlite")
    assert not database.path.exists()


def test_baseline_fails_closed_before_persistence_when_corpus_is_not_verified(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "runtime"
    spec = tmp_path / "spec.json"
    spec.write_text(_spec().model_dump_json(), encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "baseline",
            "--spec",
            str(spec),
            "--max-usd",
            "5",
            "--data-root",
            str(data_root),
        ],
    )

    assert result.exit_code == 2
    assert "verified full corpus" in result.stderr
    assert not (data_root / "results.sqlite").exists()


@pytest.mark.parametrize("command", ("evolve", "resume", "audit"))
def test_existing_experiment_commands_reject_cli_budget_drift_before_paid_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    data_root = tmp_path / "runtime"
    database, experiment_id = _persisted_experiment(data_root, max_usd="5")
    baseline_id = database.register_baseline_organism(
        experiment_id=experiment_id,
        source_hash="a" * 64,
        source_artifact_size_bytes=1,
        source_artifact_relative_path=f"sources/{'a' * 64}.tar",
        development_score=_score(),
    )
    arguments = [
        command,
        "--experiment",
        str(experiment_id),
    ]
    if command == "evolve":
        arguments.extend(["--iterations", "1"])
    elif command == "resume":
        database.create_or_get_mutation(
            experiment_id=experiment_id,
            parent_id=baseline_id,
            iteration=0,
            idempotency_key=f"experiment:{experiment_id}:iteration:0",
            selection_json="{}",
        )
    else:
        candidate_id = database.create_organism(
            experiment_id,
            "b" * 64,
            baseline_id,
            "promoted",
        )
        with database.connect() as connection, connection:
            connection.execute(
                "UPDATE experiments SET status = 'closed' WHERE id = ?",
                (experiment_id,),
            )
        arguments.extend(["--candidate", str(candidate_id)])
    arguments.extend(
        [
            "--max-usd",
            "6",
            "--data-root",
            str(data_root),
        ]
    )
    events: list[str] = []

    def factory(
        _paths: RuntimePaths,
        _context: ExperimentContext,
        _api_key: str,
    ) -> RecordingApplication:
        events.append("application")
        return RecordingApplication()

    def read_key() -> str:
        events.append("key")
        return "must-not-be-read"

    cli = create_cli(application_factory=factory, api_key_reader=read_key)
    monkeypatch.setattr(
        "rsi.cli._require_paid_system",
        lambda _paths, _context: events.append("doctor"),
    )

    result = runner.invoke(
        cli,
        arguments,
    )

    assert result.exit_code == 2
    assert "does not match frozen experiment budget" in result.stderr
    assert events == []


def test_evolve_refuses_any_incomplete_mutation_and_resume_accepts_exactly_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "runtime"
    database, experiment_id = _persisted_experiment(data_root)
    baseline = database.register_baseline_organism(
        experiment_id=experiment_id,
        source_hash="a" * 64,
        source_artifact_size_bytes=1,
        source_artifact_relative_path=f"sources/{'a' * 64}.tar",
        development_score=_score(),
    )
    database.create_or_get_mutation(
        experiment_id=experiment_id,
        parent_id=baseline,
        iteration=0,
        idempotency_key=f"experiment:{experiment_id}:iteration:0",
        selection_json="{}",
    )
    monkeypatch.setattr("rsi.operator._require_corpus_matches", lambda *_: None)
    paths = RuntimePaths.from_root(data_root)

    with pytest.raises(OperatorValidationError, match="outstanding"):
        preflight_evolve(
            database=database,
            paths=paths,
            experiment_id=experiment_id,
            iterations=1,
            max_usd=Decimal("5"),
        )
    context = preflight_resume(
        database=database,
        paths=paths,
        experiment_id=experiment_id,
        max_usd=Decimal("5"),
    )
    assert context.experiment_id == experiment_id

    database.create_or_get_mutation(
        experiment_id=experiment_id,
        parent_id=baseline,
        iteration=1,
        idempotency_key=f"experiment:{experiment_id}:iteration:1",
        selection_json="{}",
    )
    with pytest.raises(OperatorValidationError, match="exactly one"):
        preflight_resume(
            database=database,
            paths=paths,
            experiment_id=experiment_id,
            max_usd=Decimal("5"),
        )


def test_audit_rejects_candidate_outside_requested_experiment(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "runtime"
    database, first = _persisted_experiment(data_root)
    second_manifest = '{"max_usd":"5","seed":9}'
    second = database.create_experiment(
        hashlib.sha256(second_manifest.encode()).hexdigest(),
        second_manifest,
    )
    candidate = database.create_organism(second, "b" * 64, None, "promoted")
    with database.connect() as connection, connection:
        connection.execute("UPDATE experiments SET status = 'closed' WHERE id = ?", (first,))

    result = runner.invoke(
        app,
        [
            "audit",
            "--experiment",
            str(first),
            "--candidate",
            str(candidate),
            "--max-usd",
            "5",
            "--data-root",
            str(data_root),
        ],
    )

    assert result.exit_code == 2
    assert "does not belong to experiment" in result.stderr


class RecordingApplication:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int | None]] = []
        self.error: Exception | None = None
        self.result_status = "applied"
        self.baseline_experiment_id = 41

    def baseline(self, context: ExperimentContext) -> int:
        self._raise_if_needed()
        self.calls.append(("baseline", context.experiment_id))
        return self.baseline_experiment_id

    def evolve(
        self,
        context: ExperimentContext,
        *,
        iterations: int,
    ) -> tuple[IterationResult, ...]:
        self._raise_if_needed()
        self.calls.append(("evolve", iterations))
        return (
            IterationResult(
                mutation_id=7,
                organism_id=9,
                status=self.result_status,
            ),
        )

    def resume(self, context: ExperimentContext) -> IterationResult:
        self._raise_if_needed()
        self.calls.append(("resume", context.experiment_id))
        return IterationResult(
            mutation_id=7,
            organism_id=9,
            status=self.result_status,
        )

    def audit(self, context: ExperimentContext, *, candidate_id: int) -> None:
        self._raise_if_needed()
        self.calls.append(("audit", candidate_id))

    def _raise_if_needed(self) -> None:
        if self.error is not None:
            raise self.error


def _context(
    *,
    experiment_id: int | None,
    status: str,
) -> ExperimentContext:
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


def test_injected_cli_executes_all_paid_lifecycle_commands_after_doctor_and_key_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application = RecordingApplication()
    events: list[str] = []
    created_with: list[tuple[ExperimentContext, str]] = []

    def factory(
        paths: RuntimePaths,
        context: ExperimentContext,
        api_key: str,
    ) -> RecordingApplication:
        assert paths.root == (tmp_path / "runtime").resolve()
        if context.experiment_id is None:
            database = Database(paths.database)
            database.migrate()
            application.baseline_experiment_id = database.get_or_create_experiment(
                context.manifest_hash,
                context.manifest_json,
            )
        events.append("factory")
        created_with.append((context, api_key))
        return application

    def read_key() -> str:
        events.append("key")
        return "sk-environment-only"

    cli = create_cli(application_factory=factory, api_key_reader=read_key)

    def paid_preflight(_paths: RuntimePaths, context: ExperimentContext) -> None:
        assert context.spec.image_digests == {
            "solve": "sha256:" + "d" * 64,
            "gateway": "sha256:" + "e" * 64,
            "score": "sha256:" + "f" * 64,
        }
        events.append("doctor")

    monkeypatch.setattr("rsi.cli._require_paid_system", paid_preflight)
    monkeypatch.setattr(
        "rsi.cli.preflight_baseline",
        lambda **_kwargs: _context(experiment_id=None, status="new"),
    )
    monkeypatch.setattr(
        "rsi.cli.preflight_evolve",
        lambda **_kwargs: _context(experiment_id=41, status="open"),
    )
    monkeypatch.setattr(
        "rsi.cli.preflight_resume",
        lambda **_kwargs: _context(experiment_id=41, status="open"),
    )
    monkeypatch.setattr(
        "rsi.cli.preflight_audit",
        lambda **_kwargs: _context(experiment_id=41, status="closed"),
    )
    spec = tmp_path / "spec.json"
    spec.write_text(_spec().model_dump_json(), encoding="utf-8")
    Database(tmp_path / "runtime" / "results.sqlite").migrate()
    root_arguments = ["--max-usd", "5", "--data-root", str(tmp_path / "runtime")]

    results = (
        runner.invoke(cli, ["baseline", "--spec", str(spec), *root_arguments]),
        runner.invoke(
            cli,
            [
                "evolve",
                "--experiment",
                "41",
                "--iterations",
                "1",
                *root_arguments,
            ],
        ),
        runner.invoke(cli, ["resume", "--experiment", "41", *root_arguments]),
        runner.invoke(
            cli,
            [
                "audit",
                "--experiment",
                "41",
                "--candidate",
                "9",
                *root_arguments,
            ],
        ),
    )

    assert [result.exit_code for result in results] == [0, 0, 0, 0]
    assert application.calls == [
        ("baseline", None),
        ("evolve", 1),
        ("resume", 41),
        ("audit", 9),
    ]
    assert events == ["doctor", "key", "factory"] * 4
    assert [api_key for _context_value, api_key in created_with] == ["sk-environment-only"] * 4
    output = "".join(result.output for result in results)
    assert "experiment=41" in output
    assert "mutation=7 status=applied" in output
    assert "audit candidate=9 status=complete" in output
    assert "sk-environment-only" not in output


def test_paid_cli_failure_is_nonzero_and_never_echoes_secret_exception_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application = RecordingApplication()
    application.error = RuntimeError("upstream rejected sk-secret-material")
    cli = create_cli(
        application_factory=lambda _paths, _context_value, _key: application,
        api_key_reader=lambda: "sk-secret-material",
    )
    monkeypatch.setattr("rsi.cli._require_paid_system", lambda _paths, _context: None)
    monkeypatch.setattr(
        "rsi.cli.preflight_resume",
        lambda **_kwargs: _context(experiment_id=41, status="open"),
    )
    Database(tmp_path / "runtime" / "results.sqlite").migrate()

    result = runner.invoke(
        cli,
        [
            "resume",
            "--experiment",
            "41",
            "--max-usd",
            "5",
            "--data-root",
            str(tmp_path / "runtime"),
        ],
    )

    assert result.exit_code == 3
    assert "resume execution failed: RuntimeError" in result.stderr
    assert "sk-secret-material" not in result.output


def test_paid_cli_factory_failure_is_type_only_and_never_echoes_exception_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def factory(
        _paths: RuntimePaths,
        _context_value: ExperimentContext,
        _key: str,
    ) -> RecordingApplication:
        raise RuntimeError("factory rejected sk-factory-secret")

    cli = create_cli(
        application_factory=factory,
        api_key_reader=lambda: "sk-factory-secret",
    )
    monkeypatch.setattr("rsi.cli._require_paid_system", lambda _paths, _context: None)
    monkeypatch.setattr(
        "rsi.cli.preflight_resume",
        lambda **_kwargs: _context(experiment_id=41, status="open"),
    )
    Database(tmp_path / "runtime" / "results.sqlite").migrate()

    result = runner.invoke(
        cli,
        [
            "resume",
            "--experiment",
            "41",
            "--max-usd",
            "5",
            "--data-root",
            str(tmp_path / "runtime"),
        ],
    )

    assert result.exit_code == 3
    assert "resume execution failed: RuntimeError" in result.stderr
    assert "factory rejected" not in result.output
    assert "sk-factory-secret" not in result.output


def test_factory_validation_failure_drops_secret_context_and_key_traceback_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-validation-factory-secret"

    def factory(
        _paths: RuntimePaths,
        _context_value: ExperimentContext,
        _key: str,
    ) -> RecordingApplication:
        raise OperatorValidationError(f"factory rejected {secret}")

    cli = create_cli(
        application_factory=factory,
        api_key_reader=lambda: secret,
    )
    monkeypatch.setattr("rsi.cli._require_paid_system", lambda _paths, _context: None)
    monkeypatch.setattr(
        "rsi.cli.preflight_resume",
        lambda **_kwargs: _context(experiment_id=41, status="open"),
    )
    Database(tmp_path / "runtime" / "results.sqlite").migrate()

    result = runner.invoke(
        cli,
        [
            "resume",
            "--experiment",
            "41",
            "--max-usd",
            "5",
            "--data-root",
            str(tmp_path / "runtime"),
        ],
    )

    assert result.exit_code == 3
    assert "resume execution failed: OperatorValidationError" in result.stderr
    assert secret not in result.output
    assert result.exception is not None
    exception_chain: list[BaseException] = []
    chained: BaseException | None = result.exception
    while chained is not None:
        exception_chain.append(chained)
        chained = chained.__cause__ or chained.__context__
    assert all(secret not in str(error) for error in exception_chain)
    assert not any(isinstance(error, OperatorValidationError) for error in exception_chain)
    traceback = result.exc_info[2] if result.exc_info is not None else None
    while traceback is not None:
        assert secret not in repr(traceback.tb_frame.f_locals)
        if traceback.tb_frame.f_code.co_name == "_application":
            assert "api_key" not in traceback.tb_frame.f_locals
        traceback = traceback.tb_next


@pytest.mark.parametrize("command", ("evolve", "resume"))
@pytest.mark.parametrize(
    "status",
    ("forbidden", "broken", "duplicate", "interrupted", "budget_exhausted", "tampered"),
)
def test_paid_cli_persisted_fail_closed_status_exits_nonzero_after_printing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    status: str,
) -> None:
    application = RecordingApplication()
    application.result_status = status
    cli = create_cli(
        application_factory=lambda _paths, _context_value, _key: application,
        api_key_reader=lambda: "sk-memory-only",
    )
    monkeypatch.setattr("rsi.cli._require_paid_system", lambda _paths, _context: None)
    monkeypatch.setattr(
        f"rsi.cli.preflight_{command}",
        lambda **_kwargs: _context(experiment_id=41, status="open"),
    )
    Database(tmp_path / "runtime" / "results.sqlite").migrate()
    arguments = [command, "--experiment", "41"]
    if command == "evolve":
        arguments.extend(["--iterations", "1"])
    arguments.extend(
        [
            "--max-usd",
            "5",
            "--data-root",
            str(tmp_path / "runtime"),
        ]
    )

    result = runner.invoke(cli, arguments)

    assert result.exit_code == 3
    assert f"mutation=7 status={status}" in result.stdout


def test_complete_audit_replay_does_not_require_remaining_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "runtime"
    database, experiment_id = _persisted_experiment(data_root)
    baseline_id = database.register_baseline_organism(
        experiment_id=experiment_id,
        source_hash="a" * 64,
        source_artifact_size_bytes=1,
        source_artifact_relative_path=f"sources/{'a' * 64}.tar",
        development_score=_score(),
    )
    candidate_id = database.create_organism(
        experiment_id,
        "b" * 64,
        baseline_id,
        "promoted",
    )
    for organism_id in (baseline_id, candidate_id):
        for task_id in _spec().task_ids["audit"]:
            evaluation_id = database.create_or_get_evaluation(
                experiment_id=experiment_id,
                organism_id=organism_id,
                task_id=task_id,
                split="audit",
                repetition=0,
                purpose="audit",
                case_set="hidden",
            )
            database.start_evaluation(evaluation_id)
            digest = hashlib.sha256(f"{organism_id}:{task_id}".encode()).hexdigest()
            database.finish_evaluation(
                evaluation_id,
                status="valid",
                score=ScoreVector(
                    successful_runs=1,
                    total_runs=1,
                    invalid_runs=0,
                    task_passes={task_id: True},
                    usd_cost=Decimal("0.01"),
                    wall_seconds=0.1,
                ),
                artifact_digest=digest,
                artifact_kind="evaluation-result",
                artifact_size_bytes=1,
                artifact_relative_path=f"evaluations/{digest}.json",
                detail="complete audit fixture",
            )
    with database.connect() as connection, connection:
        connection.execute(
            "UPDATE experiments SET status = 'closed' WHERE id = ?",
            (experiment_id,),
        )
    ledger = SqliteBudgetLedger(
        database=database,
        experiment_id=experiment_id,
        phase="audit-fixture",
        provider="openai",
    )
    ledger.reserve(
        call_id="exactly-exhausted",
        model="candidate-exact",
        max_input_tokens=1_000_000,
        max_output_tokens=1_000_000,
    )
    ledger.settle(
        call_id="exactly-exhausted",
        usage=TokenUsage(
            input_tokens=1_000_000,
            cached_input_tokens=0,
            output_tokens=1_000_000,
        ),
    )
    assert ledger.remaining_usd == Decimal(0)
    monkeypatch.setattr("rsi.operator._require_corpus_matches", lambda *_: None)

    context = preflight_audit(
        database=database,
        paths=RuntimePaths.from_root(data_root),
        experiment_id=experiment_id,
        candidate_id=candidate_id,
        max_usd=Decimal("5"),
    )

    assert context.status == "closed"


def test_unfinished_audit_requires_budget_remaining_when_exactly_exhausted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "runtime"
    database, experiment_id = _persisted_experiment(data_root)
    baseline_id = database.register_baseline_organism(
        experiment_id=experiment_id,
        source_hash="a" * 64,
        source_artifact_size_bytes=1,
        source_artifact_relative_path=f"sources/{'a' * 64}.tar",
        development_score=_score(),
    )
    candidate_id = database.create_organism(
        experiment_id,
        "b" * 64,
        baseline_id,
        "promoted",
    )
    with database.connect() as connection, connection:
        connection.execute(
            "UPDATE experiments SET status = 'closed' WHERE id = ?",
            (experiment_id,),
        )
    ledger = SqliteBudgetLedger(
        database=database,
        experiment_id=experiment_id,
        phase="audit-fixture",
        provider="openai",
    )
    ledger.reserve(
        call_id="exactly-exhausted",
        model="candidate-exact",
        max_input_tokens=1_000_000,
        max_output_tokens=1_000_000,
    )
    ledger.settle(
        call_id="exactly-exhausted",
        usage=TokenUsage(
            input_tokens=1_000_000,
            cached_input_tokens=0,
            output_tokens=1_000_000,
        ),
    )
    assert ledger.remaining_usd == Decimal(0)
    monkeypatch.setattr("rsi.operator._require_corpus_matches", lambda *_: None)

    with pytest.raises(OperatorValidationError, match="budget is exhausted"):
        preflight_audit(
            database=database,
            paths=RuntimePaths.from_root(data_root),
            experiment_id=experiment_id,
            candidate_id=candidate_id,
            max_usd=Decimal("5"),
        )


def test_baseline_prints_status_reloaded_from_the_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "runtime"

    class PersistingApplication(RecordingApplication):
        def baseline(self, context: ExperimentContext) -> int:
            database = Database(data_root / "results.sqlite")
            database.migrate()
            experiment_id = database.create_experiment(
                context.manifest_hash,
                context.manifest_json,
            )
            with database.connect() as connection, connection:
                connection.execute(
                    "UPDATE experiments SET status = 'closed' WHERE id = ?",
                    (experiment_id,),
                )
            return experiment_id

    cli = create_cli(
        application_factory=lambda _paths, _context_value, _key: PersistingApplication(),
        api_key_reader=lambda: "sk-memory-only",
    )
    monkeypatch.setattr("rsi.cli._require_paid_system", lambda _paths, _context: None)
    monkeypatch.setattr(
        "rsi.cli.preflight_baseline",
        lambda **_kwargs: _context(experiment_id=None, status="new"),
    )
    spec = tmp_path / "spec.json"
    spec.write_text(_spec().model_dump_json(), encoding="utf-8")

    result = runner.invoke(
        cli,
        [
            "baseline",
            "--spec",
            str(spec),
            "--max-usd",
            "5",
            "--data-root",
            str(data_root),
        ],
    )

    assert result.exit_code == 0
    assert "status=closed" in result.stdout


def test_production_application_factory_composes_real_components_without_work(
    tmp_path: Path,
) -> None:
    paths = RuntimePaths.from_root(tmp_path / "runtime")
    paths.initialize(project_root=Path.cwd())
    context = _context(experiment_id=None, status="new")

    application = production_application(paths, context, "sk-in-memory-only")

    assert application.database.path == paths.database
    assert application.source_repository.__class__.__name__ == "OrganismSourceRepository"
    assert application.controller.__class__.__name__ == "EvolutionController"
    assert "sk-in-memory-only" not in repr(application)


def test_real_paid_orchestration_reads_environment_value_once_after_doctor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    application = RecordingApplication()

    def factory(
        paths: RuntimePaths,
        context_value: ExperimentContext,
        api_key: str,
    ) -> RecordingApplication:
        database = Database(paths.database)
        database.migrate()
        application.baseline_experiment_id = database.get_or_create_experiment(
            context_value.manifest_hash,
            context_value.manifest_json,
        )
        events.append(f"factory:{api_key}")
        return application

    cli = create_cli(application_factory=factory)
    monkeypatch.setattr(
        "rsi.cli.preflight_baseline",
        lambda **_kwargs: _context(experiment_id=None, status="new"),
    )
    monkeypatch.setattr("rsi.doctor.LocalSystem.python_version", lambda _self: (3, 12))
    monkeypatch.setattr("rsi.doctor.LocalSystem.machine", lambda _self: "arm64")
    monkeypatch.setattr(
        "rsi.doctor.LocalSystem.docker_server_version",
        lambda _self: "28.0",
    )
    monkeypatch.setattr(
        "rsi.doctor.LocalSystem.docker_platform",
        lambda _self: "linux/arm64",
    )
    monkeypatch.setattr(
        "rsi.doctor.LocalSystem.docker_context",
        lambda _self: "orbstack",
    )
    monkeypatch.setattr(
        "rsi.doctor.LocalSystem.free_disk_bytes",
        lambda _self, _path: 100 * 1024**3,
    )
    monkeypatch.setattr(
        "rsi.docker_executor.LocalDockerExecutor.probe_capabilities",
        lambda _self, _image: CapabilityReport(
            usable=True,
            failures=(),
            docker_context="orbstack",
            docker_endpoint="unix:///private/tmp/orbstack.sock",
            server_api_version="1.47",
            server_os="linux",
            server_architecture="arm64",
            cgroup_version="2",
            seccomp_enabled=True,
            image_os="linux",
            image_architecture="arm64",
            image_digest_verified=True,
        ),
    )
    spec = tmp_path / "spec.json"
    spec.write_text(_spec().model_dump_json(), encoding="utf-8")

    present = InstrumentedEnvironment({"OPENAI_API_KEY": "sk-read-once-secret"})
    monkeypatch.setattr("rsi.doctor.os.environ", present)
    result = runner.invoke(
        cli,
        [
            "baseline",
            "--spec",
            str(spec),
            "--max-usd",
            "5",
            "--data-root",
            str(tmp_path / "runtime-present"),
        ],
    )

    assert result.exit_code == 0
    assert present.contains_calls == 0
    assert present.iteration_calls == 1
    assert present.get_calls == 1
    assert events == ["factory:sk-read-once-secret"]
    assert "sk-read-once-secret" not in result.output

    empty = InstrumentedEnvironment({"OPENAI_API_KEY": ""})
    monkeypatch.setattr("rsi.doctor.os.environ", empty)
    empty_result = runner.invoke(
        cli,
        [
            "baseline",
            "--spec",
            str(spec),
            "--max-usd",
            "5",
            "--data-root",
            str(tmp_path / "runtime-empty"),
        ],
    )
    assert empty_result.exit_code == 2
    assert empty.contains_calls == 0
    assert empty.iteration_calls == 1
    assert empty.get_calls == 1
    assert "sk-read-once-secret" not in empty_result.output

    missing = InstrumentedEnvironment({})
    monkeypatch.setattr("rsi.doctor.os.environ", missing)
    missing_result = runner.invoke(
        cli,
        [
            "baseline",
            "--spec",
            str(spec),
            "--max-usd",
            "5",
            "--data-root",
            str(tmp_path / "runtime-missing"),
        ],
    )
    assert missing_result.exit_code == 2
    assert missing.contains_calls == 0
    assert missing.iteration_calls == 1
    assert missing.get_calls == 0
    assert "sk-read-once-secret" not in missing_result.output
