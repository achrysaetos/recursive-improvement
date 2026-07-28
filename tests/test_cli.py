from __future__ import annotations

import hashlib
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import AnyHttpUrl
from typer.testing import CliRunner

from rsi.budget import TokenUsage
from rsi.cli import app
from rsi.database import Database
from rsi.models import ExperimentSpec, PricingSnapshot, ResourceLimits, ScoreVector
from rsi.operator import (
    OperatorValidationError,
    preflight_evolve,
    preflight_resume,
)
from rsi.paths import RuntimePaths
from rsi.sqlite_budget import SqliteBudgetLedger

runner = CliRunner()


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


def test_existing_experiment_commands_reject_cli_budget_drift(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "runtime"
    database, experiment_id = _persisted_experiment(data_root, max_usd="5")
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
            "evolve",
            "--experiment",
            str(experiment_id),
            "--iterations",
            "1",
            "--max-usd",
            "6",
            "--data-root",
            str(data_root),
        ],
    )

    assert result.exit_code == 2
    assert "does not match frozen experiment budget" in result.stderr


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
