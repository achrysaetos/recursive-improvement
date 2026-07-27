from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from rsi.corpus import (
    CATALOG,
    CorpusMaterializationError,
    get_blueprint,
    materialize_corpus,
    profile_blueprints,
)

EXPECTED_IDS = {
    "csv_fields",
    "port_parser",
    "iso_date",
    "config_keys",
    "normalize_names",
    "group_totals",
    "dedupe_records",
    "redact_secrets",
    "binary_search",
    "bracket_check",
    "top_k",
    "interval_merge",
    "mini_cache",
    "user_service",
    "event_bus",
    "pagination_api",
}


def test_catalog_has_expected_categories_and_stratified_splits() -> None:
    assert {blueprint.id for blueprint in CATALOG} == EXPECTED_IDS
    assert Counter(blueprint.category for blueprint in CATALOG) == {
        "parsing": 4,
        "transformations": 4,
        "algorithms": 4,
        "multi_file": 4,
    }
    assert Counter(blueprint.split for blueprint in CATALOG) == {
        "development": 8,
        "promotion": 4,
        "audit": 4,
    }


def test_smoke_profile_has_two_development_and_one_promotion_task() -> None:
    smoke = profile_blueprints("smoke")

    assert len(smoke) == 3
    assert Counter(blueprint.split for blueprint in smoke) == {
        "development": 2,
        "promotion": 1,
    }
    assert not any(blueprint.split == "audit" for blueprint in smoke)


def test_unknown_task_and_profile_are_rejected() -> None:
    with pytest.raises(KeyError, match="unknown task"):
        get_blueprint("not-a-task")
    with pytest.raises(ValueError, match="profile"):
        profile_blueprints("tiny")  # type: ignore[arg-type]


def test_materialization_rejects_project_git_tree(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / ".git").mkdir()

    with pytest.raises(CorpusMaterializationError, match="outside Git"):
        materialize_corpus(
            project_root / "private-corpus",
            project_root=project_root,
            profile="smoke",
        )


def test_materialized_bundles_are_deterministic_and_keep_oracles_private(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / ".git").mkdir()
    first = materialize_corpus(
        tmp_path / "private-one",
        project_root=project_root,
        profile="smoke",
    )
    second = materialize_corpus(
        tmp_path / "private-two",
        project_root=project_root,
        profile="smoke",
    )

    assert first.bundle_digest == second.bundle_digest
    assert [task.bundle_digest for task in first.tasks] == [
        task.bundle_digest for task in second.tasks
    ]
    assert [task.candidate_digest for task in first.tasks] == [
        task.candidate_digest for task in second.tasks
    ]

    for task in first.tasks:
        candidate_files = {
            path.relative_to(task.candidate_root).as_posix()
            for path in task.candidate_root.rglob("*")
            if path.is_file()
        }
        assert "pyproject.toml" in candidate_files
        assert "tests/test_visible.py" in candidate_files
        assert "src/challenge/solution.py" in candidate_files
        assert all("oracle" not in path for path in candidate_files)
        assert all("trusted" not in path for path in candidate_files)
        assert all("gold" not in path for path in candidate_files)

        trusted_files = {
            path.relative_to(task.trusted_root).as_posix()
            for path in task.trusted_root.rglob("*")
            if path.is_file()
        }
        assert {
            "generator.py",
            "hidden-inputs.jsonl",
            "oracle-results.jsonl",
            "reserved-inputs.jsonl",
            "reserved-oracle-results.jsonl",
            "gold.patch",
            "resource-limits.json",
            "tamper-negative.json",
        } <= trusted_files


def test_every_blueprint_declares_required_measurement_inputs() -> None:
    for blueprint in CATALOG:
        assert blueprint.statement.strip()
        assert blueprint.visible_cases
        assert blueprint.hidden_cases
        assert blueprint.reserved_cases
        assert {case.id for case in blueprint.hidden_cases}.isdisjoint(
            case.id for case in blueprint.reserved_cases
        )
        assert not any(
            marker in case.id.casefold()
            for case in (*blueprint.hidden_cases, *blueprint.reserved_cases)
            for marker in ("hidden", "reserved", "replay")
        )
        hidden_payloads = {
            json.dumps(case.input, sort_keys=True, separators=(",", ":"))
            for case in blueprint.hidden_cases
        }
        reserved_payloads = {
            json.dumps(case.input, sort_keys=True, separators=(",", ":"))
            for case in blueprint.reserved_cases
        }
        assert hidden_payloads.isdisjoint(reserved_payloads)
        assert not any(
            key.startswith("__rsi")
            for case in blueprint.reserved_cases
            for key in _mapping_keys(case.input)
        )
        assert not any(
            "reserved" in value.casefold()
            for case in blueprint.reserved_cases
            for value in _string_values(case.input)
        )
        assert blueprint.tamper_negative
        assert blueprint.limits.wall_seconds > 0
        assert blueprint.oracle(blueprint.visible_cases[0].input) == (
            blueprint.visible_cases[0].expected
        )


def _mapping_keys(value: object) -> tuple[str, ...]:
    if isinstance(value, dict):
        return tuple(value) + tuple(
            key for nested in value.values() for key in _mapping_keys(nested)
        )
    if isinstance(value, list):
        return tuple(key for nested in value for key in _mapping_keys(nested))
    return ()


def _string_values(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, dict):
        return tuple(text for nested in value.values() for text in _string_values(nested))
    if isinstance(value, list):
        return tuple(text for nested in value for text in _string_values(nested))
    return ()


def test_smoke_buggy_repositories_fail_and_gold_repositories_pass(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    materialized = materialize_corpus(
        tmp_path / "private-corpus",
        project_root=project_root,
        profile="smoke",
    )

    for task in materialized.tasks:
        buggy = _run_pytest(task.candidate_root)
        gold = _run_pytest(task.gold_root)
        assert buggy.returncode != 0, f"{task.id} buggy baseline unexpectedly passed"
        assert gold.returncode == 0, f"{task.id} gold failed:\n{gold.stdout}\n{gold.stderr}"


def _run_pytest(repository: Path) -> subprocess.CompletedProcess[str]:
    environment = {
        "PATH": os.environ.get("PATH", os.defpath),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=repository,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
