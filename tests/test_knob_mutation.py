from __future__ import annotations

from pathlib import Path

import pytest

from rsi.knob_mutation import (
    ALLOWED_MAX_OUTPUT_CHARS,
    KnobMutationError,
    inspect_runtime_knob_mutation,
)


def _tree(tmp_path: Path, name: str, runtime_source: str) -> Path:
    root = tmp_path / name
    root.mkdir()
    (root / "runtime.py").write_text(runtime_source, encoding="utf-8")
    return root


def _runtime(
    value: str,
    *,
    consecutive_default: str = "3",
    extra: str = "",
    prefix: str = "",
) -> str:
    return (
        f"{prefix}"
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class OrganismConfig:\n"
        f"    max_consecutive_format_errors: int = {consecutive_default}\n"
        f"    max_output_chars: int = {value}\n"
        f"{extra}"
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (2_000, 5_000),
        (2_000, 10_000),
        (2_000, 20_000),
        (5_000, 2_000),
        (5_000, 10_000),
        (5_000, 20_000),
        (10_000, 2_000),
        (10_000, 5_000),
        (10_000, 20_000),
        (20_000, 2_000),
        (20_000, 5_000),
        (20_000, 10_000),
    ],
)
def test_inspector_accepts_only_the_discrete_integer_default_transition(
    tmp_path: Path,
    old: int,
    new: int,
) -> None:
    parent = _tree(tmp_path, "parent", _runtime(str(old)))
    candidate = _tree(tmp_path, "candidate", _runtime(str(new)))

    evidence = inspect_runtime_knob_mutation(
        parent,
        candidate,
        changed_paths=("runtime.py",),
    )

    assert frozenset({2_000, 5_000, 10_000, 20_000}) == ALLOWED_MAX_OUTPUT_CHARS
    assert evidence is not None
    assert evidence.old_value == old
    assert evidence.new_value == new
    assert evidence.covered_lines == frozenset({6})


@pytest.mark.parametrize("candidate_value", ["True", "False", "1999", "2001", "40000"])
def test_inspector_does_not_approve_boolean_or_unlisted_values(
    tmp_path: Path,
    candidate_value: str,
) -> None:
    parent = _tree(tmp_path, "parent", _runtime("10000"))
    candidate = _tree(tmp_path, "candidate", _runtime(candidate_value))

    assert (
        inspect_runtime_knob_mutation(
            parent,
            candidate,
            changed_paths=("runtime.py",),
        )
        is None
    )


def test_inspector_does_not_approve_another_default(tmp_path: Path) -> None:
    parent = _tree(tmp_path, "parent", _runtime("10000"))
    candidate = _tree(
        tmp_path,
        "candidate",
        _runtime("10000", consecutive_default="4"),
    )

    assert (
        inspect_runtime_knob_mutation(
            parent,
            candidate,
            changed_paths=("runtime.py",),
        )
        is None
    )


@pytest.mark.parametrize(
    "candidate_source",
    [
        _runtime("20000", extra="    another_default: int = 1\n"),
        _runtime("20000", prefix="import os\n"),
        _runtime("20000", extra="\nif True:\n    pass\n"),
    ],
)
def test_inspector_does_not_approve_a_second_ast_change(
    tmp_path: Path,
    candidate_source: str,
) -> None:
    parent = _tree(tmp_path, "parent", _runtime("10000"))
    candidate = _tree(tmp_path, "candidate", candidate_source)

    assert (
        inspect_runtime_knob_mutation(
            parent,
            candidate,
            changed_paths=("runtime.py",),
        )
        is None
    )


def test_inspector_does_not_approve_another_changed_file(tmp_path: Path) -> None:
    parent = _tree(tmp_path, "parent", _runtime("10000"))
    candidate = _tree(tmp_path, "candidate", _runtime("20000"))

    assert (
        inspect_runtime_knob_mutation(
            parent,
            candidate,
            changed_paths=("agent.py", "runtime.py"),
        )
        is None
    )


def test_inspector_does_not_approve_a_decorator_change(tmp_path: Path) -> None:
    parent = _tree(tmp_path, "parent", _runtime("10000"))
    candidate = _tree(
        tmp_path,
        "candidate",
        _runtime("20000").replace(
            "@dataclass(frozen=True, slots=True)",
            "@dataclass(frozen=True, slots=False)",
        ),
    )

    assert (
        inspect_runtime_knob_mutation(
            parent,
            candidate,
            changed_paths=("runtime.py",),
        )
        is None
    )


def test_inspector_reports_both_shifted_parent_and_candidate_lines(tmp_path: Path) -> None:
    parent = _tree(
        tmp_path,
        "parent",
        _runtime("10000", prefix="# parent line\n"),
    )
    candidate = _tree(
        tmp_path,
        "candidate",
        _runtime("20000", prefix="# candidate line one\n# candidate line two\n"),
    )

    evidence = inspect_runtime_knob_mutation(
        parent,
        candidate,
        changed_paths=("runtime.py",),
    )

    assert evidence is not None
    assert evidence.covered_lines == frozenset({7, 8})


def test_inspector_compares_type_comment_ast_structure(tmp_path: Path) -> None:
    parent = _tree(
        tmp_path,
        "parent",
        _runtime("10000", prefix="sentinel = None  # type: object\n"),
    )
    candidate = _tree(
        tmp_path,
        "candidate",
        _runtime("20000", prefix="sentinel = None  # type: str\n"),
    )

    assert (
        inspect_runtime_knob_mutation(
            parent,
            candidate,
            changed_paths=("runtime.py",),
        )
        is None
    )


def test_inspector_rejects_a_malformed_source_tree(tmp_path: Path) -> None:
    parent = _tree(tmp_path, "parent", _runtime("10000"))
    candidate = _tree(tmp_path, "candidate", "class OrganismConfig(:\n")

    with pytest.raises(KnobMutationError, match="parse"):
        inspect_runtime_knob_mutation(
            parent,
            candidate,
            changed_paths=("runtime.py",),
        )
