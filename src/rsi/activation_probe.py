"""Trusted parsing of the untrusted activation-probe result.

V1 deliberately treats all per-line coverage as unavailable: Python code under
test can tamper with any tracer in its own interpreter.  The fixed probe may
classify executable lines statically, but this parser rejects candidate-process
coverage claims and leaves every changed executable line uncovered.
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from types import CodeType
from typing import cast

from rsi.mutations import ActivationReport, ValidatedMutation

_MAX_PROBE_OUTPUT_BYTES = 1_048_576
_EXPECTED_FIELDS = {
    "schema",
    "imports_ok",
    "scripted_probe_ok",
    "executable_lines",
    "covered_lines",
    "rendered_prompt_paths",
}
_DIFF_HEADER = re.compile(r"^diff --git a/(?P<old>\S+) b/(?P<new>\S+)$")
_HUNK_HEADER = re.compile(
    r"^@@ -(?P<old>[0-9]+)(?:,[0-9]+)? "
    r"\+(?P<new>[0-9]+)(?:,[0-9]+)? @@(?: .*)?$"
)


class ActivationOutputError(ValueError):
    """The probe did not emit one strict, internally consistent document."""


def build_activation_report(
    mutation: ValidatedMutation,
    raw_output: str,
    *,
    parent_executable_lines: dict[str, frozenset[int]],
    trusted_covered_lines: dict[str, frozenset[int]] | None = None,
) -> ActivationReport:
    """Parse candidate evidence and retain every changed parent/candidate executable line."""

    document = _parse_document(raw_output)
    executable = _parse_line_map(document["executable_lines"], "executable_lines")
    covered = _parse_line_map(document["covered_lines"], "covered_lines")
    if set(executable) != set(covered):
        raise ActivationOutputError(
            "covered_lines and executable_lines must name the same source paths"
        )
    if any(not lines <= executable[path] for path, lines in covered.items()):
        raise ActivationOutputError("covered lines must be a subset of executable lines")
    if any(covered.values()):
        raise ActivationOutputError("candidate-process coverage evidence is not trusted in v1")
    rendered = _parse_path_list(
        document["rendered_prompt_paths"],
        "rendered_prompt_paths",
    )
    imports_ok = _strict_bool(document["imports_ok"], "imports_ok")
    scripted_probe_ok = _strict_bool(
        document["scripted_probe_ok"],
        "scripted_probe_ok",
    )
    added_lines, removed_lines = _changed_lines(mutation)
    trusted_covered = trusted_covered_lines or {}

    changed_executable: dict[str, frozenset[int]] = {}
    changed_covered: dict[str, frozenset[int]] = {}
    for path in mutation.changed_paths:
        if not path.endswith(".py"):
            continue
        if imports_ok and path not in executable:
            raise ActivationOutputError(
                f"probe omitted changed Python path from line inventory: {path}"
            )
        executable_for_path = executable.get(path, frozenset())
        changed = (added_lines.get(path, frozenset()) & executable_for_path) | (
            removed_lines.get(path, frozenset()) & parent_executable_lines.get(path, frozenset())
        )
        changed_executable[path] = changed
        changed_covered[path] = trusted_covered.get(path, frozenset()) & changed

    return ActivationReport(
        imports_ok=imports_ok,
        scripted_probe_ok=scripted_probe_ok,
        executable_lines=changed_executable,
        covered_lines=changed_covered,
        rendered_prompt_paths=rendered,
    )


def _parse_document(raw_output: str) -> dict[str, object]:
    if (
        not raw_output
        or len(raw_output.encode("utf-8")) > _MAX_PROBE_OUTPUT_BYTES
        or "\r" in raw_output
        or not raw_output.endswith("\n")
        or raw_output.count("\n") != 1
    ):
        raise ActivationOutputError("probe output must be exactly one bounded JSON line")
    try:
        value = json.loads(raw_output, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, UnicodeError, ValueError) as error:
        raise ActivationOutputError("probe output is not strict JSON") from error
    if not isinstance(value, dict) or set(value) != _EXPECTED_FIELDS:
        raise ActivationOutputError("probe output fields do not match the schema")
    if type(value["schema"]) is not int or value["schema"] != 1:
        raise ActivationOutputError("probe schema version is unsupported")
    return cast(dict[str, object], value)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise ActivationOutputError(f"{label} must be a boolean")
    return value


def _parse_line_map(value: object, label: str) -> dict[str, frozenset[int]]:
    if not isinstance(value, dict):
        raise ActivationOutputError(f"{label} must be an object")
    result: dict[str, frozenset[int]] = {}
    for raw_path, raw_lines in value.items():
        if not isinstance(raw_path, str):
            raise ActivationOutputError(f"{label} contains a non-string path")
        path = _source_path(raw_path)
        if not isinstance(raw_lines, list) or any(
            type(line) is not int or line <= 0 for line in raw_lines
        ):
            raise ActivationOutputError(f"{label}[{path}] must contain positive integers")
        lines = cast(list[int], raw_lines)
        if lines != sorted(set(lines)):
            raise ActivationOutputError(f"{label}[{path}] must be sorted and unique")
        result[path] = frozenset(lines)
    return result


def _parse_path_list(value: object, label: str) -> frozenset[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ActivationOutputError(f"{label} must be an array of source paths")
    paths = [_source_path(cast(str, item)) for item in value]
    if paths != sorted(set(paths)):
        raise ActivationOutputError(f"{label} must be sorted and unique")
    return frozenset(paths)


def _source_path(raw: str) -> str:
    if not raw or "\\" in raw or any(ord(character) < 32 for character in raw):
        raise ActivationOutputError("probe source path is unsafe")
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or path.as_posix() in {".", ""}:
        raise ActivationOutputError("probe source path is unsafe")
    canonical = path.as_posix()
    if raw != canonical:
        raise ActivationOutputError("probe source path is not canonical")
    return canonical


def executable_line_inventory(root: Path) -> dict[str, frozenset[int]]:
    """Statically inventory trusted immutable Python source without executing it."""

    inventory: dict[str, frozenset[int]] = {}
    for path in sorted(root.rglob("*.py")):
        if path.is_symlink() or not path.is_file():
            raise ActivationOutputError("parent source inventory contains an unsafe path")
        relative = path.relative_to(root).as_posix()
        try:
            code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except (OSError, SyntaxError, UnicodeError) as error:
            raise ActivationOutputError(
                f"parent Python source did not compile for inventory: {relative}"
            ) from error
        inventory[relative] = frozenset(_code_lines(code))
    return inventory


def _code_lines(code: CodeType) -> set[int]:
    lines = {
        line_number
        for _start, _end, line_number in code.co_lines()
        if line_number is not None and line_number > 0
    }
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            lines.update(_code_lines(constant))
    return lines


def _changed_lines(
    mutation: ValidatedMutation,
) -> tuple[dict[str, frozenset[int]], dict[str, frozenset[int]]]:
    added: dict[str, set[int]] = {}
    removed: dict[str, set[int]] = {}
    current_path: str | None = None
    next_old_line: int | None = None
    next_new_line: int | None = None
    for line in mutation.proposal.unified_diff.splitlines():
        header = _DIFF_HEADER.fullmatch(line)
        if header is not None:
            current_path = header.group("new")
            added.setdefault(current_path, set())
            removed.setdefault(current_path, set())
            next_old_line = None
            next_new_line = None
            continue
        hunk = _HUNK_HEADER.fullmatch(line)
        if hunk is not None:
            next_old_line = int(hunk.group("old"))
            next_new_line = int(hunk.group("new"))
            continue
        if current_path is None or next_old_line is None or next_new_line is None:
            continue
        if line.startswith("+") and not line.startswith("+++"):
            added[current_path].add(next_new_line)
            next_new_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed[current_path].add(next_old_line)
            next_old_line += 1
        elif line.startswith(" "):
            next_old_line += 1
            next_new_line += 1
        elif line.startswith("\\"):
            continue
        else:
            next_old_line = None
            next_new_line = None
    return (
        {path: frozenset(lines) for path, lines in added.items()},
        {path: frozenset(lines) for path, lines in removed.items()},
    )
