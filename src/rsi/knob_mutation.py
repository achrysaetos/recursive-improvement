"""Trusted classification for the sole executable organism mutation."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

ALLOWED_MAX_OUTPUT_CHARS = frozenset({2_000, 5_000, 10_000, 20_000})


class KnobMutationError(ValueError):
    """The trusted host could not safely inspect the proposed source trees."""


@dataclass(frozen=True, slots=True)
class RuntimeKnobMutation:
    old_value: int
    new_value: int
    covered_lines: frozenset[int]


def inspect_runtime_knob_mutation(
    parent_root: Path,
    candidate_root: Path,
    *,
    changed_paths: tuple[str, ...],
) -> RuntimeKnobMutation | None:
    if changed_paths != ("runtime.py",):
        return None
    parent_tree = _parse_runtime(parent_root, "parent")
    candidate_tree = _parse_runtime(candidate_root, "candidate")
    parent_default = _find_default(parent_tree)
    candidate_default = _find_default(candidate_tree)
    if parent_default is None or candidate_default is None:
        return None
    old_value = _strict_integer(parent_default.value)
    new_value = _strict_integer(candidate_default.value)
    if (
        old_value not in ALLOWED_MAX_OUTPUT_CHARS
        or new_value not in ALLOWED_MAX_OUTPUT_CHARS
        or old_value == new_value
    ):
        return None
    parent_line = parent_default.lineno
    candidate_line = candidate_default.lineno
    parent_default.value = ast.Constant(value=0)
    candidate_default.value = ast.Constant(value=0)
    if ast.dump(parent_tree, include_attributes=False) != ast.dump(
        candidate_tree,
        include_attributes=False,
    ):
        return None
    return RuntimeKnobMutation(
        old_value=old_value,
        new_value=new_value,
        covered_lines=frozenset({parent_line, candidate_line}),
    )


def _parse_runtime(root: Path, label: str) -> ast.Module:
    path = root / "runtime.py"
    try:
        if path.is_symlink() or not path.is_file():
            raise KnobMutationError(f"{label} runtime.py is not a regular file")
        return ast.parse(
            path.read_text(encoding="utf-8"),
            filename=str(path),
            type_comments=True,
        )
    except (OSError, SyntaxError, UnicodeError) as error:
        raise KnobMutationError(f"could not parse {label} runtime.py") from error


def _find_default(tree: ast.Module) -> ast.AnnAssign | None:
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "OrganismConfig"
    ]
    if len(classes) != 1:
        return None
    matches = [
        node
        for node in classes[0].body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "max_output_chars"
        and node.value is not None
    ]
    return matches[0] if len(matches) == 1 else None


def _strict_integer(node: ast.expr | None) -> int | None:
    if not isinstance(node, ast.Constant) or type(node.value) is not int:
        return None
    return node.value
