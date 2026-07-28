"""Trusted classification for the sole executable organism mutation."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

POLICY_VERSION: Literal["dgm-v1-constrained-knob-v1"] = "dgm-v1-constrained-knob-v1"
ALLOWED_MAX_OUTPUT_CHARS = frozenset({2_000, 5_000, 10_000, 20_000})


class KnobMutationError(ValueError):
    """The trusted host could not safely inspect the proposed source trees."""


@dataclass(frozen=True, slots=True)
class RuntimeKnobMutation:
    old_value: int
    new_value: int
    covered_lines: frozenset[int]


class KnobValidationEvidence(BaseModel):
    """Exact durable evidence for an approved runtime knob transition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal["OrganismConfig.max_output_chars"]
    new_value: StrictInt
    old_value: StrictInt

    @model_validator(mode="after")
    def require_approved_transition(self) -> Self:
        if (
            self.old_value not in ALLOWED_MAX_OUTPUT_CHARS
            or self.new_value not in ALLOWED_MAX_OUTPUT_CHARS
            or self.old_value == self.new_value
        ):
            raise ValueError("knob evidence does not name an approved transition")
        return self


class ValidationEvidence(BaseModel):
    """Exact proposal-bound evidence required before child evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    changed_paths: tuple[str, ...]
    diff_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    knob: KnobValidationEvidence | None
    policy_version: Literal["dgm-v1-constrained-knob-v1"]
    semantic_probe_ok: StrictBool
    solve_image_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @field_validator("changed_paths")
    @classmethod
    def require_canonical_changed_paths(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or value != tuple(sorted(set(value))):
            raise ValueError("changed_paths must be sorted, unique, and non-empty")
        for raw in value:
            path = PurePosixPath(raw)
            if (
                not raw
                or "\\" in raw
                or path.is_absolute()
                or ".." in path.parts
                or path.as_posix() != raw
                or raw in {".", ""}
            ):
                raise ValueError("changed_paths contains an unsafe path")
        return value

    @model_validator(mode="after")
    def require_successful_semantic_probe(self) -> Self:
        if self.semantic_probe_ok is not True:
            raise ValueError("semantic_probe_ok must be true")
        return self

    def canonical_json(self) -> str:
        return self.model_dump_json()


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
