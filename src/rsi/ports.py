"""Immutable, narrow protocols at trusted/untrusted boundaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rsi.artifacts import StoredArtifact
from rsi.budget import TokenUsage
from rsi.models import (
    MutationProposal,
    OrganismRecord,
    ReasoningEffort,
    ResourceLimits,
    ScoreVector,
    TaskSpec,
)


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ModelResponse:
    content: str
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str | None = None


@dataclass(frozen=True, slots=True)
class CommandResult:
    output: str
    returncode: int
    exception_info: str = ""


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class RunResult:
    exit_status: str
    submission: str
    messages: tuple[Message, ...]
    model_calls: int


@dataclass(frozen=True, slots=True)
class ImprovementOutcome:
    proposal: MutationProposal
    usage: TokenUsage


@dataclass(frozen=True, slots=True)
class ExecutionRequest:
    run_id: str
    organism_digest: str
    task: TaskSpec
    solve_image_digest: str
    gateway_image_digest: str
    limits: ResourceLimits


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    run_id: str
    status: str
    exported_patch: str
    trajectory_digest: str | None
    wall_seconds: float
    output_bytes: int


@dataclass(frozen=True, slots=True)
class ScoreRequest:
    run_id: str
    organism_id: int
    task: TaskSpec
    clean_checkout: Path
    exported_patch: str


class Improver(Protocol):
    def propose(
        self,
        *,
        parent_id: int,
        parent_export: Path,
        development_results: dict[str, object],
        lineage_summary: list[dict[str, object]],
        model: str,
        reasoning_effort: ReasoningEffort,
        api_key: str,
    ) -> ImprovementOutcome:
        """Propose one structured child mutation from development evidence only."""


class Executor(Protocol):
    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """Run one organism solve through a fixed containment boundary."""


class ModelPort(Protocol):
    def query(self, messages: Sequence[Message]) -> ModelResponse:
        """Return one normalized model response through the trusted gateway."""


class EnvironmentPort(Protocol):
    def execute(self, command: str) -> CommandResult:
        """Execute one command in a fresh isolated shell."""


class Scorer(Protocol):
    def score(self, request: ScoreRequest) -> ScoreVector:
        """Score an exported patch against trusted black-box cases."""


class ParentSelector(Protocol):
    def select(
        self,
        candidates: Sequence[OrganismRecord],
        *,
        seed: int,
        draw_index: int,
    ) -> OrganismRecord:
        """Choose one eligible archived parent reproducibly."""


class ArtifactStore(Protocol):
    def put_tree(self, source: Path) -> StoredArtifact:
        """Archive a deterministic content-addressed source tree."""

    def put_bytes(self, data: bytes, *, suffix: str) -> StoredArtifact:
        """Persist exact content-addressed evidence bytes."""

    def materialize_tree(self, digest: str, destination: Path) -> None:
        """Materialize an archive into a new or empty destination."""


class ReportRenderer(Protocol):
    def render(self, payload: Mapping[str, object], destination: Path) -> tuple[Path, ...]:
        """Render self-contained static report formats."""
