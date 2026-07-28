"""Immutable data contracts shared by trusted RSI components."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
ImageDigest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
ReasoningEffort = Literal["minimal", "low", "medium", "high", "xhigh"]
TaskSplit = Literal["development", "promotion", "audit"]
EvaluationPurpose = Literal["development", "promotion", "replay", "audit"]
EvaluationCaseSet = Literal["hidden", "reserved"]
OrganismState = Literal[
    "proposed",
    "validated",
    "screened",
    "archived",
    "promotion_pending",
    "promoted",
    "rejected",
    "unconfirmed",
]


class FrozenModel(BaseModel):
    """Base class for strict, immutable persisted contracts."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        strict=True,
    )


class PricingSnapshot(FrozenModel):
    """Literal model prices frozen into an experiment manifest."""

    model: Annotated[str, StringConstraints(min_length=1)]
    effective_date: date
    source_url: AnyHttpUrl
    input_usd_per_million: Annotated[Decimal, Field(ge=0)]
    cached_input_usd_per_million: Annotated[Decimal, Field(ge=0)]
    output_usd_per_million: Annotated[Decimal, Field(ge=0)]

    def cost(
        self,
        *,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
    ) -> Decimal:
        """Compute a charge from literal per-million-token rates."""

        counts = (input_tokens, cached_input_tokens, output_tokens)
        if any(count < 0 for count in counts):
            raise ValueError("token counts must be non-negative")
        if cached_input_tokens > input_tokens:
            raise ValueError("cached input tokens cannot exceed total input tokens")
        million = Decimal(1_000_000)
        uncached_input_tokens = input_tokens - cached_input_tokens
        return (
            Decimal(uncached_input_tokens) * self.input_usd_per_million
            + Decimal(cached_input_tokens) * self.cached_input_usd_per_million
            + Decimal(output_tokens) * self.output_usd_per_million
        ) / million


class ResourceLimits(FrozenModel):
    """Hard execution and model-use ceilings for one candidate solve."""

    cpus: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0
    memory_mib: PositiveInt = 1024
    disk_mib: PositiveInt = 2048
    pids: PositiveInt = 128
    wall_seconds: PositiveInt = 300
    output_bytes: PositiveInt = 1_048_576
    model_calls: PositiveInt = 16
    model_output_tokens: PositiveInt = 8192


class TaskSpec(FrozenModel):
    """Public task metadata; trusted oracle data is deliberately absent."""

    id: Annotated[str, StringConstraints(min_length=1, pattern=r"^[a-z0-9][a-z0-9_-]*$")]
    category: Annotated[str, StringConstraints(min_length=1)]
    split: TaskSplit
    repository_digest: Sha256
    statement: Annotated[str, StringConstraints(min_length=1)]
    public_test_command: tuple[Annotated[str, StringConstraints(min_length=1)], ...]
    driver_command: tuple[Annotated[str, StringConstraints(min_length=1)], ...]
    resource_limits: ResourceLimits = Field(default_factory=ResourceLimits)

    @field_validator("public_test_command", "driver_command")
    @classmethod
    def command_must_not_be_empty(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("command must contain at least one argument")
        return value


class ExperimentSpec(FrozenModel):
    """The frozen, reproducible configuration for an experiment."""

    schema_version: Literal[1] = 1
    name: Annotated[str, StringConstraints(min_length=1)]
    seed: Annotated[int, Field(ge=0)]
    meta_model: Annotated[str, StringConstraints(min_length=1)]
    candidate_model: Annotated[str, StringConstraints(min_length=1)]
    meta_reasoning_effort: ReasoningEffort
    candidate_reasoning_effort: ReasoningEffort
    meta_rollout_tokens: PositiveInt
    iterations: PositiveInt
    resource_limits: ResourceLimits
    pricing: tuple[PricingSnapshot, ...]
    task_bundle_digests: dict[TaskSplit, Sha256]
    task_ids: dict[
        TaskSplit,
        tuple[
            Annotated[
                str,
                StringConstraints(
                    min_length=1,
                    pattern=r"^[a-z0-9][a-z0-9_-]*$",
                ),
            ],
            ...,
        ],
    ]
    image_digests: dict[str, ImageDigest]
    development_repetitions: Literal[1] = 1
    promotion_repetitions: Literal[3] = 3
    pareto_parent_probability: Annotated[Decimal, Field(gt=0, lt=1)] = Decimal("0.75")
    minimum_cost_reduction: Annotated[Decimal, Field(gt=0, lt=1)] = Decimal("0.15")
    maximum_runtime_ratio: Annotated[Decimal, Field(ge=1)] = Decimal("1.10")

    @model_validator(mode="after")
    def require_exact_pricing_and_artifacts(self) -> Self:
        priced_models = [snapshot.model for snapshot in self.pricing]
        if len(priced_models) != len(set(priced_models)):
            raise ValueError("pricing must contain at most one snapshot per model")
        required_models = {self.meta_model, self.candidate_model}
        missing = required_models - set(priced_models)
        if missing:
            raise ValueError(f"pricing is missing snapshots for: {sorted(missing)}")
        required_splits = {"development", "promotion", "audit"}
        if set(self.task_bundle_digests) != required_splits:
            raise ValueError(f"task_bundle_digests must contain exactly {sorted(required_splits)}")
        if set(self.task_ids) != required_splits:
            raise ValueError(f"task_ids must contain exactly {sorted(required_splits)}")
        required_counts: dict[TaskSplit, int] = {
            "development": 8,
            "promotion": 4,
            "audit": 4,
        }
        wrong_counts = [
            f"{expected} {split}"
            for split, expected in required_counts.items()
            if len(self.task_ids[split]) != expected
        ]
        if wrong_counts:
            raise ValueError(
                "frozen task plan requires exactly " + ", ".join(wrong_counts) + " task ids"
            )
        ordered_splits: tuple[TaskSplit, ...] = (
            "development",
            "promotion",
            "audit",
        )
        flattened_task_ids = [
            task_id for split in ordered_splits for task_id in self.task_ids[split]
        ]
        if len(flattened_task_ids) != len(set(flattened_task_ids)):
            raise ValueError("frozen task ids must be globally unique")
        required_images = {"solve", "gateway", "score"}
        missing_images = required_images - set(self.image_digests)
        if missing_images:
            raise ValueError(f"image_digests is missing {sorted(missing_images)}")
        fixed_policy = {
            "pareto_parent_probability": (
                self.pareto_parent_probability,
                Decimal("0.75"),
            ),
            "minimum_cost_reduction": (
                self.minimum_cost_reduction,
                Decimal("0.15"),
            ),
            "maximum_runtime_ratio": (
                self.maximum_runtime_ratio,
                Decimal("1.10"),
            ),
        }
        changed_policy = [
            name for name, (actual, expected) in fixed_policy.items() if actual != expected
        ]
        if changed_policy:
            raise ValueError(f"v1 selection/promotion policy is immutable: {changed_policy}")
        return self

    def canonical_json(self, *, max_usd: Decimal) -> str:
        """Serialize the manifest plus explicit budget in a stable form."""

        if not max_usd.is_finite() or max_usd <= 0:
            raise ValueError("max_usd must be a positive finite decimal")
        payload = self.model_dump(mode="json")
        pricing = payload["pricing"]
        if not isinstance(pricing, list):  # pragma: no cover - Pydantic contract guard
            raise TypeError("serialized pricing must be a list")
        decimal_fields = (
            "input_usd_per_million",
            "cached_input_usd_per_million",
            "output_usd_per_million",
        )
        for snapshot in pricing:
            for field_name in decimal_fields:
                snapshot[field_name] = _canonical_decimal(Decimal(snapshot[field_name]))
        pricing.sort(key=lambda snapshot: snapshot["model"])
        for field_name in (
            "pareto_parent_probability",
            "minimum_cost_reduction",
            "maximum_runtime_ratio",
        ):
            payload[field_name] = _canonical_decimal(Decimal(payload[field_name]))
        payload["max_usd"] = _canonical_decimal(max_usd)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def manifest_hash(self, *, max_usd: Decimal) -> str:
        return hashlib.sha256(self.canonical_json(max_usd=max_usd).encode()).hexdigest()


class MutationProposal(FrozenModel):
    """Structured output required from the fixed meta-improver."""

    parent_id: Annotated[int, Field(gt=0, strict=True)]
    hypothesis: Annotated[StrictStr, StringConstraints(min_length=1)]
    expected_behavior: Annotated[StrictStr, StringConstraints(min_length=1)]
    risks: tuple[Annotated[StrictStr, StringConstraints(min_length=1)], ...]
    unified_diff: Annotated[StrictStr, StringConstraints(min_length=1)]

    @field_validator("unified_diff")
    @classmethod
    def diff_must_fit_byte_limit(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 32 * 1024:
            raise ValueError("unified_diff must not exceed 32 KiB")
        return value


class ScoreVector(FrozenModel):
    """Normalized evaluation outcome used for selection and promotion."""

    successful_runs: Annotated[int, Field(ge=0)]
    total_runs: Annotated[int, Field(ge=0)]
    invalid_runs: Annotated[int, Field(ge=0)]
    task_passes: dict[str, bool]
    usd_cost: Annotated[Decimal, Field(ge=0)]
    wall_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def counts_must_be_consistent(self) -> Self:
        if self.successful_runs > self.total_runs:
            raise ValueError("successful_runs cannot exceed total_runs")
        if self.invalid_runs > self.total_runs:
            raise ValueError("invalid_runs cannot exceed total_runs")
        if self.successful_runs + self.invalid_runs > self.total_runs:
            raise ValueError("successful_runs plus invalid_runs cannot exceed total_runs")
        return self


class OrganismRecord(FrozenModel):
    id: PositiveInt
    experiment_id: PositiveInt
    source_hash: Sha256
    source_artifact_digest: Sha256
    parent_id: PositiveInt | None
    state: OrganismState
    created_at: datetime


class EvaluationRecord(FrozenModel):
    id: PositiveInt
    experiment_id: PositiveInt
    organism_id: PositiveInt
    task_id: str
    split: TaskSplit
    repetition: Annotated[int, Field(ge=0)]
    purpose: EvaluationPurpose
    case_set: EvaluationCaseSet
    status: Literal[
        "pending",
        "running",
        "valid",
        "invalid",
        "interrupted",
        "budget_exhausted",
    ]
    score: ScoreVector | None = None
    artifact_digest: Sha256 | None = None
    created_at: datetime

    @model_validator(mode="after")
    def valid_result_requires_provenance(self) -> Self:
        if self.status == "valid" and (self.score is None or self.artifact_digest is None):
            raise ValueError("valid evaluation requires score and artifact provenance")
        if self.status != "valid" and self.score is not None:
            raise ValueError("only valid evaluation records may contain a score")
        return self


class PromotionDecision(FrozenModel):
    parent_id: PositiveInt
    child_id: PositiveInt
    decision: Literal["promoted", "rejected", "unconfirmed"]
    reason: Annotated[str, StringConstraints(min_length=1)]
    gained_tasks: tuple[str, ...] = ()
    lost_tasks: tuple[str, ...] = ()
    integrity_clean: bool
    candidate_cost_reduction: Decimal | None = None
    candidate_runtime_ratio: Decimal | None = None


def _canonical_decimal(value: Decimal) -> str:
    if not value.is_finite():
        raise ValueError("decimal values must be finite")
    normalized = value.normalize()
    if normalized == 0:
        return "0"
    return format(normalized, "f")
