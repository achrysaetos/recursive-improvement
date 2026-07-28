from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from pydantic import AnyHttpUrl, ValidationError

from rsi.models import (
    EvaluationRecord,
    ExperimentSpec,
    MutationProposal,
    PricingSnapshot,
    ResourceLimits,
    ScoreVector,
    TaskSpec,
)

TASK_IDS = {
    "development": tuple(f"development-{index}" for index in range(8)),
    "promotion": tuple(f"promotion-{index}" for index in range(4)),
    "audit": tuple(f"audit-{index}" for index in range(4)),
}


def pricing() -> PricingSnapshot:
    return PricingSnapshot(
        model="candidate-model",
        effective_date=date(2026, 7, 26),
        source_url=AnyHttpUrl("https://example.invalid/pricing"),
        input_usd_per_million=Decimal("1.25"),
        cached_input_usd_per_million=Decimal("0.25"),
        output_usd_per_million=Decimal("5.00"),
    )


def test_pricing_computes_cost_from_literal_rates() -> None:
    # Cached tokens are a subset of API input usage, not an additional count.
    actual = pricing().cost(
        input_tokens=2_000_000,
        cached_input_tokens=1_000_000,
        output_tokens=500_000,
    )
    assert actual == Decimal("4.00")


def test_pricing_rejects_cached_tokens_above_total_input() -> None:
    with pytest.raises(ValueError, match="cached"):
        pricing().cost(
            input_tokens=1,
            cached_input_tokens=2,
            output_tokens=0,
        )


def test_resource_limits_reject_non_positive_caps() -> None:
    # Catches a missing lower bound that would disable containment accidentally.
    with pytest.raises(ValidationError):
        ResourceLimits(cpus=0)

    with pytest.raises(ValidationError):
        ResourceLimits(cpus=float("inf"))


def test_experiment_requires_positive_frozen_meta_rollout_limit() -> None:
    base = dict(
        name="pilot",
        seed=7,
        meta_model="candidate-model",
        candidate_model="candidate-model",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        iterations=2,
        resource_limits=ResourceLimits(),
        pricing=(pricing(),),
        task_bundle_digests={
            "development": "a" * 64,
            "promotion": "c" * 64,
            "audit": "e" * 64,
        },
        task_ids=TASK_IDS,
        image_digests={
            "solve": "sha256:" + "b" * 64,
            "gateway": "sha256:" + "d" * 64,
            "score": "sha256:" + "f" * 64,
        },
    )

    with pytest.raises(ValidationError):
        ExperimentSpec(**base)
    with pytest.raises(ValidationError):
        ExperimentSpec(**base, meta_rollout_tokens=0)

    spec = ExperimentSpec(**base, meta_rollout_tokens=4_096)
    with pytest.raises(ValidationError):
        spec.meta_rollout_tokens = 8_192  # type: ignore[misc]


def test_experiment_requires_distinct_explicit_model_pricing() -> None:
    # Catches accepting a model without a matching, frozen price snapshot.
    with pytest.raises(ValidationError, match="pricing"):
        ExperimentSpec(
            name="pilot",
            seed=7,
            meta_model="meta-model",
            candidate_model="candidate-model",
            meta_reasoning_effort="high",
            candidate_reasoning_effort="medium",
            meta_rollout_tokens=4_096,
            pricing=(pricing(),),
            iterations=2,
            resource_limits=ResourceLimits(),
            task_bundle_digests={
                "development": "a" * 64,
                "promotion": "c" * 64,
                "audit": "e" * 64,
            },
            task_ids=TASK_IDS,
            image_digests={
                "solve": "sha256:" + "b" * 64,
                "gateway": "sha256:" + "d" * 64,
                "score": "sha256:" + "f" * 64,
            },
        )


def test_experiment_manifest_hash_is_order_independent_and_budget_sensitive() -> None:
    # Catches unstable JSON ordering and accidentally omitting the explicit budget.
    base = dict(
        name="pilot",
        seed=7,
        meta_model="meta-model",
        candidate_model="candidate-model",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        meta_rollout_tokens=4_096,
        iterations=2,
        resource_limits=ResourceLimits(),
        pricing=(
            pricing(),
            pricing().model_copy(
                update={
                    "model": "meta-model",
                    "input_usd_per_million": Decimal("2.00"),
                }
            ),
        ),
        task_bundle_digests={
            "audit": "e" * 64,
            "promotion": "c" * 64,
            "development": "a" * 64,
        },
        task_ids=TASK_IDS,
        image_digests={
            "gateway": "sha256:" + "a" * 64,
            "score": "sha256:" + "d" * 64,
            "solve": "sha256:" + "b" * 64,
        },
    )
    first = ExperimentSpec.model_validate(base)
    reordered = ExperimentSpec.model_validate(
        {
            **base,
            "task_bundle_digests": {
                "development": "a" * 64,
                "promotion": "c" * 64,
                "audit": "e" * 64,
            },
            "image_digests": {
                "solve": "sha256:" + "b" * 64,
                "score": "sha256:" + "d" * 64,
                "gateway": "sha256:" + "a" * 64,
            },
        },
    )

    assert first.manifest_hash(max_usd=Decimal("25")) == reordered.manifest_hash(
        max_usd=Decimal("25")
    )
    reversed_pricing = first.model_copy(update={"pricing": tuple(reversed(first.pricing))})
    assert first.manifest_hash(max_usd=Decimal("25")) == reversed_pricing.manifest_hash(
        max_usd=Decimal("25.0")
    )
    assert first.manifest_hash(max_usd=Decimal("25")) != first.manifest_hash(max_usd=Decimal("26"))
    with pytest.raises(ValueError, match="finite"):
        first.manifest_hash(max_usd=Decimal("Infinity"))


def test_task_spec_rejects_unknown_split_and_non_sha_digest() -> None:
    # Catches unsealed or ambiguously classified task bundles.
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(
            {
                "id": "task-1",
                "category": "parsing",
                "split": "secret",
                "repository_digest": "not-a-digest",
                "statement": "Fix it",
                "public_test_command": ["pytest", "-q"],
                "driver_command": ["python", "/opt/rsi/run_jsonl.py"],
            }
        )


def test_score_vector_rejects_inconsistent_success_counts() -> None:
    # Catches impossible score records entering selection or promotion.
    with pytest.raises(ValidationError, match="successful_runs"):
        ScoreVector(
            successful_runs=4,
            total_runs=3,
            invalid_runs=0,
            task_passes={"task-1": True},
            usd_cost=Decimal("1.00"),
            wall_seconds=10,
        )


def test_mutation_diff_limit_is_measured_in_utf8_bytes() -> None:
    with pytest.raises(ValidationError, match="32 KiB"):
        MutationProposal(
            parent_id=1,
            hypothesis="Try a Unicode-heavy prompt.",
            expected_behavior="No behavior because it is rejected.",
            risks=("Oversized patch",),
            unified_diff="é" * 20_000,
        )


def test_frozen_models_reject_scalar_type_coercion() -> None:
    with pytest.raises(ValidationError):
        ResourceLimits(memory_mib="1024")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ScoreVector(
            successful_runs="1",  # type: ignore[arg-type]
            total_runs=1,
            invalid_runs=0,
            task_passes={"task-1": True},
            usd_cost=Decimal("0"),
            wall_seconds=1,
        )
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(
            {
                "id": "task-1",
                "category": "parsing",
                "split": "development",
                "repository_digest": "a" * 64,
                "statement": "Fix it",
                "public_test_command": ["pytest", 7],
                "driver_command": ["python", "/opt/rsi/run_jsonl.py"],
            }
        )


def test_valid_evaluation_record_requires_score_and_artifact_provenance() -> None:
    base = {
        "id": 1,
        "experiment_id": 1,
        "organism_id": 1,
        "task_id": "development-0",
        "split": "development",
        "repetition": 0,
        "purpose": "development",
        "case_set": "hidden",
        "status": "valid",
        "created_at": datetime.now(UTC),
    }

    with pytest.raises(ValidationError, match="score and artifact"):
        EvaluationRecord.model_validate(base)


def test_experiment_rejects_changed_selection_or_promotion_policy() -> None:
    base = dict(
        name="pilot",
        seed=7,
        meta_model="meta-model",
        candidate_model="candidate-model",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        meta_rollout_tokens=4_096,
        iterations=2,
        resource_limits=ResourceLimits(),
        pricing=(
            pricing(),
            pricing().model_copy(update={"model": "meta-model"}),
        ),
        task_bundle_digests={
            "development": "a" * 64,
            "promotion": "b" * 64,
            "audit": "c" * 64,
        },
        task_ids=TASK_IDS,
        image_digests={
            "solve": "sha256:" + "d" * 64,
            "gateway": "sha256:" + "e" * 64,
            "score": "sha256:" + "f" * 64,
        },
    )

    for override in (
        {"pareto_parent_probability": Decimal("0.74")},
        {"minimum_cost_reduction": Decimal("0.14")},
        {"maximum_runtime_ratio": Decimal("1.11")},
    ):
        with pytest.raises(ValidationError, match="policy"):
            ExperimentSpec.model_validate({**base, **override})


def test_experiment_requires_the_exact_frozen_8_4_4_task_plan() -> None:
    base = dict(
        name="pilot",
        seed=7,
        meta_model="meta-model",
        candidate_model="candidate-model",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        meta_rollout_tokens=4_096,
        iterations=2,
        resource_limits=ResourceLimits(),
        pricing=(
            pricing(),
            pricing().model_copy(update={"model": "meta-model"}),
        ),
        task_bundle_digests={
            "development": "a" * 64,
            "promotion": "b" * 64,
            "audit": "c" * 64,
        },
        task_ids=TASK_IDS,
        image_digests={
            "solve": "sha256:" + "d" * 64,
            "gateway": "sha256:" + "e" * 64,
            "score": "sha256:" + "f" * 64,
        },
    )

    ExperimentSpec.model_validate(base)
    with pytest.raises(ValidationError, match="8 development"):
        ExperimentSpec.model_validate(
            {
                **base,
                "task_ids": {
                    **TASK_IDS,
                    "development": TASK_IDS["development"][:-1],
                },
            }
        )
    with pytest.raises(ValidationError, match="unique"):
        ExperimentSpec.model_validate(
            {
                **base,
                "task_ids": {
                    **TASK_IDS,
                    "audit": (
                        TASK_IDS["promotion"][0],
                        *TASK_IDS["audit"][1:],
                    ),
                },
            }
        )
