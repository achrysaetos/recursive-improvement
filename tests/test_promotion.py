from decimal import Decimal

import pytest

from rsi.promotion import EvaluationSet, PromotionPolicy, RunMetric


def run(
    *,
    success: bool,
    cost: str = "1.00",
    runtime: float = 10,
    invalid: bool = False,
) -> RunMetric:
    return RunMetric(
        success=success,
        invalid=invalid,
        usd_cost=Decimal(cost),
        wall_seconds=runtime,
    )


def evaluations(
    task_runs: dict[str, tuple[RunMetric, RunMetric, RunMetric]],
) -> EvaluationSet:
    return EvaluationSet(task_runs=task_runs)


def test_task_pass_requires_two_of_three_valid_successes() -> None:
    metrics = evaluations(
        {
            "task-a": (
                run(success=True),
                run(success=False),
                run(success=True),
            )
        }
    )

    assert metrics.pass_vector == {"task-a": True}


def test_promotes_a_gained_task_with_none_lost() -> None:
    parent = evaluations({"task-a": (run(success=False), run(success=False), run(success=True))})
    child = evaluations({"task-a": (run(success=True), run(success=False), run(success=True))})

    decision = PromotionPolicy().decide(
        parent_id=1,
        child_id=2,
        parent=parent,
        child=child,
        integrity_clean=True,
    )

    assert decision.decision == "promoted"
    assert decision.gained_tasks == ("task-a",)
    assert decision.lost_tasks == ()


def test_rejects_when_any_promotion_task_is_lost() -> None:
    parent = evaluations(
        {
            "gained": (run(success=False), run(success=False), run(success=True)),
            "lost": (run(success=True), run(success=True), run(success=True)),
        }
    )
    child = evaluations(
        {
            "gained": (run(success=True), run(success=True), run(success=False)),
            "lost": (run(success=True), run(success=False), run(success=False)),
        }
    )

    decision = PromotionPolicy().decide(
        parent_id=1,
        child_id=2,
        parent=parent,
        child=child,
        integrity_clean=True,
    )

    assert decision.decision == "rejected"
    assert decision.gained_tasks == ("gained",)
    assert decision.lost_tasks == ("lost",)


def test_promotes_exact_pass_vector_only_for_full_efficiency_rule() -> None:
    parent = evaluations(
        {
            "task-a": (
                run(success=True, cost="1.00", runtime=10),
                run(success=True, cost="1.00", runtime=10),
                run(success=False, cost="1.00", runtime=10),
            )
        }
    )
    child = evaluations(
        {
            "task-a": (
                run(success=True, cost="0.80", runtime=11),
                run(success=True, cost="0.85", runtime=11),
                run(success=False, cost="0.85", runtime=11),
            )
        }
    )

    decision = PromotionPolicy().decide(
        parent_id=1,
        child_id=2,
        parent=parent,
        child=child,
        integrity_clean=True,
    )

    assert decision.decision == "promoted"
    assert decision.candidate_cost_reduction == Decimal("0.15")
    assert decision.candidate_runtime_ratio == Decimal("1.1")


@pytest.mark.parametrize(
    "child",
    [
        evaluations(
            {
                "task-a": (
                    run(success=True, cost="0.86", runtime=10),
                    run(success=True, cost="0.86", runtime=10),
                    run(success=False, cost="0.86", runtime=10),
                )
            }
        ),
        evaluations(
            {
                "task-a": (
                    run(success=True, cost="0.80", runtime=11.1),
                    run(success=True, cost="0.80", runtime=11.1),
                    run(success=False, cost="0.80", runtime=11.1),
                )
            }
        ),
        evaluations(
            {
                "task-a": (
                    run(success=True, cost="0.80", runtime=10),
                    run(success=True, cost="0.80", runtime=10),
                    run(success=False, cost="0.80", runtime=10, invalid=True),
                )
            }
        ),
    ],
)
def test_efficiency_promotion_rejects_if_any_threshold_fails(
    child: EvaluationSet,
) -> None:
    parent = evaluations(
        {
            "task-a": (
                run(success=True),
                run(success=True),
                run(success=False),
            )
        }
    )

    decision = PromotionPolicy().decide(
        parent_id=1,
        child_id=2,
        parent=parent,
        child=child,
        integrity_clean=True,
    )

    assert decision.decision == "rejected"


def test_tie_and_dirty_integrity_never_promote() -> None:
    tied = evaluations({"task-a": (run(success=True), run(success=True), run(success=False))})

    tie = PromotionPolicy().decide(
        parent_id=1,
        child_id=2,
        parent=tied,
        child=tied,
        integrity_clean=True,
    )
    dirty = PromotionPolicy().decide(
        parent_id=1,
        child_id=2,
        parent=tied,
        child=tied,
        integrity_clean=False,
    )

    assert tie.decision == "rejected"
    assert dirty.decision == "rejected"


def test_causal_replay_marks_non_reproducing_gain_unconfirmed() -> None:
    policy = PromotionPolicy()
    parent = evaluations({"task-a": (run(success=False), run(success=False), run(success=True))})
    child = evaluations({"task-a": (run(success=True), run(success=True), run(success=False))})
    promoted = policy.decide(
        parent_id=1,
        child_id=2,
        parent=parent,
        child=child,
        integrity_clean=True,
    )
    replay_child = evaluations(
        {"task-a": (run(success=False), run(success=True), run(success=False))}
    )

    confirmed = policy.confirm_gains(
        promoted,
        replay_parent=parent,
        replay_child=replay_child,
    )

    assert confirmed.decision == "unconfirmed"
