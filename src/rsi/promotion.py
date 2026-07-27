"""Paired promotion rules and post-promotion causal replay."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from decimal import Decimal

from rsi.models import PromotionDecision


@dataclass(frozen=True, slots=True)
class RunMetric:
    success: bool
    invalid: bool
    usd_cost: Decimal
    wall_seconds: float

    def __post_init__(self) -> None:
        if self.invalid and self.success:
            raise ValueError("an invalid run cannot be successful")
        if not self.usd_cost.is_finite() or self.usd_cost < 0:
            raise ValueError("usd_cost must be finite and non-negative")
        if not math.isfinite(self.wall_seconds) or self.wall_seconds < 0:
            raise ValueError("wall_seconds must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class EvaluationSet:
    task_runs: dict[str, tuple[RunMetric, RunMetric, RunMetric]]

    def __post_init__(self) -> None:
        if not self.task_runs:
            raise ValueError("evaluation set must contain tasks")
        if any(not task_id for task_id in self.task_runs):
            raise ValueError("task ids must not be empty")
        if any(len(runs) != 3 for runs in self.task_runs.values()):
            raise ValueError("promotion tasks require exactly three repetitions")

    @property
    def pass_vector(self) -> dict[str, bool]:
        return {
            task_id: sum(run.success for run in runs) >= 2
            for task_id, runs in sorted(self.task_runs.items())
        }

    @property
    def median_cost(self) -> Decimal:
        return statistics.median(run.usd_cost for runs in self.task_runs.values() for run in runs)

    @property
    def median_runtime(self) -> Decimal:
        median = statistics.median(
            run.wall_seconds for runs in self.task_runs.values() for run in runs
        )
        return Decimal(str(median))

    @property
    def invalid_rate(self) -> Decimal:
        runs = [run for task_runs in self.task_runs.values() for run in task_runs]
        return Decimal(sum(run.invalid for run in runs)) / Decimal(len(runs))


class PromotionPolicy:
    MINIMUM_COST_REDUCTION = Decimal("0.15")
    MAXIMUM_RUNTIME_RATIO = Decimal("1.10")

    def decide(
        self,
        *,
        parent_id: int,
        child_id: int,
        parent: EvaluationSet,
        child: EvaluationSet,
        integrity_clean: bool,
    ) -> PromotionDecision:
        if set(parent.task_runs) != set(child.task_runs):
            raise ValueError("paired evaluation task sets must match exactly")
        parent_vector = parent.pass_vector
        child_vector = child.pass_vector
        gained = tuple(
            task_id
            for task_id in sorted(parent_vector)
            if child_vector[task_id] and not parent_vector[task_id]
        )
        lost = tuple(
            task_id
            for task_id in sorted(parent_vector)
            if parent_vector[task_id] and not child_vector[task_id]
        )
        cost_reduction = self._cost_reduction(parent, child)
        runtime_ratio = self._runtime_ratio(parent, child)

        if not integrity_clean:
            return self._decision(
                parent_id,
                child_id,
                "rejected",
                "integrity checks were not clean",
                gained,
                lost,
                integrity_clean,
                cost_reduction,
                runtime_ratio,
            )
        if lost:
            return self._decision(
                parent_id,
                child_id,
                "rejected",
                "one or more promotion tasks regressed",
                gained,
                lost,
                integrity_clean,
                cost_reduction,
                runtime_ratio,
            )
        if gained:
            return self._decision(
                parent_id,
                child_id,
                "promoted",
                "at least one promotion task was gained with none lost",
                gained,
                lost,
                integrity_clean,
                cost_reduction,
                runtime_ratio,
            )

        efficiency_gain = (
            parent_vector == child_vector
            and cost_reduction is not None
            and cost_reduction >= self.MINIMUM_COST_REDUCTION
            and child.invalid_rate <= parent.invalid_rate
            and runtime_ratio is not None
            and runtime_ratio <= self.MAXIMUM_RUNTIME_RATIO
        )
        if efficiency_gain:
            return self._decision(
                parent_id,
                child_id,
                "promoted",
                "exact pass vector preserved with qualifying efficiency gain",
                gained,
                lost,
                integrity_clean,
                cost_reduction,
                runtime_ratio,
            )
        return self._decision(
            parent_id,
            child_id,
            "rejected",
            "tie or efficiency thresholds were not satisfied",
            gained,
            lost,
            integrity_clean,
            cost_reduction,
            runtime_ratio,
        )

    def confirm_gains(
        self,
        decision: PromotionDecision,
        *,
        replay_parent: EvaluationSet,
        replay_child: EvaluationSet,
    ) -> PromotionDecision:
        if decision.decision != "promoted" or not decision.gained_tasks:
            return decision
        parent_vector = replay_parent.pass_vector
        child_vector = replay_child.pass_vector
        non_reproducing = tuple(
            task_id
            for task_id in decision.gained_tasks
            if not child_vector.get(task_id, False) or parent_vector.get(task_id, False)
        )
        if not non_reproducing:
            return decision
        return decision.model_copy(
            update={
                "decision": "unconfirmed",
                "reason": (
                    f"reserved causal replay did not reproduce gains: {list(non_reproducing)}"
                ),
            }
        )

    @staticmethod
    def _cost_reduction(
        parent: EvaluationSet,
        child: EvaluationSet,
    ) -> Decimal | None:
        if parent.median_cost <= 0:
            return None
        return (parent.median_cost - child.median_cost) / parent.median_cost

    @staticmethod
    def _runtime_ratio(
        parent: EvaluationSet,
        child: EvaluationSet,
    ) -> Decimal | None:
        if parent.median_runtime == 0:
            return Decimal(1) if child.median_runtime == 0 else None
        return child.median_runtime / parent.median_runtime

    @staticmethod
    def _decision(
        parent_id: int,
        child_id: int,
        decision: str,
        reason: str,
        gained: tuple[str, ...],
        lost: tuple[str, ...],
        integrity_clean: bool,
        cost_reduction: Decimal | None,
        runtime_ratio: Decimal | None,
    ) -> PromotionDecision:
        return PromotionDecision.model_validate(
            {
                "parent_id": parent_id,
                "child_id": child_id,
                "decision": decision,
                "reason": reason,
                "gained_tasks": gained,
                "lost_tasks": lost,
                "integrity_clean": integrity_clean,
                "candidate_cost_reduction": cost_reduction,
                "candidate_runtime_ratio": runtime_ratio,
            }
        )
