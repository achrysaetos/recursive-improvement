"""Reproducible archive parent selection."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Self


@dataclass(frozen=True, slots=True)
class ParentCandidate:
    organism_id: int
    development_passes: int
    usd_cost: Decimal
    wall_seconds: float
    invalid_runs: int
    total_runs: int
    archive_member: bool
    parent_eligible: bool

    def __post_init__(self) -> None:
        if self.organism_id <= 0:
            raise ValueError("organism_id must be positive")
        if self.development_passes < 0 or self.invalid_runs < 0:
            raise ValueError("score counts must be non-negative")
        if self.total_runs <= 0 or self.invalid_runs > self.total_runs:
            raise ValueError("total_runs must contain invalid_runs")
        if not self.usd_cost.is_finite() or self.usd_cost < 0:
            raise ValueError("usd_cost must be finite and non-negative")
        if not math.isfinite(self.wall_seconds) or self.wall_seconds < 0:
            raise ValueError("wall_seconds must be finite and non-negative")

    def dominates(self, other: Self) -> bool:
        no_worse = (
            self.development_passes >= other.development_passes
            and self.usd_cost <= other.usd_cost
            and self.wall_seconds <= other.wall_seconds
            and self.invalid_runs * other.total_runs <= other.invalid_runs * self.total_runs
        )
        strictly_better = (
            self.development_passes > other.development_passes
            or self.usd_cost < other.usd_cost
            or self.wall_seconds < other.wall_seconds
            or self.invalid_runs * other.total_runs < other.invalid_runs * self.total_runs
        )
        return no_worse and strictly_better


@dataclass(frozen=True, slots=True)
class SelectionRecord:
    organism_id: int
    pool: str
    seed: int
    draw_index: int
    mixture_draw: float


class ArchiveSelector:
    PARETO_PROBABILITY = 0.75

    def pareto_frontier(
        self,
        candidates: Sequence[ParentCandidate],
    ) -> tuple[ParentCandidate, ...]:
        eligible = self._eligible(candidates)
        return tuple(
            candidate
            for candidate in eligible
            if not any(other.dominates(candidate) for other in eligible if other != candidate)
        )

    def select(
        self,
        candidates: Sequence[ParentCandidate],
        *,
        seed: int,
        draw_index: int,
    ) -> SelectionRecord:
        if seed < 0 or draw_index < 0:
            raise ValueError("seed and draw_index must be non-negative")
        eligible = self._eligible(candidates)
        if not eligible:
            raise ValueError("archive contains no eligible parent")
        frontier = self.pareto_frontier(eligible)
        random_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{draw_index}".encode()).digest()[:16],
            byteorder="big",
        )
        generator = random.Random(random_seed)
        mixture_draw = generator.random()
        if mixture_draw < self.PARETO_PROBABILITY:
            pool_name = "pareto"
            pool = frontier
        else:
            pool_name = "archive"
            pool = eligible
        chosen = pool[generator.randrange(len(pool))]
        return SelectionRecord(
            organism_id=chosen.organism_id,
            pool=pool_name,
            seed=seed,
            draw_index=draw_index,
            mixture_draw=mixture_draw,
        )

    @staticmethod
    def _eligible(
        candidates: Sequence[ParentCandidate],
    ) -> tuple[ParentCandidate, ...]:
        return tuple(
            sorted(
                (
                    candidate
                    for candidate in candidates
                    if candidate.archive_member and candidate.parent_eligible
                ),
                key=lambda candidate: candidate.organism_id,
            )
        )
