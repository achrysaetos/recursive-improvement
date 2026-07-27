from decimal import Decimal

import pytest

from rsi.selection import ArchiveSelector, ParentCandidate


def candidate(
    organism_id: int,
    *,
    passes: int,
    cost: str,
    runtime: float,
    invalid: int = 0,
    archived: bool = True,
    eligible: bool = True,
) -> ParentCandidate:
    return ParentCandidate(
        organism_id=organism_id,
        development_passes=passes,
        usd_cost=Decimal(cost),
        wall_seconds=runtime,
        invalid_runs=invalid,
        total_runs=8,
        archive_member=archived,
        parent_eligible=eligible,
    )


def test_pareto_frontier_excludes_strictly_dominated_organisms() -> None:
    selector = ArchiveSelector()
    candidates = [
        candidate(1, passes=5, cost="1.00", runtime=10),
        candidate(2, passes=4, cost="1.20", runtime=12),
        candidate(3, passes=6, cost="1.50", runtime=9),
    ]

    assert {item.organism_id for item in selector.pareto_frontier(candidates)} == {1, 3}


def test_selection_is_reproducible_from_seed_and_draw_index() -> None:
    selector = ArchiveSelector()
    candidates = [
        candidate(1, passes=5, cost="1.00", runtime=10),
        candidate(2, passes=4, cost="1.20", runtime=12),
        candidate(3, passes=6, cost="1.50", runtime=9),
    ]

    first = selector.select(candidates, seed=42, draw_index=7)
    second = selector.select(list(reversed(candidates)), seed=42, draw_index=7)

    assert first == second
    assert first.seed == 42
    assert first.draw_index == 7


def test_selector_uses_recorded_75_25_mixture() -> None:
    selector = ArchiveSelector()
    candidates = [
        candidate(1, passes=5, cost="1.00", runtime=10),
        candidate(2, passes=4, cost="1.20", runtime=12),
    ]

    pools = [selector.select(candidates, seed=9, draw_index=index).pool for index in range(1_000)]
    frontier_fraction = pools.count("pareto") / len(pools)

    assert 0.70 <= frontier_fraction <= 0.80


def test_selector_rejects_non_archived_or_ineligible_only_pool() -> None:
    selector = ArchiveSelector()

    with pytest.raises(ValueError, match="eligible"):
        selector.select(
            [
                candidate(
                    1,
                    passes=1,
                    cost="1",
                    runtime=1,
                    archived=False,
                ),
                candidate(
                    2,
                    passes=1,
                    cost="1",
                    runtime=1,
                    eligible=False,
                ),
            ],
            seed=1,
            draw_index=0,
        )
