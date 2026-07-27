from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from threading import Barrier

import pytest
from pydantic import AnyHttpUrl

from rsi.budget import BudgetConflict, BudgetExhausted, BudgetLedger, TokenUsage
from rsi.models import PricingSnapshot


def _pricing(
    *,
    input_rate: str = "2",
    cached_rate: str = "0.5",
    output_rate: str = "8",
) -> PricingSnapshot:
    return PricingSnapshot(
        model="candidate-exact",
        effective_date=date(2026, 7, 26),
        source_url=AnyHttpUrl("https://example.test/pricing"),
        input_usd_per_million=Decimal(input_rate),
        cached_input_usd_per_million=Decimal(cached_rate),
        output_usd_per_million=Decimal(output_rate),
    )


def test_reservation_fails_closed_before_crossing_budget() -> None:
    ledger = BudgetLedger(max_usd=Decimal("0.01"), pricing=(_pricing(),))

    first = ledger.reserve(
        call_id="run-1:1",
        model="candidate-exact",
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )

    assert first.reserved_usd == Decimal("0.010")
    with pytest.raises(BudgetExhausted):
        ledger.reserve(
            call_id="run-1:2",
            model="candidate-exact",
            max_input_tokens=1,
            max_output_tokens=1,
        )
    assert ledger.committed_usd == Decimal("0.010")


def test_identical_reservation_is_idempotent_but_changed_reuse_is_rejected() -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),))

    first = ledger.reserve(
        call_id="run-1:1",
        model="candidate-exact",
        max_input_tokens=100,
        max_output_tokens=200,
    )
    retry = ledger.reserve(
        call_id="run-1:1",
        model="candidate-exact",
        max_input_tokens=100,
        max_output_tokens=200,
    )

    assert retry == first
    assert ledger.committed_usd == first.reserved_usd
    with pytest.raises(BudgetConflict):
        ledger.reserve(
            call_id="run-1:1",
            model="candidate-exact",
            max_input_tokens=101,
            max_output_tokens=200,
        )


def test_settlement_charges_exact_cached_and_uncached_usage() -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),))
    reservation = ledger.reserve(
        call_id="run-1:1",
        model="candidate-exact",
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )

    entry = ledger.settle(
        call_id="run-1:1",
        usage=TokenUsage(input_tokens=800, cached_input_tokens=600, output_tokens=500),
    )

    assert reservation.reserved_usd == Decimal("0.010")
    assert entry.status == "settled"
    assert entry.actual_usd == Decimal("0.0047")
    assert ledger.committed_usd == Decimal("0.0047")


def test_uncertain_call_retains_full_reservation() -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),))
    reservation = ledger.reserve(
        call_id="run-1:1",
        model="candidate-exact",
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )

    entry = ledger.mark_uncertain(call_id="run-1:1")

    assert entry.status == "uncertain"
    assert entry.actual_usd is None
    assert ledger.committed_usd == reservation.reserved_usd
    with pytest.raises(BudgetConflict):
        ledger.settle(
            call_id="run-1:1",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        )


def test_usage_outside_reservation_is_rejected_without_releasing_money() -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),))
    reservation = ledger.reserve(
        call_id="run-1:1",
        model="candidate-exact",
        max_input_tokens=10,
        max_output_tokens=20,
    )

    with pytest.raises(BudgetConflict):
        ledger.settle(
            call_id="run-1:1",
            usage=TokenUsage(input_tokens=11, cached_input_tokens=0, output_tokens=20),
        )

    assert ledger.committed_usd == reservation.reserved_usd


def test_concurrent_reservations_cannot_oversubscribe_budget() -> None:
    ledger = BudgetLedger(max_usd=Decimal("0.01"), pricing=(_pricing(),))
    barrier = Barrier(2)

    def attempt(call_id: str) -> str:
        barrier.wait()
        try:
            ledger.reserve(
                call_id=call_id,
                model="candidate-exact",
                max_input_tokens=1_000,
                max_output_tokens=500,
            )
        except BudgetExhausted:
            return "exhausted"
        return "reserved"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, ("run-1:1", "run-2:1")))

    assert sorted(outcomes) == ["exhausted", "reserved"]
    assert ledger.committed_usd == Decimal("0.006")


def test_ledger_exposes_immutable_records_for_transactional_persistence_adapter() -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),))
    ledger.reserve(
        call_id="run-1:1",
        model="candidate-exact",
        max_input_tokens=100,
        max_output_tokens=200,
    )
    settled = ledger.settle(
        call_id="run-1:1",
        usage=TokenUsage(input_tokens=80, cached_input_tokens=60, output_tokens=50),
    )

    assert ledger.entry("run-1:1") == settled
    assert ledger.entries() == (settled,)
    assert ledger.remaining_usd == Decimal("0.99953")


@pytest.mark.parametrize(
    "usage",
    [
        (True, 0, 0),
        (1.5, 0, 0),
        (1, 2, 0),
        (-1, 0, 0),
    ],
)
def test_token_usage_requires_consistent_strict_integers(
    usage: tuple[object, object, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        TokenUsage(
            input_tokens=usage[0],  # type: ignore[arg-type]
            cached_input_tokens=usage[1],  # type: ignore[arg-type]
            output_tokens=usage[2],  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("invalid_limit", [True, 1.5, -1])
def test_reservation_requires_nonnegative_strict_integer_limits(
    invalid_limit: object,
) -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),))

    with pytest.raises((TypeError, ValueError)):
        ledger.reserve(
            call_id="run-1:1",
            model="candidate-exact",
            max_input_tokens=invalid_limit,  # type: ignore[arg-type]
            max_output_tokens=1,
        )
