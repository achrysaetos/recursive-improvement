"""Fail-closed accounting for trusted model calls."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from threading import RLock
from typing import Literal, Protocol

from rsi.models import PricingSnapshot

CANDIDATE_MAX_REQUEST_BYTES = 262_144
# One input token per allowed request byte is the mathematical worst case for
# UTF-8 text. The fixed envelope conservatively covers provider-side framing.
CANDIDATE_INPUT_TOKEN_FIXED_ENVELOPE = 256
CANDIDATE_INPUT_TOKEN_CEILING = CANDIDATE_MAX_REQUEST_BYTES + CANDIDATE_INPUT_TOKEN_FIXED_ENVELOPE


class BudgetExhausted(RuntimeError):
    """Raised before a call whose conservative reservation would exceed budget."""


class BudgetConflict(RuntimeError):
    """Raised when a call ID is reused with different reservation parameters."""


@dataclass(frozen=True, slots=True)
class BudgetReservation:
    call_id: str
    model: str
    max_input_tokens: int
    max_output_tokens: int
    reserved_usd: Decimal


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        counts = (self.input_tokens, self.cached_input_tokens, self.output_tokens)
        if any(type(count) is not int for count in counts):
            raise TypeError("token usage must contain strict integers")
        if min(self.input_tokens, self.cached_input_tokens, self.output_tokens) < 0:
            raise ValueError("token usage must be non-negative")
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError("cached input tokens cannot exceed input tokens")


@dataclass(frozen=True, slots=True)
class BudgetEntry:
    reservation: BudgetReservation
    status: Literal["reserved", "inflight", "settled", "uncertain", "rejected"]
    usage: TokenUsage | None = None
    actual_usd: Decimal | None = None


class BudgetPort(Protocol):
    """Persistence seam used by the gateway's trusted accounting path."""

    def reserve(
        self,
        *,
        call_id: str,
        model: str,
        max_input_tokens: int,
        max_output_tokens: int,
    ) -> BudgetReservation: ...

    def settle(self, *, call_id: str, usage: TokenUsage) -> BudgetEntry: ...

    def mark_uncertain(self, *, call_id: str) -> BudgetEntry: ...


class BudgetLedger:
    """Atomic, in-process budget reservations against frozen prices."""

    def __init__(
        self,
        *,
        max_usd: Decimal,
        pricing: tuple[PricingSnapshot, ...],
    ) -> None:
        if not max_usd.is_finite() or max_usd <= 0:
            raise ValueError("max_usd must be a positive finite decimal")
        self._max_usd = max_usd
        self._pricing = {snapshot.model: snapshot for snapshot in pricing}
        if len(self._pricing) != len(pricing):
            raise ValueError("pricing contains duplicate models")
        self._entries: dict[str, BudgetEntry] = {}
        self._committed_usd = Decimal(0)
        self._lock = RLock()

    @property
    def committed_usd(self) -> Decimal:
        with self._lock:
            return self._committed_usd

    @property
    def remaining_usd(self) -> Decimal:
        with self._lock:
            return self._max_usd - self._committed_usd

    def entry(self, call_id: str) -> BudgetEntry:
        with self._lock:
            return self._entry(call_id)

    def entries(self) -> tuple[BudgetEntry, ...]:
        with self._lock:
            return tuple(self._entries[call_id] for call_id in sorted(self._entries))

    def reserve(
        self,
        *,
        call_id: str,
        model: str,
        max_input_tokens: int,
        max_output_tokens: int,
    ) -> BudgetReservation:
        if not call_id:
            raise ValueError("call_id must not be empty")
        if type(max_input_tokens) is not int or type(max_output_tokens) is not int:
            raise TypeError("token limits must be strict integers")
        if max_input_tokens < 0 or max_output_tokens < 0:
            raise ValueError("token limits must be non-negative")
        try:
            price = self._pricing[model]
        except KeyError as error:
            raise ValueError(f"model has no frozen price: {model}") from error
        input_rate = max(
            price.input_usd_per_million,
            price.cached_input_usd_per_million,
        )
        reserved_usd = (
            Decimal(max_input_tokens) * input_rate
            + Decimal(max_output_tokens) * price.output_usd_per_million
        ) / Decimal(1_000_000)
        reservation = BudgetReservation(
            call_id=call_id,
            model=model,
            max_input_tokens=max_input_tokens,
            max_output_tokens=max_output_tokens,
            reserved_usd=reserved_usd,
        )
        with self._lock:
            existing = self._entries.get(call_id)
            if existing is not None:
                if existing.reservation != reservation:
                    raise BudgetConflict("call_id was already reserved with different parameters")
                return existing.reservation
            if self._committed_usd + reserved_usd > self._max_usd:
                raise BudgetExhausted("model-call reservation would exceed max_usd")
            self._entries[call_id] = BudgetEntry(
                reservation=reservation,
                status="reserved",
            )
            self._committed_usd += reserved_usd
        return reservation

    def settle(self, *, call_id: str, usage: TokenUsage) -> BudgetEntry:
        with self._lock:
            entry = self._entry(call_id)
            if entry.status == "settled":
                if entry.usage != usage:
                    raise BudgetConflict("settled call cannot be changed")
                return entry
            if entry.status == "uncertain":
                raise BudgetConflict("an uncertain call cannot be settled")
            reservation = entry.reservation
            if (
                usage.input_tokens > reservation.max_input_tokens
                or usage.output_tokens > reservation.max_output_tokens
            ):
                raise BudgetConflict("actual usage exceeds the conservative reservation")
            price = self._pricing[reservation.model]
            actual_usd = price.cost(
                input_tokens=usage.input_tokens,
                cached_input_tokens=usage.cached_input_tokens,
                output_tokens=usage.output_tokens,
            )
            if actual_usd > reservation.reserved_usd:
                raise BudgetConflict("actual cost exceeds the conservative reservation")
            settled = BudgetEntry(
                reservation=reservation,
                status="settled",
                usage=usage,
                actual_usd=actual_usd,
            )
            self._entries[call_id] = settled
            self._committed_usd -= reservation.reserved_usd - actual_usd
            return settled

    def mark_uncertain(self, *, call_id: str) -> BudgetEntry:
        with self._lock:
            entry = self._entry(call_id)
            if entry.status == "settled":
                raise BudgetConflict("a settled call cannot become uncertain")
            if entry.status == "uncertain":
                return entry
            uncertain = BudgetEntry(
                reservation=entry.reservation,
                status="uncertain",
            )
            self._entries[call_id] = uncertain
            return uncertain

    def _entry(self, call_id: str) -> BudgetEntry:
        try:
            return self._entries[call_id]
        except KeyError as error:
            raise KeyError(f"call was not reserved: {call_id}") from error
