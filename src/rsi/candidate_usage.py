"""Host-side candidate usage reservation and reconciliation."""

from __future__ import annotations

import hashlib
import hmac
import json
from contextlib import suppress
from decimal import Decimal, InvalidOperation
from typing import Literal, Protocol, cast

from rsi.budget import (
    CANDIDATE_INPUT_TOKEN_CEILING,
    BudgetConflict,
    BudgetEntry,
    BudgetReservation,
    TokenUsage,
)
from rsi.sqlite_budget import ReportedCall

MAX_USAGE_EXPORT_BYTES = 1_048_576


class CandidateUsageError(RuntimeError):
    """A candidate usage export could not be trusted or reconciled."""


class CandidateBudgetPort(Protocol):
    """Narrow durable budget boundary required by candidate orchestration."""

    def reserve(
        self,
        *,
        call_id: str,
        model: str,
        max_input_tokens: int,
        max_output_tokens: int,
    ) -> BudgetReservation: ...

    def mark_uncertain(self, *, call_id: str) -> BudgetEntry: ...

    def mark_inflight(self, *, call_id: str) -> BudgetEntry: ...

    def recover_inflight(self) -> tuple[BudgetEntry, ...]: ...

    def entry(self, call_id: str) -> BudgetEntry: ...

    def reconcile_run(
        self,
        *,
        reservation_call_id: str,
        calls: tuple[ReportedCall, ...],
    ) -> tuple[BudgetEntry, ...]: ...


class CandidateUsagePort(Protocol):
    """Budgeted run lifecycle consumed by Docker orchestration."""

    def reserve_run(
        self,
        *,
        manifest_hash: str,
        run_id: str,
        model: str,
        max_calls: int,
        max_output_tokens: int,
    ) -> str: ...

    def reconcile_export(
        self,
        *,
        reservation_call_id: str,
        report: str,
        attestation_key: str,
        max_calls: int,
        max_output_tokens: int,
    ) -> tuple[BudgetEntry, ...]: ...

    def mark_run_inflight(self, *, reservation_call_id: str) -> None: ...

    def mark_run_uncertain(self, *, reservation_call_id: str) -> None: ...


class CandidateUsageAccounting:
    """Reserve and reconcile one candidate run without exposing persistence."""

    def __init__(self, *, ledger: CandidateBudgetPort) -> None:
        self._ledger = ledger
        self._ledger.recover_inflight()

    def reserve_run(
        self,
        *,
        manifest_hash: str,
        run_id: str,
        model: str,
        max_calls: int,
        max_output_tokens: int,
    ) -> str:
        if len(manifest_hash) != 64 or any(
            character not in "0123456789abcdef" for character in manifest_hash
        ):
            raise ValueError("manifest_hash must be lowercase 64-hex")
        if not run_id or not model:
            raise ValueError("run_id and model must not be empty")
        if type(max_calls) is not int or type(max_output_tokens) is not int:
            raise TypeError("candidate usage limits must be strict integers")
        if max_calls <= 0 or max_output_tokens <= 0:
            raise ValueError("candidate usage limits must be positive")
        call_id = hashlib.sha256(
            f"{manifest_hash}:{run_id}:candidate-run-reservation".encode()
        ).hexdigest()
        self._ledger.reserve(
            call_id=call_id,
            model=model,
            max_input_tokens=max_calls * CANDIDATE_INPUT_TOKEN_CEILING,
            max_output_tokens=max_output_tokens,
        )
        entry = self._ledger.entry(call_id)
        if entry.status != "reserved":
            raise BudgetConflict(f"candidate run reservation is already {entry.status}")
        return call_id

    def mark_run_inflight(self, *, reservation_call_id: str) -> None:
        entry = self._ledger.mark_inflight(call_id=reservation_call_id)
        if entry.status != "inflight":
            raise BudgetConflict(f"candidate run did not enter inflight state: {entry.status}")

    def reconcile_export(
        self,
        *,
        reservation_call_id: str,
        report: str,
        attestation_key: str,
        max_calls: int,
        max_output_tokens: int,
    ) -> tuple[BudgetEntry, ...]:
        try:
            calls = _parse_usage_export(report, attestation_key=attestation_key)
            _validate_report_limits(
                calls,
                max_calls=max_calls,
                max_output_tokens=max_output_tokens,
            )
            return self._ledger.reconcile_run(
                reservation_call_id=reservation_call_id,
                calls=calls,
            )
        except Exception as error:
            self._mark_uncertain_after_failure(reservation_call_id)
            if isinstance(error, CandidateUsageError):
                raise
            raise CandidateUsageError("candidate usage reconciliation failed") from error

    def mark_run_uncertain(self, *, reservation_call_id: str) -> None:
        self._mark_uncertain_after_failure(reservation_call_id)

    def _mark_uncertain_after_failure(self, reservation_call_id: str) -> None:
        with suppress(BudgetConflict, KeyError):
            self._ledger.mark_uncertain(call_id=reservation_call_id)


def _parse_usage_export(
    report: str,
    *,
    attestation_key: str,
) -> tuple[ReportedCall, ...]:
    if len(attestation_key) != 64 or any(
        character not in "0123456789abcdef" for character in attestation_key
    ):
        raise CandidateUsageError("usage attestation key is invalid")
    if not isinstance(report, str):
        raise CandidateUsageError("usage export must be text")
    try:
        encoded = report.encode("utf-8")
    except UnicodeEncodeError as error:
        raise CandidateUsageError("usage export is not valid UTF-8") from error
    if not encoded or len(encoded) > MAX_USAGE_EXPORT_BYTES:
        raise CandidateUsageError("usage export exceeds its size limit")
    if not report.endswith("\n") or report.endswith("\n\n"):
        raise CandidateUsageError("usage export is not one canonical JSON line")
    try:
        value = json.loads(
            report,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, UnicodeError, ValueError) as error:
        raise CandidateUsageError("usage export is not strict JSON") from error
    fields = {"attestation", "calls", "terminal_call_count", "version"}
    if not isinstance(value, dict) or set(value) != fields:
        raise CandidateUsageError("usage export fields do not match the contract")
    if type(value["version"]) is not int or value["version"] != 2:
        raise CandidateUsageError("usage export version is unsupported")
    raw_calls = value["calls"]
    if not isinstance(raw_calls, list):
        raise CandidateUsageError("usage export calls must be an array")
    terminal_call_count = value["terminal_call_count"]
    if (
        type(terminal_call_count) is not int
        or terminal_call_count < 0
        or terminal_call_count != len(raw_calls)
    ):
        raise CandidateUsageError("usage export terminal call count is invalid")
    calls: list[ReportedCall] = []
    previous_call_id: str | None = None
    for raw_call in raw_calls:
        call = _parse_reported_call(raw_call)
        if previous_call_id is not None and call.call_id <= previous_call_id:
            raise CandidateUsageError("usage export calls are not uniquely sorted")
        previous_call_id = call.call_id
        calls.append(call)
    canonical = (
        json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )
    if canonical != report:
        raise CandidateUsageError("usage export is not canonical JSON")
    attestation = value["attestation"]
    if (
        not isinstance(attestation, str)
        or len(attestation) != 64
        or any(character not in "0123456789abcdef" for character in attestation)
    ):
        raise CandidateUsageError("usage export attestation is invalid")
    body = {
        "calls": raw_calls,
        "terminal_call_count": terminal_call_count,
        "version": 2,
    }
    canonical_body = json.dumps(
        body,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    expected_attestation = hmac.new(
        bytes.fromhex(attestation_key),
        canonical_body,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(attestation, expected_attestation):
        raise CandidateUsageError("usage export attestation does not match")
    return tuple(calls)


def _parse_reported_call(value: object) -> ReportedCall:
    fields = {
        "actual_usd",
        "call_id",
        "max_input_tokens",
        "max_output_tokens",
        "model",
        "reserved_usd",
        "status",
        "usage",
    }
    if not isinstance(value, dict) or set(value) != fields:
        raise CandidateUsageError("usage export call fields do not match the contract")
    call_id = value["call_id"]
    model = value["model"]
    if not _safe_text(call_id) or not _safe_text(model):
        raise CandidateUsageError("usage export call identity is invalid")
    max_input_tokens = value["max_input_tokens"]
    max_output_tokens = value["max_output_tokens"]
    if (
        type(max_input_tokens) is not int
        or type(max_output_tokens) is not int
        or max_input_tokens < 0
        or max_output_tokens < 0
    ):
        raise CandidateUsageError("usage export reservation bounds are invalid")
    reserved_usd = _parse_decimal(value["reserved_usd"], "reserved cost")
    status = value["status"]
    usage_value = value["usage"]
    actual_value = value["actual_usd"]
    if status == "settled":
        usage = _parse_usage(usage_value)
        actual_usd: Decimal | None = _parse_decimal(actual_value, "actual cost")
    elif status == "uncertain":
        if usage_value is not None or actual_value is not None:
            raise CandidateUsageError("uncertain usage export call claims exact usage")
        usage = None
        actual_usd = None
    else:
        raise CandidateUsageError("usage export call is not terminal")
    return ReportedCall(
        call_id=cast(str, call_id),
        model=cast(str, model),
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
        status=cast(Literal["settled", "uncertain"], status),
        reported_reserved_usd=reserved_usd,
        reported_actual_usd=actual_usd,
        usage=usage,
    )


def _parse_usage(value: object) -> TokenUsage:
    fields = {"cached_input_tokens", "input_tokens", "output_tokens"}
    if not isinstance(value, dict) or set(value) != fields:
        raise CandidateUsageError("usage export token fields do not match the contract")
    try:
        return TokenUsage(
            input_tokens=cast(int, value["input_tokens"]),
            cached_input_tokens=cast(int, value["cached_input_tokens"]),
            output_tokens=cast(int, value["output_tokens"]),
        )
    except (TypeError, ValueError) as error:
        raise CandidateUsageError("usage export token counts are invalid") from error


def _validate_report_limits(
    calls: tuple[ReportedCall, ...],
    *,
    max_calls: int,
    max_output_tokens: int,
) -> None:
    if type(max_calls) is not int or type(max_output_tokens) is not int:
        raise TypeError("candidate report limits must be strict integers")
    if max_calls <= 0 or max_output_tokens <= 0:
        raise ValueError("candidate report limits must be positive")
    if len(calls) > max_calls:
        raise CandidateUsageError("usage export exceeds the gateway call limit")
    reserved_output_tokens = 0
    for call in calls:
        if call.max_input_tokens != CANDIDATE_INPUT_TOKEN_CEILING:
            raise CandidateUsageError("usage export changed the gateway input limit")
        if call.max_output_tokens <= 0:
            raise CandidateUsageError("usage export has an invalid output limit")
        reserved_output_tokens += call.max_output_tokens
    if reserved_output_tokens > max_output_tokens:
        raise CandidateUsageError("usage export exceeds the gateway output limit")


def _parse_decimal(value: object, label: str) -> Decimal:
    if not isinstance(value, str):
        raise CandidateUsageError(f"usage export {label} is not decimal text")
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise CandidateUsageError(f"usage export {label} is invalid") from error
    if not parsed.is_finite() or parsed < 0 or str(parsed) != value:
        raise CandidateUsageError(f"usage export {label} is not canonical")
    return parsed


def _safe_text(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and not any(character in value for character in "\x00\r\n")
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON number: {value}")
