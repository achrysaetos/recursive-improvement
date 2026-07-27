"""Provider-neutral trusted model-gateway core."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import RLock
from typing import Literal, Protocol, cast

from rsi.budget import BudgetExhausted, BudgetPort, TokenUsage

MessageRole = Literal["system", "user", "assistant"]
ReasoningEffort = Literal["minimal", "low", "medium", "high", "xhigh"]


class GatewayRejected(ValueError):
    """Raised when an untrusted query violates the gateway contract."""


class LeaseRejected(GatewayRejected):
    """Raised when authentication or lease bindings do not match."""


class RequestRejected(GatewayRejected):
    """Raised when an untrusted request violates the fixed query schema."""


class SequenceRejected(GatewayRejected):
    """Raised when a request skips or exceeds the lease call sequence."""


class ReplayConflict(GatewayRejected):
    """Raised when a completed call sequence is replayed with changed input."""


class UpstreamUncertain(RuntimeError):
    """Raised when a reserved upstream call cannot be settled with exact usage."""


@dataclass(frozen=True, slots=True)
class GatewayMessage:
    role: MessageRole
    content: str


@dataclass(frozen=True, slots=True)
class UpstreamRequest:
    model: str
    reasoning_effort: ReasoningEffort
    messages: tuple[GatewayMessage, ...]
    max_output_tokens: int
    idempotency_key: str


@dataclass(frozen=True, slots=True)
class UpstreamResponse:
    content: str
    usage: TokenUsage


class ModelUpstream(Protocol):
    def complete(self, request: UpstreamRequest) -> UpstreamResponse: ...


@dataclass(frozen=True, slots=True)
class GatewayResponse:
    call_seq: int
    content: str
    usage: TokenUsage

    def to_payload(self) -> dict[str, object]:
        return {
            "call_seq": self.call_seq,
            "content": self.content,
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "cached_input_tokens": self.usage.cached_input_tokens,
                "output_tokens": self.usage.output_tokens,
            },
        }


@dataclass(frozen=True, slots=True)
class _Query:
    run_id: str
    call_seq: int
    messages: tuple[GatewayMessage, ...]
    max_output_tokens: int
    canonical_json: str


@dataclass(frozen=True, slots=True)
class _CallRecord:
    request_hash: str
    state: Literal["inflight", "completed", "uncertain"]
    response: GatewayResponse | None = None


@dataclass(slots=True)
class _Lease:
    token_digest: str
    run_id: str
    source_ip: str
    manifest_hash: str
    model: str
    reasoning_effort: ReasoningEffort
    max_calls: int
    max_output_tokens: int
    expires_at: datetime
    next_call_seq: int = 1
    committed_output_tokens: int = 0
    calls: dict[int, _CallRecord] = field(default_factory=dict)


class GatewayService:
    """Trusted policy enforcement around one fixed upstream model port."""

    def __init__(
        self,
        *,
        upstream: ModelUpstream,
        budget: BudgetPort,
        clock: Callable[[], datetime],
        entropy: Callable[[], bytes],
        input_token_upper_bound: Callable[[tuple[GatewayMessage, ...]], int],
        max_request_bytes: int,
    ) -> None:
        if max_request_bytes <= 0:
            raise ValueError("max_request_bytes must be positive")
        self._upstream = upstream
        self._budget = budget
        self._clock = clock
        self._entropy = entropy
        self._input_token_upper_bound = input_token_upper_bound
        self._max_request_bytes = max_request_bytes
        self._leases: dict[str, _Lease] = {}
        self._budget_exhausted = False
        self._lock = RLock()

    def issue_lease(
        self,
        *,
        run_id: str,
        source_ip: str,
        manifest_hash: str,
        model: str,
        reasoning_effort: ReasoningEffort,
        max_calls: int,
        max_output_tokens: int,
        expires_at: datetime,
    ) -> str:
        if not run_id:
            raise ValueError("run_id must not be empty")
        normalized_ip = str(ipaddress.ip_address(source_ip))
        invalid_manifest = len(manifest_hash) != 64 or any(
            char not in "0123456789abcdef" for char in manifest_hash
        )
        if invalid_manifest:
            raise ValueError("manifest_hash must be a lowercase SHA-256 digest")
        if not model:
            raise ValueError("model must not be empty")
        if reasoning_effort not in {"minimal", "low", "medium", "high", "xhigh"}:
            raise ValueError("unsupported reasoning effort")
        if max_calls <= 0 or max_output_tokens <= 0:
            raise ValueError("lease caps must be positive")
        now = _aware_utc(self._clock())
        expiry = _aware_utc(expires_at)
        if expiry <= now:
            raise ValueError("lease must expire in the future")
        token = hashlib.sha256(self._entropy()).hexdigest()
        token_digest = _token_digest(token)
        lease = _Lease(
            token_digest=token_digest,
            run_id=run_id,
            source_ip=normalized_ip,
            manifest_hash=manifest_hash,
            model=model,
            reasoning_effort=reasoning_effort,
            max_calls=max_calls,
            max_output_tokens=max_output_tokens,
            expires_at=expiry,
        )
        with self._lock:
            if token_digest in self._leases:
                raise RuntimeError("lease token collision")
            self._leases[token_digest] = lease
        return token

    def query(
        self,
        *,
        token: str,
        source_ip: str,
        payload: Mapping[str, object],
    ) -> GatewayResponse:
        with self._lock:
            lease = self._resolve_lease(token=token, source_ip=source_ip)
            query = self._parse_query(payload)
            if query.run_id != lease.run_id:
                raise LeaseRejected("run_id does not match the lease")
            request_hash = hashlib.sha256(query.canonical_json.encode()).hexdigest()
            if query.call_seq < lease.next_call_seq:
                record = lease.calls.get(query.call_seq)
                if record is None:
                    raise SequenceRejected("call sequence is no longer replayable")
                if record.request_hash != request_hash:
                    raise ReplayConflict("call_seq was replayed with changed input")
                if record.state == "uncertain":
                    raise UpstreamUncertain("upstream outcome remains uncertain")
                if record.response is None:  # pragma: no cover - lock invariant
                    raise UpstreamUncertain("upstream call has no settled response")
                return record.response
            if query.call_seq > lease.next_call_seq:
                raise SequenceRejected("call_seq must be strictly increasing")
            if query.call_seq > lease.max_calls:
                raise SequenceRejected("lease call cap exceeded")
            if lease.committed_output_tokens + query.max_output_tokens > lease.max_output_tokens:
                raise SequenceRejected("lease output-token cap exceeded")
            if self._budget_exhausted:
                raise BudgetExhausted("gateway budget was previously exhausted")
            idempotency_key = hashlib.sha256(
                (f"{lease.manifest_hash}:{lease.run_id}:{query.call_seq}:{request_hash}").encode()
            ).hexdigest()
            input_limit = self._input_token_upper_bound(query.messages)
            if input_limit < 0:
                raise RuntimeError("trusted input token upper bound returned a negative value")
            try:
                reservation = self._budget.reserve(
                    call_id=idempotency_key,
                    model=lease.model,
                    max_input_tokens=input_limit,
                    max_output_tokens=query.max_output_tokens,
                )
            except BudgetExhausted:
                self._budget_exhausted = True
                raise
            lease.committed_output_tokens += query.max_output_tokens
            lease.calls[query.call_seq] = _CallRecord(
                request_hash=request_hash,
                state="inflight",
            )
            upstream_request = UpstreamRequest(
                model=lease.model,
                reasoning_effort=lease.reasoning_effort,
                messages=query.messages,
                max_output_tokens=query.max_output_tokens,
                idempotency_key=idempotency_key,
            )
            try:
                result = self._upstream.complete(upstream_request)
                self._validate_upstream_response(result)
                self._budget.settle(call_id=reservation.call_id, usage=result.usage)
            except Exception as error:
                self._budget.mark_uncertain(call_id=reservation.call_id)
                lease.calls[query.call_seq] = _CallRecord(
                    request_hash=request_hash,
                    state="uncertain",
                )
                lease.next_call_seq += 1
                raise UpstreamUncertain("upstream outcome is uncertain") from error
            lease.committed_output_tokens -= query.max_output_tokens - result.usage.output_tokens
            response = GatewayResponse(
                call_seq=query.call_seq,
                content=result.content,
                usage=result.usage,
            )
            lease.calls[query.call_seq] = _CallRecord(
                request_hash=request_hash,
                state="completed",
                response=response,
            )
            lease.next_call_seq += 1
            return response

    @staticmethod
    def _validate_upstream_response(response: object) -> None:
        if not isinstance(response, UpstreamResponse):
            raise TypeError("upstream returned a non-normalized response")
        if not isinstance(response.content, str) or not _valid_content(response.content):
            raise ValueError("upstream content is not a valid normalized string")

    def _resolve_lease(self, *, token: str, source_ip: str) -> _Lease:
        if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
            raise LeaseRejected("invalid lease token")
        try:
            lease = self._leases[_token_digest(token)]
        except KeyError as error:
            raise LeaseRejected("unknown lease token") from error
        try:
            normalized_ip = str(ipaddress.ip_address(source_ip))
        except ValueError as error:
            raise LeaseRejected("invalid source IP") from error
        if normalized_ip != lease.source_ip:
            raise LeaseRejected("source IP does not match the lease")
        if _aware_utc(self._clock()) >= lease.expires_at:
            raise LeaseRejected("lease expired")
        return lease

    def _parse_query(self, payload: Mapping[str, object]) -> _Query:
        allowed = {"run_id", "call_seq", "messages", "max_output_tokens"}
        if set(payload) != allowed:
            raise RequestRejected("query fields do not match the fixed contract")
        run_id = payload["run_id"]
        call_seq = payload["call_seq"]
        max_output_tokens = payload["max_output_tokens"]
        raw_messages = payload["messages"]
        if not isinstance(run_id, str) or not run_id:
            raise RequestRejected("run_id must be a non-empty string")
        if isinstance(call_seq, bool) or not isinstance(call_seq, int) or call_seq <= 0:
            raise RequestRejected("call_seq must be a positive integer")
        if (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens <= 0
        ):
            raise RequestRejected("max_output_tokens must be a positive integer")
        if not isinstance(raw_messages, Sequence) or isinstance(raw_messages, (str, bytes)):
            raise RequestRejected("messages must be a sequence")
        messages = tuple(self._parse_message(raw) for raw in raw_messages)
        if not messages:
            raise RequestRejected("messages must not be empty")
        canonical = json.dumps(
            {
                "call_seq": call_seq,
                "max_output_tokens": max_output_tokens,
                "messages": [
                    {"content": message.content, "role": message.role} for message in messages
                ],
                "run_id": run_id,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        if len(canonical.encode()) > self._max_request_bytes:
            raise RequestRejected("query exceeds the request-size limit")
        return _Query(
            run_id=run_id,
            call_seq=call_seq,
            messages=messages,
            max_output_tokens=max_output_tokens,
            canonical_json=canonical,
        )

    @staticmethod
    def _parse_message(raw: object) -> GatewayMessage:
        if not isinstance(raw, Mapping) or set(raw) != {"role", "content"}:
            raise RequestRejected("message fields do not match the fixed contract")
        role = raw["role"]
        content = raw["content"]
        if role not in {"system", "user", "assistant"}:
            raise RequestRejected("unsupported message role")
        if not isinstance(content, str) or not content:
            raise RequestRejected("message content must be a non-empty string")
        if not _valid_content(content):
            raise RequestRejected("message content contains invalid control characters")
        return GatewayMessage(role=cast(MessageRole, role), content=content)


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _valid_content(content: str) -> bool:
    try:
        content.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return all(
        char in {"\t", "\n", "\r"} or unicodedata.category(char) not in {"Cc", "Cs"}
        for char in content
    )


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(UTC)
