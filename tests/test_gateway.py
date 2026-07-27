from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import AnyHttpUrl

from rsi.budget import BudgetExhausted, BudgetLedger, TokenUsage
from rsi.gateway import (
    GatewayResponse,
    GatewayService,
    LeaseRejected,
    ReplayConflict,
    RequestRejected,
    SequenceRejected,
    UpstreamRequest,
    UpstreamResponse,
    UpstreamUncertain,
)
from rsi.models import PricingSnapshot


class RecordingUpstream:
    def __init__(self, response: UpstreamResponse) -> None:
        self.response = response
        self.requests: list[UpstreamRequest] = []

    def complete(self, request: UpstreamRequest) -> UpstreamResponse:
        self.requests.append(request)
        return self.response


class RaisingUpstream:
    def __init__(self) -> None:
        self.requests: list[UpstreamRequest] = []

    def complete(self, request: UpstreamRequest) -> UpstreamResponse:
        self.requests.append(request)
        raise OSError("connection outcome is unknown")


def _pricing() -> PricingSnapshot:
    return PricingSnapshot(
        model="candidate-exact",
        effective_date=date(2026, 7, 26),
        source_url=AnyHttpUrl("https://example.test/pricing"),
        input_usd_per_million=Decimal("2"),
        cached_input_usd_per_million=Decimal("0.5"),
        output_usd_per_million=Decimal("8"),
    )


def _gateway(
    *,
    upstream: RecordingUpstream,
    now: datetime,
    max_usd: str = "1",
) -> GatewayService:
    return GatewayService(
        upstream=upstream,
        budget=BudgetLedger(max_usd=Decimal(max_usd), pricing=(_pricing(),)),
        clock=lambda: now,
        entropy=lambda: b"deterministic lease entropy",
        input_token_upper_bound=lambda _messages: 100,
        max_request_bytes=4_096,
    )


def _issue_lease(gateway: GatewayService, now: datetime) -> str:
    return gateway.issue_lease(
        run_id="run-123",
        source_ip="172.28.0.9",
        manifest_hash="a" * 64,
        model="candidate-exact",
        reasoning_effort="high",
        max_calls=2,
        max_output_tokens=100,
        expires_at=now + timedelta(minutes=5),
    )


def test_query_uses_lease_policy_and_returns_only_normalized_result() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="normalized answer",
            usage=TokenUsage(input_tokens=80, cached_input_tokens=20, output_tokens=7),
        )
    )
    gateway = _gateway(upstream=upstream, now=now)
    token = _issue_lease(gateway, now)

    response = gateway.query(
        token=token,
        source_ip="172.28.0.9",
        payload={
            "run_id": "run-123",
            "call_seq": 1,
            "messages": [{"role": "user", "content": "Fix the tests."}],
            "max_output_tokens": 20,
        },
    )

    assert response == GatewayResponse(
        call_seq=1,
        content="normalized answer",
        usage=TokenUsage(input_tokens=80, cached_input_tokens=20, output_tokens=7),
    )
    assert response.to_payload() == {
        "call_seq": 1,
        "content": "normalized answer",
        "usage": {
            "input_tokens": 80,
            "cached_input_tokens": 20,
            "output_tokens": 7,
        },
    }
    assert len(upstream.requests) == 1
    request = upstream.requests[0]
    assert request.model == "candidate-exact"
    assert request.reasoning_effort == "high"
    assert request.max_output_tokens == 20
    assert request.messages[0].content == "Fix the tests."
    assert len(request.idempotency_key) == 64


@pytest.mark.parametrize("forbidden_field", ["model", "endpoint", "tools", "headers"])
def test_candidate_cannot_supply_trusted_upstream_fields(forbidden_field: str) -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="unused",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        )
    )
    gateway = _gateway(upstream=upstream, now=now)
    token = _issue_lease(gateway, now)
    payload: dict[str, object] = {
        "run_id": "run-123",
        "call_seq": 1,
        "messages": [{"role": "user", "content": "hello"}],
        "max_output_tokens": 10,
        forbidden_field: "candidate-choice",
    }

    with pytest.raises(RequestRejected):
        gateway.query(token=token, source_ip="172.28.0.9", payload=payload)

    assert upstream.requests == []


@pytest.mark.parametrize(
    ("token", "source_ip", "run_id"),
    [
        ("0" * 64, "172.28.0.9", "run-123"),
        ("issued", "172.28.0.10", "run-123"),
        ("issued", "172.28.0.9", "other-run"),
    ],
)
def test_lease_is_bound_to_token_source_ip_and_run(
    token: str,
    source_ip: str,
    run_id: str,
) -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="unused",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        )
    )
    gateway = _gateway(upstream=upstream, now=now)
    issued = _issue_lease(gateway, now)
    request_token = issued if token == "issued" else token

    with pytest.raises(LeaseRejected):
        gateway.query(
            token=request_token,
            source_ip=source_ip,
            payload={
                "run_id": run_id,
                "call_seq": 1,
                "messages": [{"role": "user", "content": "hello"}],
                "max_output_tokens": 10,
            },
        )

    assert upstream.requests == []


def test_identical_retry_returns_cached_response_without_new_call_or_charge() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="once",
            usage=TokenUsage(input_tokens=50, cached_input_tokens=10, output_tokens=5),
        )
    )
    budget = BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),))
    gateway = GatewayService(
        upstream=upstream,
        budget=budget,
        clock=lambda: now,
        entropy=lambda: b"retry lease",
        input_token_upper_bound=lambda _messages: 100,
        max_request_bytes=4_096,
    )
    token = _issue_lease(gateway, now)
    payload = {
        "run_id": "run-123",
        "call_seq": 1,
        "messages": [{"role": "user", "content": "same request"}],
        "max_output_tokens": 20,
    }

    first = gateway.query(token=token, source_ip="172.28.0.9", payload=payload)
    charged = budget.committed_usd
    retry = gateway.query(
        token=token,
        source_ip="172.28.0.9",
        payload={
            "max_output_tokens": 20,
            "messages": [{"content": "same request", "role": "user"}],
            "call_seq": 1,
            "run_id": "run-123",
        },
    )

    assert retry == first
    assert len(upstream.requests) == 1
    assert budget.committed_usd == charged


def test_changed_replay_is_rejected_and_skipping_sequence_is_rejected() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="once",
            usage=TokenUsage(input_tokens=50, cached_input_tokens=0, output_tokens=5),
        )
    )
    gateway = _gateway(upstream=upstream, now=now)
    token = _issue_lease(gateway, now)
    first = {
        "run_id": "run-123",
        "call_seq": 1,
        "messages": [{"role": "user", "content": "original"}],
        "max_output_tokens": 20,
    }
    gateway.query(token=token, source_ip="172.28.0.9", payload=first)

    changed = dict(first)
    changed["messages"] = [{"role": "user", "content": "changed"}]
    with pytest.raises(ReplayConflict):
        gateway.query(token=token, source_ip="172.28.0.9", payload=changed)

    skipped = dict(first)
    skipped["call_seq"] = 3
    with pytest.raises(SequenceRejected):
        gateway.query(token=token, source_ip="172.28.0.9", payload=skipped)

    assert len(upstream.requests) == 1


def test_budget_exhaustion_is_terminal_and_never_reaches_upstream() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="must not run",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        )
    )
    gateway = _gateway(upstream=upstream, now=now, max_usd="0.00025")
    token = _issue_lease(gateway, now)
    too_expensive = {
        "run_id": "run-123",
        "call_seq": 1,
        "messages": [{"role": "user", "content": "first"}],
        "max_output_tokens": 20,
    }
    affordable = dict(too_expensive)
    affordable["max_output_tokens"] = 1

    with pytest.raises(BudgetExhausted):
        gateway.query(token=token, source_ip="172.28.0.9", payload=too_expensive)
    with pytest.raises(BudgetExhausted):
        gateway.query(token=token, source_ip="172.28.0.9", payload=affordable)

    assert upstream.requests == []


def test_uncertain_upstream_call_keeps_reservation_and_is_never_replayed() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RaisingUpstream()
    budget = BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),))
    gateway = GatewayService(
        upstream=upstream,
        budget=budget,
        clock=lambda: now,
        entropy=lambda: b"uncertain lease",
        input_token_upper_bound=lambda _messages: 100,
        max_request_bytes=4_096,
    )
    token = _issue_lease(gateway, now)
    payload = {
        "run_id": "run-123",
        "call_seq": 1,
        "messages": [{"role": "user", "content": "uncertain"}],
        "max_output_tokens": 20,
    }

    with pytest.raises(UpstreamUncertain):
        gateway.query(token=token, source_ip="172.28.0.9", payload=payload)
    with pytest.raises(UpstreamUncertain):
        gateway.query(token=token, source_ip="172.28.0.9", payload=payload)

    assert len(upstream.requests) == 1
    assert budget.committed_usd == Decimal("0.00036")


def test_message_rejects_non_whitespace_control_characters() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="unused",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        )
    )
    gateway = _gateway(upstream=upstream, now=now)
    token = _issue_lease(gateway, now)

    with pytest.raises(RequestRejected):
        gateway.query(
            token=token,
            source_ip="172.28.0.9",
            payload={
                "run_id": "run-123",
                "call_seq": 1,
                "messages": [{"role": "user", "content": "bad\x01content"}],
                "max_output_tokens": 10,
            },
        )

    assert upstream.requests == []


def test_expired_lease_fails_before_upstream() -> None:
    issued_at = datetime(2026, 7, 26, 12, tzinfo=UTC)
    current_time = [issued_at]
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="unused",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        )
    )
    gateway = GatewayService(
        upstream=upstream,
        budget=BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),)),
        clock=lambda: current_time[0],
        entropy=lambda: b"expiring lease",
        input_token_upper_bound=lambda _messages: 100,
        max_request_bytes=120,
    )
    token = _issue_lease(gateway, issued_at)
    current_time[0] = issued_at + timedelta(minutes=6)
    payload = {
        "run_id": "run-123",
        "call_seq": 1,
        "messages": [{"role": "user", "content": "x" * 200}],
        "max_output_tokens": 10,
    }

    with pytest.raises(LeaseRejected):
        gateway.query(token=token, source_ip="172.28.0.9", payload=payload)

    assert upstream.requests == []


def test_request_size_limit_fails_before_upstream() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="unused",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        )
    )
    gateway = GatewayService(
        upstream=upstream,
        budget=BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),)),
        clock=lambda: now,
        entropy=lambda: b"size lease",
        input_token_upper_bound=lambda _messages: 100,
        max_request_bytes=120,
    )
    token = _issue_lease(gateway, now)

    with pytest.raises(RequestRejected):
        gateway.query(
            token=token,
            source_ip="172.28.0.9",
            payload={
                "run_id": "run-123",
                "call_seq": 1,
                "messages": [{"role": "user", "content": "x" * 200}],
                "max_output_tokens": 10,
            },
        )

    assert upstream.requests == []


def test_output_cap_releases_only_exact_settled_usage() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="small",
            usage=TokenUsage(input_tokens=50, cached_input_tokens=0, output_tokens=5),
        )
    )
    gateway = _gateway(upstream=upstream, now=now)
    token = _issue_lease(gateway, now)
    first = {
        "run_id": "run-123",
        "call_seq": 1,
        "messages": [{"role": "user", "content": "first"}],
        "max_output_tokens": 90,
    }
    second = {
        "run_id": "run-123",
        "call_seq": 2,
        "messages": [{"role": "user", "content": "second"}],
        "max_output_tokens": 95,
    }

    gateway.query(token=token, source_ip="172.28.0.9", payload=first)
    gateway.query(token=token, source_ip="172.28.0.9", payload=second)

    assert len(upstream.requests) == 2


def test_malformed_upstream_usage_becomes_uncertain_and_keeps_reservation() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="too much",
            usage=TokenUsage(input_tokens=100, cached_input_tokens=0, output_tokens=21),
        )
    )
    budget = BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),))
    gateway = GatewayService(
        upstream=upstream,
        budget=budget,
        clock=lambda: now,
        entropy=lambda: b"malformed usage lease",
        input_token_upper_bound=lambda _messages: 100,
        max_request_bytes=4_096,
    )
    token = _issue_lease(gateway, now)

    with pytest.raises(UpstreamUncertain):
        gateway.query(
            token=token,
            source_ip="172.28.0.9",
            payload={
                "run_id": "run-123",
                "call_seq": 1,
                "messages": [{"role": "user", "content": "answer"}],
                "max_output_tokens": 20,
            },
        )

    assert budget.committed_usd == Decimal("0.00036")


def test_invalid_normalized_upstream_content_becomes_uncertain() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="invalid\x01content",
            usage=TokenUsage(input_tokens=100, cached_input_tokens=0, output_tokens=5),
        )
    )
    gateway = _gateway(upstream=upstream, now=now)
    token = _issue_lease(gateway, now)

    with pytest.raises(UpstreamUncertain):
        gateway.query(
            token=token,
            source_ip="172.28.0.9",
            payload={
                "run_id": "run-123",
                "call_seq": 1,
                "messages": [{"role": "user", "content": "answer"}],
                "max_output_tokens": 20,
            },
        )


def test_manifest_is_bound_into_upstream_idempotency_key() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream_a = RecordingUpstream(
        UpstreamResponse(
            content="a",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        )
    )
    upstream_b = RecordingUpstream(
        UpstreamResponse(
            content="b",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        )
    )
    gateways = [
        GatewayService(
            upstream=upstream,
            budget=BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),)),
            clock=lambda: now,
            entropy=lambda: b"same entropy",
            input_token_upper_bound=lambda _messages: 100,
            max_request_bytes=4_096,
        )
        for upstream in (upstream_a, upstream_b)
    ]
    tokens = [
        gateway.issue_lease(
            run_id="run-123",
            source_ip="172.28.0.9",
            manifest_hash=manifest_hash,
            model="candidate-exact",
            reasoning_effort="high",
            max_calls=1,
            max_output_tokens=20,
            expires_at=now + timedelta(minutes=5),
        )
        for gateway, manifest_hash in zip(gateways, ("a" * 64, "b" * 64), strict=True)
    ]
    payload = {
        "run_id": "run-123",
        "call_seq": 1,
        "messages": [{"role": "user", "content": "same"}],
        "max_output_tokens": 10,
    }

    for gateway, token in zip(gateways, tokens, strict=True):
        gateway.query(token=token, source_ip="172.28.0.9", payload=payload)

    assert upstream_a.requests[0].idempotency_key != upstream_b.requests[0].idempotency_key


def test_call_and_output_caps_reject_without_upstream() -> None:
    now = datetime(2026, 7, 26, 12, tzinfo=UTC)
    upstream = RecordingUpstream(
        UpstreamResponse(
            content="first",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=5),
        )
    )
    gateway = GatewayService(
        upstream=upstream,
        budget=BudgetLedger(max_usd=Decimal("1"), pricing=(_pricing(),)),
        clock=lambda: now,
        entropy=lambda: b"caps lease",
        input_token_upper_bound=lambda _messages: 100,
        max_request_bytes=4_096,
    )
    token = gateway.issue_lease(
        run_id="run-123",
        source_ip="172.28.0.9",
        manifest_hash="a" * 64,
        model="candidate-exact",
        reasoning_effort="high",
        max_calls=1,
        max_output_tokens=10,
        expires_at=now + timedelta(minutes=5),
    )
    base = {
        "run_id": "run-123",
        "call_seq": 1,
        "messages": [{"role": "user", "content": "first"}],
        "max_output_tokens": 11,
    }

    with pytest.raises(SequenceRejected):
        gateway.query(token=token, source_ip="172.28.0.9", payload=base)

    within_cap = dict(base)
    within_cap["max_output_tokens"] = 10
    gateway.query(token=token, source_ip="172.28.0.9", payload=within_cap)
    second = dict(within_cap)
    second["call_seq"] = 2
    with pytest.raises(SequenceRejected):
        gateway.query(token=token, source_ip="172.28.0.9", payload=second)

    assert len(upstream.requests) == 1
