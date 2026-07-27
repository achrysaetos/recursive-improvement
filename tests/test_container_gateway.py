from __future__ import annotations

import hashlib
import hmac
import json
import os
import socket
import stat
import tempfile
import threading
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from rsi.budget import BudgetLedger, TokenUsage
from rsi.container_gateway import (
    _MAX_HTTP_REQUEST_BYTES,
    CredentialError,
    GatewayApplication,
    GatewayConfiguration,
    LeasePolicy,
    UsageReportError,
    UsageReportServer,
    _conservative_input_tokens,
    build_usage_report,
    export_usage_main,
    parse_credential_bundle,
    request_usage_report,
    send_credential,
)
from rsi.gateway import (
    GatewayMessage,
    GatewayService,
    LeaseRejected,
    RequestRejected,
    UpstreamRequest,
    UpstreamResponse,
)
from rsi.models import PricingSnapshot

USAGE_ATTESTATION_KEY = "f" * 64


@pytest.fixture
def short_socket_dir() -> Path:
    with tempfile.TemporaryDirectory(prefix="rsi-", dir="/private/tmp") as directory:
        yield Path(directory)


class FixedUpstream:
    def complete(self, request: UpstreamRequest) -> UpstreamResponse:
        assert request.model == "gpt-fixed"
        return UpstreamResponse(
            content='{"command":"pytest -q"}',
            usage=TokenUsage(
                input_tokens=10,
                cached_input_tokens=0,
                output_tokens=4,
            ),
        )


def _price() -> PricingSnapshot:
    return PricingSnapshot(
        model="gpt-fixed",
        effective_date=date(2026, 1, 1),
        source_url="https://example.test/pricing",
        input_usd_per_million=Decimal("1"),
        cached_input_usd_per_million=Decimal("0.1"),
        output_usd_per_million=Decimal("2"),
    )


def test_production_input_reservation_covers_the_enforced_request_byte_ceiling() -> None:
    short = (GatewayMessage(role="user", content="x"),)
    long = (GatewayMessage(role="user", content="x" * 10_000),)

    assert _conservative_input_tokens(short) == 262_400
    assert _conservative_input_tokens(long) == 262_400
    assert _conservative_input_tokens(short) > _MAX_HTTP_REQUEST_BYTES


def test_credential_bundle_requires_explicit_budget_and_frozen_prices() -> None:
    bundle = parse_credential_bundle(
        json.dumps(
            {
                "api_key": "sk-memory-only",
                "max_usd": "1.25",
                "pricing": _price().model_dump(mode="json"),
                "usage_attestation_key": USAGE_ATTESTATION_KEY,
            }
        )
    )

    assert bundle.api_key == "sk-memory-only"
    assert bundle.usage_attestation_key == USAGE_ATTESTATION_KEY
    assert bundle.max_usd == Decimal("1.25")
    assert bundle.pricing == (_price(),)


@pytest.mark.parametrize(
    "document",
    [
        "sk-bare-key",
        '{"api_key":"sk","pricing":[]}',
        '{"api_key":"sk","max_usd":"1","pricing":[],"default_budget":"1"}',
        '{"api_key":"sk","api_key":"second","max_usd":"1","pricing":[]}',
    ],
)
def test_credential_bundle_fails_closed_without_exact_schema(document: str) -> None:
    with pytest.raises(CredentialError):
        parse_credential_bundle(document)


def test_secret_sender_waits_for_gateway_socket_without_persisting_bundle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    price = _price().model_dump(mode="json")
    document = json.dumps(
        {
            "api_key": "sk-memory-only",
            "max_usd": "1",
            "pricing": price,
            "usage_attestation_key": USAGE_ATTESTATION_KEY,
        }
    )
    sent: list[bytes] = []

    class DelayedSocket:
        attempts = 0

        def connect(self, _path: str) -> None:
            self.attempts += 1
            if self.attempts == 1:
                raise FileNotFoundError

        def sendall(self, payload: bytes) -> None:
            sent.append(payload)

        def shutdown(self, _how: int) -> None:
            return

        def close(self) -> None:
            return

    client = DelayedSocket()
    monkeypatch.setattr(
        "rsi.container_gateway.socket.socket",
        lambda *_args, **_kwargs: client,
    )

    send_credential(Path("/run/rsi/gateway.sock"), document)

    assert client.attempts == 2
    assert json.loads(sent[0])["api_key"] == "sk-memory-only"


def test_gateway_application_enforces_fixed_source_and_per_call_cap() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    budget = BudgetLedger(max_usd=Decimal("1"), pricing=(_price(),))
    service = GatewayService(
        upstream=FixedUpstream(),
        budget=budget,
        clock=lambda: now,
        entropy=lambda: b"trusted-gateway-entropy",
        input_token_upper_bound=lambda messages: sum(
            len(message.content.encode("utf-8")) + 16 for message in messages
        ),
        max_request_bytes=32_768,
    )
    app = GatewayApplication(
        service=service,
        external_token="a" * 64,
        policy=LeasePolicy(
            run_id="run-001",
            manifest_hash="a" * 64,
            model="gpt-fixed",
            reasoning_effort="medium",
            max_calls=2,
            max_output_tokens=128,
            call_output_tokens=32,
            expires_at=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
            source_ip="172.30.0.4",
        ),
    )
    payload = {
        "run_id": "run-001",
        "call_seq": 1,
        "messages": [{"role": "user", "content": "fix it"}],
        "max_output_tokens": 32,
    }

    result = app.query(
        token="a" * 64,
        source_ip="172.30.0.4",
        payload=payload,
    )

    assert result == {
        "call_seq": 1,
        "content": '{"command":"pytest -q"}',
        "usage": {
            "input_tokens": 10,
            "cached_input_tokens": 0,
            "output_tokens": 4,
        },
    }
    with pytest.raises(LeaseRejected, match="source IP"):
        app.query(
            token="a" * 64,
            source_ip="172.30.0.5",
            payload={**payload, "call_seq": 2},
        )
    with pytest.raises(RequestRejected, match="per-call"):
        app.query(
            token="a" * 64,
            source_ip="172.30.0.4",
            payload={**payload, "call_seq": 2, "max_output_tokens": 33},
        )


def test_gateway_application_rejects_wrong_external_token_before_upstream() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    service = GatewayService(
        upstream=FixedUpstream(),
        budget=BudgetLedger(max_usd=Decimal("1"), pricing=(_price(),)),
        clock=lambda: now,
        entropy=lambda: b"trusted-gateway-entropy",
        input_token_upper_bound=lambda _messages: 10,
        max_request_bytes=32_768,
    )
    app = GatewayApplication(
        service=service,
        external_token="b" * 64,
        policy=LeasePolicy(
            run_id="run-001",
            manifest_hash="b" * 64,
            model="gpt-fixed",
            reasoning_effort="medium",
            max_calls=1,
            max_output_tokens=16,
            call_output_tokens=8,
            expires_at=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
            source_ip="172.30.0.4",
        ),
    )

    with pytest.raises(LeaseRejected, match="token"):
        app.query(
            token="c" * 64,
            source_ip="172.30.0.4",
            payload={
                "run_id": "run-001",
                "call_seq": 1,
                "messages": [{"role": "user", "content": "fix"}],
                "max_output_tokens": 8,
            },
        )


def test_gateway_configuration_requires_absolute_expiry_manifest_and_source_ip() -> None:
    environment = {
        "RSI_CALL_OUTPUT_TOKENS": "512",
        "RSI_CREDENTIAL_SOCKET": "/run/rsi/gateway.sock",
        "RSI_LEASE_EXPIRES_AT": "2026-01-01T00:05:00Z",
        "RSI_LEASE_SOURCE_IP": "172.30.0.4",
        "RSI_MANIFEST_HASH": "d" * 64,
        "RSI_MAX_CALLS": "2",
        "RSI_MAX_OUTPUT_TOKENS": "1024",
        "RSI_MODEL": "gpt-fixed",
        "RSI_REASONING_EFFORT": "medium",
        "RSI_RUN_ID": "run-001",
        "RSI_RUN_TOKEN": "e" * 64,
        "RSI_UPSTREAM_BASE_URL": "https://api.openai.com/v1",
    }

    configuration = GatewayConfiguration.from_environment(environment)

    assert configuration.lease_expires_at == datetime(
        2026,
        1,
        1,
        0,
        5,
        tzinfo=UTC,
    )
    assert configuration.lease_source_ip == "172.30.0.4"
    assert configuration.manifest_hash == "d" * 64
    assert configuration.call_output_tokens == 512

    incomplete = dict(environment)
    incomplete.pop("RSI_LEASE_EXPIRES_AT")
    with pytest.raises(KeyError):
        GatewayConfiguration.from_environment(incomplete)


def test_usage_report_contains_only_canonical_accounting_fields() -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_price(),))
    ledger.reserve(
        call_id="call-settled",
        model="gpt-fixed",
        max_input_tokens=100,
        max_output_tokens=50,
    )
    ledger.settle(
        call_id="call-settled",
        usage=TokenUsage(
            input_tokens=80,
            cached_input_tokens=20,
            output_tokens=10,
        ),
    )
    ledger.reserve(
        call_id="call-uncertain",
        model="gpt-fixed",
        max_input_tokens=40,
        max_output_tokens=20,
    )
    ledger.mark_uncertain(call_id="call-uncertain")

    document = build_usage_report(
        ledger,
        attestation_key=USAGE_ATTESTATION_KEY,
    )
    payload = json.loads(document)
    body = {
        "calls": payload["calls"],
        "terminal_call_count": 2,
        "version": 2,
    }
    expected_attestation = hmac.new(
        bytes.fromhex(USAGE_ATTESTATION_KEY),
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode(),
        hashlib.sha256,
    ).hexdigest()

    assert payload == {**body, "attestation": expected_attestation}
    assert b"api_key" not in document
    assert b"usage_attestation_key" not in document
    assert b"messages" not in document


def test_usage_report_terminalizes_an_inflight_reservation_as_uncertain() -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_price(),))
    ledger.reserve(
        call_id="call-inflight",
        model="gpt-fixed",
        max_input_tokens=100,
        max_output_tokens=50,
    )

    payload = json.loads(build_usage_report(ledger, attestation_key=USAGE_ATTESTATION_KEY))

    assert payload["calls"] == [
        {
            "actual_usd": None,
            "call_id": "call-inflight",
            "max_input_tokens": 100,
            "max_output_tokens": 50,
            "model": "gpt-fixed",
            "reserved_usd": "0.0002",
            "status": "uncertain",
            "usage": None,
        }
    ]


def test_usage_report_socket_is_mode_0600_and_serves_exactly_once(
    short_socket_dir: Path,
) -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_price(),))
    ledger.reserve(
        call_id="call-001",
        model="gpt-fixed",
        max_input_tokens=10,
        max_output_tokens=5,
    )
    socket_path = short_socket_dir / "run" / "usage.sock"

    with UsageReportServer(
        socket_path=socket_path,
        ledger=ledger,
        attestation_key=USAGE_ATTESTATION_KEY,
    ) as server:
        server.start()
        assert stat.S_IMODE(socket_path.lstat().st_mode) == 0o600
        report = request_usage_report(socket_path)
        server.wait(timeout_seconds=2)

    report_payload = json.loads(report)
    assert report_payload["calls"] == [
        {
            "actual_usd": None,
            "call_id": "call-001",
            "max_input_tokens": 10,
            "max_output_tokens": 5,
            "model": "gpt-fixed",
            "reserved_usd": "0.00002",
            "status": "uncertain",
            "usage": None,
        }
    ]
    assert report_payload["terminal_call_count"] == 1
    assert report_payload["version"] == 2
    assert len(report_payload["attestation"]) == 64
    assert not socket_path.exists()
    with pytest.raises(OSError):
        request_usage_report(socket_path, timeout_seconds=0.05)


def test_usage_report_socket_rejects_malformed_request_without_export(
    short_socket_dir: Path,
) -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_price(),))
    ledger.reserve(
        call_id="call-001",
        model="gpt-fixed",
        max_input_tokens=10,
        max_output_tokens=5,
    )
    socket_path = short_socket_dir / "run" / "usage.sock"

    with UsageReportServer(
        socket_path=socket_path,
        ledger=ledger,
        attestation_key=USAGE_ATTESTATION_KEY,
    ) as server:
        server.start()
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.connect(str(socket_path))
            client.sendall(b'{"op":"export-usage","version":2}\n')
            client.shutdown(socket.SHUT_WR)
            assert client.recv(1024) == b""
        finally:
            client.close()
        with pytest.raises(UsageReportError, match="request"):
            server.wait(timeout_seconds=2)

    assert not socket_path.exists()


def test_usage_report_socket_rejects_existing_file_and_symlink(tmp_path: Path) -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_price(),))
    duplicate_path = tmp_path / "duplicate.sock"
    duplicate_path.write_text("do not replace", encoding="utf-8")

    with pytest.raises(UsageReportError, match="already exists"):
        UsageReportServer(
            socket_path=duplicate_path,
            ledger=ledger,
            attestation_key=USAGE_ATTESTATION_KEY,
        )
    assert duplicate_path.read_text(encoding="utf-8") == "do not replace"

    target = tmp_path / "target"
    target.write_text("do not follow", encoding="utf-8")
    symlink_path = tmp_path / "usage.sock"
    symlink_path.symlink_to(target)
    with pytest.raises(UsageReportError, match="already exists"):
        UsageReportServer(
            socket_path=symlink_path,
            ledger=ledger,
            attestation_key=USAGE_ATTESTATION_KEY,
        )
    assert symlink_path.is_symlink()


def test_usage_report_client_rejects_oversized_response(
    short_socket_dir: Path,
) -> None:
    socket_path = short_socket_dir / "oversized.sock"
    ready = threading.Event()

    def serve_oversized_response() -> None:
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(str(socket_path))
            server.listen(1)
            ready.set()
            connection, _ = server.accept()
            with connection:
                while connection.recv(4096):
                    pass
                connection.sendall(b"x" * 1_048_577)
        finally:
            server.close()
            socket_path.unlink(missing_ok=True)

    thread = threading.Thread(target=serve_oversized_response, daemon=True)
    thread.start()
    assert ready.wait(timeout=2)

    with pytest.raises(UsageReportError, match="size limit"):
        request_usage_report(socket_path)
    thread.join(timeout=2)
    assert not thread.is_alive()


def test_export_usage_main_writes_one_validated_canonical_line(
    short_socket_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ledger = BudgetLedger(max_usd=Decimal("1"), pricing=(_price(),))
    socket_path = short_socket_dir / "usage.sock"

    with UsageReportServer(
        socket_path=socket_path,
        ledger=ledger,
        attestation_key=USAGE_ATTESTATION_KEY,
    ) as server:
        server.start()
        exit_code = export_usage_main(["--socket", os.fspath(socket_path)])
        server.wait(timeout_seconds=2)

    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["calls"] == []
    assert payload["terminal_call_count"] == 0
    assert payload["version"] == 2
    assert len(payload["attestation"]) == 64
    assert captured.err == ""
