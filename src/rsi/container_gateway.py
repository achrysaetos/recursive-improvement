"""Trusted gateway-sidecar bootstrap, credential channel, and narrow HTTP API."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import os
import socket
import stat
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread, current_thread
from types import TracebackType
from typing import Self, cast

from rsi.budget import (
    CANDIDATE_INPUT_TOKEN_CEILING,
    CANDIDATE_MAX_REQUEST_BYTES,
    BudgetEntry,
    BudgetExhausted,
    BudgetLedger,
)
from rsi.gateway import (
    GatewayRejected,
    GatewayService,
    LeaseRejected,
    ReasoningEffort,
    RequestRejected,
    UpstreamUncertain,
)
from rsi.models import PricingSnapshot
from rsi.openai_upstream import OpenAIResponsesUpstream

_MAX_CREDENTIAL_BYTES = 65_536
_MAX_HTTP_REQUEST_BYTES = CANDIDATE_MAX_REQUEST_BYTES
_MAX_USAGE_REQUEST_BYTES = 1_024
_MAX_USAGE_REPORT_BYTES = 1_048_576
_FIXED_UPSTREAM = "https://api.openai.com/v1"
_USAGE_REQUEST = b'{"op":"export-usage","version":1}\n'
DEFAULT_USAGE_SOCKET = Path("/run/rsi/usage.sock")


class CredentialError(ValueError):
    """The ephemeral credential/budget bundle is incomplete or malformed."""


class UsageReportError(RuntimeError):
    """The trusted one-shot usage-report channel rejected or lost its report."""


@dataclass(frozen=True, slots=True)
class GatewayCredential:
    api_key: str
    usage_attestation_key: str
    max_usd: Decimal
    pricing: tuple[PricingSnapshot, ...]


@dataclass(frozen=True, slots=True)
class LeasePolicy:
    run_id: str
    manifest_hash: str
    model: str
    reasoning_effort: ReasoningEffort
    max_calls: int
    max_output_tokens: int
    call_output_tokens: int
    expires_at: datetime
    source_ip: str

    def __post_init__(self) -> None:
        if not self.run_id or not self.model:
            raise ValueError("lease run and model must not be empty")
        if len(self.manifest_hash) != 64 or any(
            character not in "0123456789abcdef" for character in self.manifest_hash
        ):
            raise ValueError("manifest_hash must be a lowercase SHA-256 digest")
        if self.reasoning_effort not in {"minimal", "low", "medium", "high", "xhigh"}:
            raise ValueError("reasoning effort is unsupported")
        if self.max_calls <= 0 or self.max_output_tokens <= 0 or self.call_output_tokens <= 0:
            raise ValueError("lease limits must be positive")
        if self.call_output_tokens > self.max_output_tokens:
            raise ValueError("per-call output cap exceeds lease output cap")
        if self.expires_at.tzinfo is None:
            raise ValueError("lease expiry must be timezone-aware")
        try:
            parsed_ip = ipaddress.ip_address(self.source_ip)
        except ValueError as error:
            raise ValueError("lease source IP is invalid") from error
        if parsed_ip.version != 4 or str(parsed_ip) != self.source_ip:
            raise ValueError("lease source IP must be canonical IPv4")


class GatewayApplication:
    """Map one externally provisioned token onto a source-bound service lease."""

    def __init__(
        self,
        *,
        service: GatewayService,
        external_token: str,
        policy: LeasePolicy,
    ) -> None:
        if len(external_token) != 64 or any(
            character not in "0123456789abcdef" for character in external_token
        ):
            raise ValueError("external run token must be a lowercase 64-hex value")
        self._service = service
        self._external_token = external_token
        self._policy = policy
        self._internal_token = self._service.issue_lease(
            run_id=self._policy.run_id,
            source_ip=self._policy.source_ip,
            manifest_hash=self._policy.manifest_hash,
            model=self._policy.model,
            reasoning_effort=self._policy.reasoning_effort,
            max_calls=self._policy.max_calls,
            max_output_tokens=self._policy.max_output_tokens,
            expires_at=self._policy.expires_at,
        )

    def query(
        self,
        *,
        token: str,
        source_ip: str,
        payload: Mapping[str, object],
    ) -> dict[str, object]:
        if not hmac.compare_digest(token, self._external_token):
            raise LeaseRejected("invalid lease token")
        requested_output = payload.get("max_output_tokens")
        if type(requested_output) is not int or requested_output > self._policy.call_output_tokens:
            raise RequestRejected("per-call output-token cap exceeded")
        response = self._service.query(
            token=self._internal_token,
            source_ip=source_ip,
            payload=payload,
        )
        return response.to_payload()


def parse_credential_bundle(document: str) -> GatewayCredential:
    """Parse the one-shot secret without permitting an implicit spend default."""

    if len(document.encode("utf-8")) > _MAX_CREDENTIAL_BYTES:
        raise CredentialError("credential bundle exceeds its size limit")
    try:
        value = json.loads(
            document,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, UnicodeError, ValueError) as error:
        raise CredentialError("credential bundle is not strict JSON") from error
    fields = {"api_key", "max_usd", "pricing", "usage_attestation_key"}
    if not isinstance(value, dict) or set(value) != fields:
        raise CredentialError("credential fields do not match the fixed contract")
    api_key = value["api_key"]
    if (
        not isinstance(api_key, str)
        or not api_key
        or any(character in api_key for character in "\x00\r\n")
    ):
        raise CredentialError("api_key is invalid")
    usage_attestation_key = value["usage_attestation_key"]
    if (
        not isinstance(usage_attestation_key, str)
        or len(usage_attestation_key) != 64
        or any(character not in "0123456789abcdef" for character in usage_attestation_key)
    ):
        raise CredentialError("usage_attestation_key must be lowercase 64-hex")
    try:
        max_usd = Decimal(str(value["max_usd"]))
    except (InvalidOperation, ValueError) as error:
        raise CredentialError("max_usd must be a decimal") from error
    if not max_usd.is_finite() or max_usd <= 0:
        raise CredentialError("max_usd must be positive and finite")
    raw_pricing = value["pricing"]
    try:
        pricing = (
            PricingSnapshot.model_validate_json(
                json.dumps(raw_pricing, sort_keys=True, separators=(",", ":"))
            ),
        )
    except Exception as error:
        raise CredentialError("pricing must be one frozen model snapshot") from error
    return GatewayCredential(
        api_key=api_key,
        usage_attestation_key=usage_attestation_key,
        max_usd=max_usd,
        pricing=pricing,
    )


def receive_credential(socket_path: Path) -> GatewayCredential:
    """Receive exactly one credential bundle over a rootless Unix socket."""

    if socket_path.exists() or socket_path.is_symlink():
        raise CredentialError("credential socket path must not already exist")
    socket_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(socket_path))
        socket_path.chmod(0o600)
        server.listen(1)
        connection, _ = server.accept()
        with connection:
            chunks: list[bytes] = []
            size = 0
            while True:
                chunk = connection.recv(min(8192, _MAX_CREDENTIAL_BYTES + 1 - size))
                if not chunk:
                    break
                chunks.append(chunk)
                size += len(chunk)
                if size > _MAX_CREDENTIAL_BYTES:
                    raise CredentialError("credential bundle exceeds its size limit")
        try:
            document = b"".join(chunks).decode("utf-8")
        except UnicodeDecodeError as error:
            raise CredentialError("credential bundle is not UTF-8") from error
        return parse_credential_bundle(document)
    finally:
        server.close()
        socket_path.unlink(missing_ok=True)


def send_credential(socket_path: Path, document: str) -> None:
    """Validate and deliver a one-shot secret to the waiting gateway process."""

    credential = parse_credential_bundle(document)
    canonical = json.dumps(
        {
            "api_key": credential.api_key,
            "max_usd": str(credential.max_usd),
            "pricing": credential.pricing[0].model_dump(mode="json"),
            "usage_attestation_key": credential.usage_attestation_key,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        deadline = time.monotonic() + 10.0
        while True:
            try:
                client.connect(str(socket_path))
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        client.sendall(canonical)
        client.shutdown(socket.SHUT_WR)
    finally:
        client.close()


def load_secret_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rsi-load-secret")
    parser.add_argument("--socket", type=Path, required=True)
    arguments = parser.parse_args(argv)
    document = sys.stdin.read(_MAX_CREDENTIAL_BYTES + 1)
    try:
        send_credential(arguments.socket, document)
    except (CredentialError, OSError) as error:
        sys.stderr.write(f"credential delivery failed: {error}\n")
        return 2
    return 0


def build_usage_report(
    ledger: BudgetLedger,
    *,
    attestation_key: str,
) -> bytes:
    """Take one atomic ledger snapshot and render its credential-free report."""

    if len(attestation_key) != 64 or any(
        character not in "0123456789abcdef" for character in attestation_key
    ):
        raise UsageReportError("usage attestation key is invalid")
    snapshot = ledger.entries()
    calls = [_usage_entry_payload(entry) for entry in snapshot]
    body: dict[str, object] = {
        "calls": calls,
        "terminal_call_count": len(calls),
        "version": 2,
    }
    canonical_body = json.dumps(
        body,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    attestation = hmac.new(
        bytes.fromhex(attestation_key),
        canonical_body,
        hashlib.sha256,
    ).hexdigest()
    document = _canonical_json({**body, "attestation": attestation})
    if len(document) > _MAX_USAGE_REPORT_BYTES:
        raise UsageReportError("usage report exceeds its size limit")
    return document


class UsageReportServer:
    """Rootless one-shot Unix-socket exporter for a gateway's in-memory ledger."""

    def __init__(
        self,
        *,
        socket_path: Path,
        ledger: BudgetLedger,
        attestation_key: str,
    ) -> None:
        self._socket_path = socket_path
        self._ledger = ledger
        self._attestation_key = attestation_key
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.settimeout(0.1)
        self._bound_identity: tuple[int, int] | None = None
        self._thread: Thread | None = None
        self._stop = Event()
        self._done = Event()
        self._state_lock = Lock()
        self._error: UsageReportError | None = None
        self._closed = False
        try:
            self._bind()
        except Exception:
            self._server.close()
            self._unlink_own_socket()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        _exception_type: type[BaseException] | None,
        _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()

    def start(self) -> None:
        """Start accepting the sole export request."""

        with self._state_lock:
            if self._closed:
                raise UsageReportError("usage report server is closed")
            if self._thread is not None:
                raise UsageReportError("usage report server was already started")
            self._thread = Thread(
                target=self._serve_once,
                name="rsi-usage-report",
                daemon=True,
            )
            self._thread.start()

    def wait(self, *, timeout_seconds: float) -> None:
        """Wait for the one-shot exchange and surface its fail-closed result."""

        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if not self._done.wait(timeout_seconds):
            raise UsageReportError("usage report exchange timed out")
        with self._state_lock:
            error = self._error
        if error is not None:
            raise error

    def close(self) -> None:
        """Stop accepting and remove only the socket inode this server created."""

        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        self._stop.set()
        self._server.close()
        if thread is not None and thread is not current_thread():
            thread.join(timeout=1)
        self._unlink_own_socket()

    def _bind(self) -> None:
        if not self._socket_path.is_absolute():
            raise UsageReportError("usage report socket path must be absolute")
        _prepare_private_parent(self._socket_path.parent)
        try:
            os.lstat(self._socket_path)
        except FileNotFoundError:
            pass
        else:
            raise UsageReportError("usage report socket path already exists")
        try:
            self._server.bind(os.fspath(self._socket_path))
            bound = os.lstat(self._socket_path)
            self._bound_identity = (bound.st_dev, bound.st_ino)
            self._socket_path.chmod(0o600)
            self._server.listen(1)
        except OSError as error:
            raise UsageReportError("could not create the usage report socket") from error

    def _serve_once(self) -> None:
        try:
            connection = self._accept()
            if connection is None:
                return
            with connection:
                connection.settimeout(5)
                request = _receive_bounded(
                    connection,
                    limit=_MAX_USAGE_REQUEST_BYTES,
                    label="usage report request",
                )
                if request != _USAGE_REQUEST:
                    raise UsageReportError("usage report request was rejected")
                document = build_usage_report(
                    self._ledger,
                    attestation_key=self._attestation_key,
                )
                connection.sendall(document)
        except UsageReportError as error:
            with self._state_lock:
                self._error = error
        except (OSError, UnicodeError, ValueError) as error:
            with self._state_lock:
                self._error = UsageReportError("usage report exchange failed")
            _ = error
        finally:
            self._server.close()
            self._unlink_own_socket()
            self._done.set()

    def _accept(self) -> socket.socket | None:
        while not self._stop.is_set():
            try:
                connection, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                if self._stop.is_set():
                    return None
                raise
            return connection
        return None

    def _unlink_own_socket(self) -> None:
        identity = self._bound_identity
        if identity is None:
            return
        try:
            current = os.lstat(self._socket_path)
        except FileNotFoundError:
            return
        if (current.st_dev, current.st_ino) == identity and stat.S_ISSOCK(current.st_mode):
            self._socket_path.unlink()


def request_usage_report(
    socket_path: Path,
    *,
    timeout_seconds: float = 10,
) -> bytes:
    """Request, bound-read, and strictly validate the one-shot usage report."""

    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(timeout_seconds)
    try:
        client.connect(os.fspath(socket_path))
        client.sendall(_USAGE_REQUEST)
        client.shutdown(socket.SHUT_WR)
        document = _receive_bounded(
            client,
            limit=_MAX_USAGE_REPORT_BYTES,
            label="usage report",
        )
    finally:
        client.close()
    _validate_usage_report(document)
    return document


def export_usage_main(argv: Sequence[str] | None = None) -> int:
    """Fixed docker-exec client: write one validated report and nothing else."""

    parser = argparse.ArgumentParser(prog="rsi-export-usage")
    parser.add_argument("--socket", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        report = request_usage_report(arguments.socket)
    except (OSError, UsageReportError, ValueError) as error:
        sys.stderr.write(f"usage export failed: {error}\n")
        return 2
    sys.stdout.write(report.decode("utf-8"))
    return 0


def serve_http(
    *,
    application: GatewayApplication,
    host: str = "0.0.0.0",
    port: int = 8080,
) -> None:
    """Serve only POST /query; the container runtime supplies network isolation."""

    handler = _handler_type(application)
    server = ThreadingHTTPServer((host, port), handler)
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rsi-gateway")
    parser.parse_args(argv)
    try:
        configuration = GatewayConfiguration.from_environment(os.environ)
        credential = receive_credential(configuration.credential_socket)
        if configuration.model not in {snapshot.model for snapshot in credential.pricing}:
            raise CredentialError("frozen pricing does not include the configured model")
        with OpenAIResponsesUpstream(
            api_key=credential.api_key,
            timeout_seconds=90,
        ) as upstream:
            ledger = BudgetLedger(
                max_usd=credential.max_usd,
                pricing=credential.pricing,
            )
            service = GatewayService(
                upstream=upstream,
                budget=ledger,
                clock=lambda: datetime.now(UTC),
                entropy=lambda: os.urandom(32),
                input_token_upper_bound=_conservative_input_tokens,
                max_request_bytes=_MAX_HTTP_REQUEST_BYTES,
            )
            policy = LeasePolicy(
                run_id=configuration.run_id,
                manifest_hash=configuration.manifest_hash,
                model=configuration.model,
                reasoning_effort=configuration.reasoning_effort,
                max_calls=configuration.max_calls,
                max_output_tokens=configuration.max_output_tokens,
                call_output_tokens=configuration.call_output_tokens,
                expires_at=configuration.lease_expires_at,
                source_ip=configuration.lease_source_ip,
            )
            application = GatewayApplication(
                service=service,
                external_token=configuration.run_token,
                policy=policy,
            )
            with UsageReportServer(
                socket_path=DEFAULT_USAGE_SOCKET,
                ledger=ledger,
                attestation_key=credential.usage_attestation_key,
            ) as usage_server:
                usage_server.start()
                serve_http(application=application)
    except (CredentialError, KeyError, OSError, UsageReportError, ValueError) as error:
        sys.stderr.write(f"gateway startup rejected: {error}\n")
        return 2
    return 0


@dataclass(frozen=True, slots=True)
class GatewayConfiguration:
    credential_socket: Path
    run_id: str
    run_token: str
    model: str
    reasoning_effort: ReasoningEffort
    max_calls: int
    max_output_tokens: int
    manifest_hash: str
    lease_expires_at: datetime
    lease_source_ip: str
    call_output_tokens: int

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str],
    ) -> GatewayConfiguration:
        if environment.get("RSI_UPSTREAM_BASE_URL") != _FIXED_UPSTREAM:
            raise ValueError("upstream base URL is not the fixed OpenAI endpoint")
        effort = environment["RSI_REASONING_EFFORT"]
        if effort not in {"minimal", "low", "medium", "high", "xhigh"}:
            raise ValueError("reasoning effort is unsupported")
        max_calls = _positive_int(environment["RSI_MAX_CALLS"], "RSI_MAX_CALLS")
        max_output = _positive_int(
            environment["RSI_MAX_OUTPUT_TOKENS"],
            "RSI_MAX_OUTPUT_TOKENS",
        )
        call_output = _positive_int(
            environment["RSI_CALL_OUTPUT_TOKENS"],
            "RSI_CALL_OUTPUT_TOKENS",
        )
        if call_output > max_output:
            raise ValueError("per-call output cap exceeds the lease output cap")
        manifest_hash = environment["RSI_MANIFEST_HASH"]
        if len(manifest_hash) != 64 or any(
            character not in "0123456789abcdef" for character in manifest_hash
        ):
            raise ValueError("manifest hash must be lowercase 64-hex")
        run_token = environment["RSI_RUN_TOKEN"]
        if len(run_token) != 64 or any(
            character not in "0123456789abcdef" for character in run_token
        ):
            raise ValueError("run token must be lowercase 64-hex")
        try:
            lease_expiry = datetime.strptime(
                environment["RSI_LEASE_EXPIRES_AT"],
                "%Y-%m-%dT%H:%M:%SZ",
            ).replace(tzinfo=UTC)
        except ValueError as error:
            raise ValueError("lease expiry must be canonical UTC seconds ending Z") from error
        source_ip = environment["RSI_LEASE_SOURCE_IP"]
        try:
            parsed_ip = ipaddress.ip_address(source_ip)
        except ValueError as error:
            raise ValueError("lease source IP is invalid") from error
        if parsed_ip.version != 4 or str(parsed_ip) != source_ip:
            raise ValueError("lease source IP must be canonical IPv4")
        credential_socket = Path(environment["RSI_CREDENTIAL_SOCKET"])
        if not credential_socket.is_absolute():
            raise ValueError("credential socket path must be absolute")
        run_id = environment["RSI_RUN_ID"]
        model = environment["RSI_MODEL"]
        if not run_id or not model:
            raise ValueError("run ID and model must not be empty")
        return cls(
            credential_socket=credential_socket,
            run_id=run_id,
            run_token=run_token,
            model=model,
            reasoning_effort=cast(ReasoningEffort, effort),
            max_calls=max_calls,
            max_output_tokens=max_output,
            manifest_hash=manifest_hash,
            lease_expires_at=lease_expiry,
            lease_source_ip=source_ip,
            call_output_tokens=call_output,
        )


def _handler_type(application: GatewayApplication) -> type[BaseHTTPRequestHandler]:
    class QueryHandler(BaseHTTPRequestHandler):
        server_version = "rsi-gateway"
        sys_version = ""

        def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
            if self.path != "/query":
                self._write_error(HTTPStatus.NOT_FOUND, "not-found")
                return
            if self.headers.get("Content-Type") != "application/json":
                self._write_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "content-type")
                return
            authorization = self.headers.get("Authorization", "")
            if not authorization.startswith("Bearer "):
                self._write_error(HTTPStatus.UNAUTHORIZED, "authentication")
                return
            raw_length = self.headers.get("Content-Length")
            try:
                length = int(raw_length or "")
            except ValueError:
                self._write_error(HTTPStatus.LENGTH_REQUIRED, "content-length")
                return
            if length <= 0 or length > _MAX_HTTP_REQUEST_BYTES:
                self._write_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request-size")
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(
                    raw,
                    object_pairs_hook=_unique_object,
                    parse_constant=_reject_constant,
                )
                if not isinstance(payload, dict):
                    raise ValueError("request must be an object")
                result = application.query(
                    token=authorization.removeprefix("Bearer "),
                    source_ip=self.client_address[0],
                    payload=cast(dict[str, object], payload),
                )
            except LeaseRejected as error:
                self._write_error(HTTPStatus.UNAUTHORIZED, str(error))
                return
            except BudgetExhausted as error:
                self._write_error(HTTPStatus.PAYMENT_REQUIRED, str(error))
                return
            except UpstreamUncertain as error:
                self._write_error(HTTPStatus.BAD_GATEWAY, str(error))
                return
            except (GatewayRejected, UnicodeError, ValueError) as error:
                self._write_error(HTTPStatus.BAD_REQUEST, str(error))
                return
            self._write_json(HTTPStatus.OK, result)

        def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
            self._write_error(HTTPStatus.METHOD_NOT_ALLOWED, "method")

        def log_message(self, _format: str, *_arguments: object) -> None:
            return

        def _write_error(self, status: HTTPStatus, code: str) -> None:
            self._write_json(status, {"error": code})

        def _write_json(
            self,
            status: HTTPStatus,
            payload: Mapping[str, object],
        ) -> None:
            document = json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(document)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(document)

    return QueryHandler


def _conservative_input_tokens(messages: tuple[object, ...]) -> int:
    for value in messages:
        content = getattr(value, "content", "")
        if not isinstance(content, str):
            raise TypeError("gateway message content must be text")
    return CANDIDATE_INPUT_TOKEN_CEILING


def _positive_int(value: str, name: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if parsed <= 0:
        raise ValueError(f"{name} must be positive")
    return parsed


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON number: {value}")


def _usage_entry_payload(entry: BudgetEntry) -> dict[str, object]:
    reservation = entry.reservation
    status = "uncertain" if entry.status == "reserved" else entry.status
    usage: dict[str, int] | None = None
    if entry.usage is not None:
        usage = {
            "cached_input_tokens": entry.usage.cached_input_tokens,
            "input_tokens": entry.usage.input_tokens,
            "output_tokens": entry.usage.output_tokens,
        }
    return {
        "actual_usd": str(entry.actual_usd) if entry.actual_usd is not None else None,
        "call_id": reservation.call_id,
        "max_input_tokens": reservation.max_input_tokens,
        "max_output_tokens": reservation.max_output_tokens,
        "model": reservation.model,
        "reserved_usd": str(reservation.reserved_usd),
        "status": status,
        "usage": usage,
    }


def _canonical_json(value: Mapping[str, object]) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _prepare_private_parent(parent: Path) -> None:
    try:
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        parent_stat = os.lstat(parent)
    except OSError as error:
        raise UsageReportError("usage report socket directory is unavailable") from error
    if stat.S_ISLNK(parent_stat.st_mode) or not stat.S_ISDIR(parent_stat.st_mode):
        raise UsageReportError("usage report socket directory is unsafe")
    if parent_stat.st_uid != os.geteuid():
        raise UsageReportError("usage report socket directory has the wrong owner")
    if stat.S_IMODE(parent_stat.st_mode) & 0o077:
        raise UsageReportError("usage report socket directory is not private")


def _receive_bounded(
    connection: socket.socket,
    *,
    limit: int,
    label: str,
) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while True:
        chunk = connection.recv(min(8192, limit + 1 - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
        if size > limit:
            raise UsageReportError(f"{label} exceeds its size limit")
    return b"".join(chunks)


def _validate_usage_report(document: bytes) -> None:
    if not document or len(document) > _MAX_USAGE_REPORT_BYTES:
        raise UsageReportError("usage report exceeds its size limit")
    if not document.endswith(b"\n") or document.endswith(b"\n\n"):
        raise UsageReportError("usage report is not one canonical JSON line")
    try:
        value = json.loads(
            document,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, UnicodeError, ValueError) as error:
        raise UsageReportError("usage report is not strict JSON") from error
    fields = {"attestation", "calls", "terminal_call_count", "version"}
    if not isinstance(value, dict) or set(value) != fields:
        raise UsageReportError("usage report fields do not match the contract")
    if value["version"] != 2 or type(value["version"]) is not int:
        raise UsageReportError("usage report version is unsupported")
    calls = value["calls"]
    if not isinstance(calls, list):
        raise UsageReportError("usage report calls must be an array")
    terminal_call_count = value["terminal_call_count"]
    if (
        type(terminal_call_count) is not int
        or terminal_call_count < 0
        or terminal_call_count != len(calls)
    ):
        raise UsageReportError("usage report terminal call count is invalid")
    attestation = value["attestation"]
    if (
        not isinstance(attestation, str)
        or len(attestation) != 64
        or any(character not in "0123456789abcdef" for character in attestation)
    ):
        raise UsageReportError("usage report attestation is invalid")
    previous_call_id: str | None = None
    for raw_entry in calls:
        call_id = _validate_usage_entry(raw_entry)
        if previous_call_id is not None and call_id <= previous_call_id:
            raise UsageReportError("usage report calls are not uniquely sorted")
        previous_call_id = call_id
    if _canonical_json(cast(dict[str, object], value)) != document:
        raise UsageReportError("usage report is not canonical JSON")


def _validate_usage_entry(value: object) -> str:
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
        raise UsageReportError("usage report call fields do not match the contract")
    call_id = value["call_id"]
    model = value["model"]
    if not _safe_nonempty_text(call_id) or not _safe_nonempty_text(model):
        raise UsageReportError("usage report call identity is invalid")
    for name in ("max_input_tokens", "max_output_tokens"):
        count = value[name]
        if type(count) is not int or count < 0:
            raise UsageReportError("usage report reservation bounds are invalid")
    _validate_decimal_text(value["reserved_usd"], "reserved cost")
    status = value["status"]
    usage = value["usage"]
    actual_usd = value["actual_usd"]
    if status == "settled":
        _validate_decimal_text(actual_usd, "actual cost")
        _validate_usage_counts(usage)
    elif status in {"reserved", "uncertain"}:
        if actual_usd is not None or usage is not None:
            raise UsageReportError("unsettled usage report call has exact usage")
    else:
        raise UsageReportError("usage report call status is invalid")
    return cast(str, call_id)


def _validate_usage_counts(value: object) -> None:
    fields = {"cached_input_tokens", "input_tokens", "output_tokens"}
    if not isinstance(value, dict) or set(value) != fields:
        raise UsageReportError("usage report token fields do not match the contract")
    counts = tuple(value[name] for name in sorted(fields))
    if any(type(count) is not int or count < 0 for count in counts):
        raise UsageReportError("usage report token counts are invalid")
    if value["cached_input_tokens"] > value["input_tokens"]:
        raise UsageReportError("usage report cached tokens exceed input tokens")


def _validate_decimal_text(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise UsageReportError(f"usage report {label} is not decimal text")
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise UsageReportError(f"usage report {label} is invalid") from error
    if not parsed.is_finite() or parsed < 0 or str(parsed) != value:
        raise UsageReportError(f"usage report {label} is not canonical")


def _safe_nonempty_text(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and not any(character in value for character in "\x00\r\n")
    )


if __name__ == "__main__":  # pragma: no cover - console-script path
    raise SystemExit(main())
