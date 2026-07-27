"""Durable, transactionally reserved experiment budget accounting."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Literal, cast

from rsi.budget import (
    BudgetConflict,
    BudgetEntry,
    BudgetExhausted,
    BudgetReservation,
    TokenUsage,
)
from rsi.database import Database
from rsi.models import ExperimentSpec, PricingSnapshot


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class _Context:
    max_usd: Decimal
    pricing: dict[str, PricingSnapshot]


@dataclass(frozen=True, slots=True)
class ReportedCall:
    """One credential-free call record exported by a discarded gateway."""

    call_id: str
    model: str
    max_input_tokens: int
    max_output_tokens: int
    status: Literal["settled", "uncertain"]
    reported_reserved_usd: Decimal
    reported_actual_usd: Decimal | None
    usage: TokenUsage | None = None

    def __post_init__(self) -> None:
        if not self.call_id or not self.model:
            raise ValueError("reported call identity and model must not be empty")
        if type(self.max_input_tokens) is not int or type(self.max_output_tokens) is not int:
            raise TypeError("reported call limits must be strict integers")
        if self.max_input_tokens < 0 or self.max_output_tokens < 0:
            raise ValueError("reported call limits must be non-negative")
        if (
            not isinstance(self.reported_reserved_usd, Decimal)
            or not self.reported_reserved_usd.is_finite()
            or self.reported_reserved_usd < 0
        ):
            raise ValueError("reported reservation cost must be a non-negative decimal")
        if self.status == "settled" and self.usage is None:
            raise ValueError("settled reported call requires exact usage")
        if self.status == "uncertain" and self.usage is not None:
            raise ValueError("uncertain reported call cannot claim exact usage")
        if self.status == "settled":
            if (
                not isinstance(self.reported_actual_usd, Decimal)
                or not self.reported_actual_usd.is_finite()
                or self.reported_actual_usd < 0
            ):
                raise ValueError("settled reported call requires a non-negative actual cost")
        elif self.reported_actual_usd is not None:
            raise ValueError("uncertain reported call cannot claim an actual cost")


class SqliteBudgetLedger:
    """A fail-closed ``BudgetPort`` backed by SQLite ``BEGIN IMMEDIATE`` writes.

    The maximum spend and prices are read from the experiment's canonical,
    hash-verified manifest. Reservations from every phase share the same
    experiment-wide ceiling.
    """

    def __init__(
        self,
        *,
        database: Database,
        experiment_id: int,
        phase: str,
        provider: str,
        organism_id: int | None = None,
    ) -> None:
        if type(experiment_id) is not int or experiment_id <= 0:
            raise ValueError("experiment_id must be a positive strict integer")
        if organism_id is not None and (type(organism_id) is not int or organism_id <= 0):
            raise ValueError("organism_id must be a positive strict integer")
        if not phase.strip() or not provider.strip():
            raise ValueError("phase and provider must not be empty")
        self._database = database
        self._experiment_id = experiment_id
        self._organism_id = organism_id
        self._phase = phase
        self._provider = provider
        context = self._load_context()
        self._max_usd = context.max_usd
        self._pricing = context.pricing

    @property
    def committed_usd(self) -> Decimal:
        with self._database.connect() as connection:
            return self._committed(connection)

    @property
    def remaining_usd(self) -> Decimal:
        return self._max_usd - self.committed_usd

    def entry(self, call_id: str) -> BudgetEntry:
        with self._database.connect() as connection:
            row = self._row(connection, call_id)
            return self._entry_from_row(row)

    def entries(self) -> tuple[BudgetEntry, ...]:
        with self._database.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM model_calls
                WHERE experiment_id = ?
                ORDER BY idempotency_key
                """,
                (self._experiment_id,),
            ).fetchall()
            return tuple(self._entry_from_row(row) for row in rows)

    def reserve(
        self,
        *,
        call_id: str,
        model: str,
        max_input_tokens: int,
        max_output_tokens: int,
    ) -> BudgetReservation:
        reservation = self._reservation(
            call_id=call_id,
            model=model,
            max_input_tokens=max_input_tokens,
            max_output_tokens=max_output_tokens,
        )
        with self._write_transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM model_calls WHERE idempotency_key = ?",
                (call_id,),
            ).fetchone()
            if existing is not None:
                self._require_same_context(existing)
                existing_entry = self._entry_from_row(existing)
                if existing_entry.status == "rejected":
                    raise BudgetConflict("a rejected reservation cannot be reused")
                if existing_entry.reservation != reservation:
                    raise BudgetConflict("call_id was already reserved with different parameters")
                return reservation
            if self._committed(connection) + reservation.reserved_usd > self._max_usd:
                raise BudgetExhausted("model-call reservation would exceed max_usd")
            connection.execute(
                """
                INSERT INTO model_calls(
                    experiment_id, organism_id, phase, provider, model,
                    max_input_tokens, max_output_tokens,
                    input_tokens, cached_input_tokens, output_tokens,
                    reserved_usd, actual_usd, status, idempotency_key,
                    response_artifact_digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?, NULL,
                          'reserved', ?, NULL, ?)
                """,
                (
                    self._experiment_id,
                    self._organism_id,
                    self._phase,
                    self._provider,
                    reservation.model,
                    reservation.max_input_tokens,
                    reservation.max_output_tokens,
                    str(reservation.reserved_usd),
                    reservation.call_id,
                    _now(),
                ),
            )
        return reservation

    def settle(self, *, call_id: str, usage: TokenUsage) -> BudgetEntry:
        with self._write_transaction() as connection:
            row = self._row(connection, call_id)
            self._require_same_context(row)
            entry = self._entry_from_row(row)
            if entry.status == "settled":
                if entry.usage != usage:
                    raise BudgetConflict("settled call cannot be changed")
                return entry
            if entry.status == "uncertain":
                raise BudgetConflict("an uncertain call cannot be settled")
            if entry.status == "inflight":
                raise BudgetConflict("an inflight run reservation cannot be settled")
            if entry.status == "rejected":
                raise BudgetConflict("a rejected call cannot be settled")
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
            connection.execute(
                """
                UPDATE model_calls
                SET input_tokens = ?, cached_input_tokens = ?, output_tokens = ?,
                    actual_usd = ?, status = 'settled'
                WHERE id = ? AND status = 'reserved'
                """,
                (
                    usage.input_tokens,
                    usage.cached_input_tokens,
                    usage.output_tokens,
                    str(actual_usd),
                    int(row["id"]),
                ),
            )
            return BudgetEntry(
                reservation=reservation,
                status="settled",
                usage=usage,
                actual_usd=actual_usd,
            )

    def mark_inflight(self, *, call_id: str) -> BudgetEntry:
        with self._write_transaction() as connection:
            row = self._row(connection, call_id)
            self._require_same_context(row)
            entry = self._entry_from_row(row)
            if entry.status == "inflight":
                return entry
            if entry.status != "reserved":
                raise BudgetConflict(
                    f"only a reserved call can become inflight, not {entry.status}"
                )
            connection.execute(
                """
                UPDATE model_calls SET status = 'inflight'
                WHERE id = ? AND status = 'reserved'
                """,
                (int(row["id"]),),
            )
            return BudgetEntry(reservation=entry.reservation, status="inflight")

    def recover_inflight(self) -> tuple[BudgetEntry, ...]:
        """Conservatively retain every crashed run envelope in this ledger context."""

        with self._write_transaction() as connection:
            rows = connection.execute(
                """
                SELECT * FROM model_calls
                WHERE experiment_id = ? AND phase = ? AND provider = ?
                  AND status = 'inflight'
                  AND (
                    (organism_id IS NULL AND ? IS NULL)
                    OR organism_id = ?
                  )
                ORDER BY idempotency_key
                """,
                (
                    self._experiment_id,
                    self._phase,
                    self._provider,
                    self._organism_id,
                    self._organism_id,
                ),
            ).fetchall()
            connection.execute(
                """
                UPDATE model_calls SET status = 'uncertain'
                WHERE experiment_id = ? AND phase = ? AND provider = ?
                  AND status = 'inflight'
                  AND (
                    (organism_id IS NULL AND ? IS NULL)
                    OR organism_id = ?
                  )
                """,
                (
                    self._experiment_id,
                    self._phase,
                    self._provider,
                    self._organism_id,
                    self._organism_id,
                ),
            )
            return tuple(
                BudgetEntry(
                    reservation=self._entry_from_row(row).reservation,
                    status="uncertain",
                )
                for row in rows
            )

    def mark_uncertain(self, *, call_id: str) -> BudgetEntry:
        with self._write_transaction() as connection:
            row = self._row(connection, call_id)
            self._require_same_context(row)
            entry = self._entry_from_row(row)
            if entry.status == "settled":
                raise BudgetConflict("a settled call cannot become uncertain")
            if entry.status == "rejected":
                raise BudgetConflict("a rejected call cannot become uncertain")
            if entry.status == "uncertain":
                return entry
            connection.execute(
                """
                UPDATE model_calls SET status = 'uncertain'
                WHERE id = ? AND status IN ('reserved', 'inflight')
                """,
                (int(row["id"]),),
            )
            return BudgetEntry(reservation=entry.reservation, status="uncertain")

    def reconcile_run(
        self,
        *,
        reservation_call_id: str,
        calls: tuple[ReportedCall, ...],
    ) -> tuple[BudgetEntry, ...]:
        """Atomically replace one run reservation with exact gateway call rows."""

        if len({call.call_id for call in calls}) != len(calls):
            raise BudgetConflict("gateway report contains duplicate call IDs")
        with self._write_transaction() as connection:
            run_row = self._row(connection, reservation_call_id)
            self._require_same_context(run_row)
            run_entry = self._entry_from_row(run_row)
            if run_entry.status not in {"inflight", "rejected"}:
                raise BudgetConflict(
                    f"run reservation cannot be reconciled from {run_entry.status}"
                )

            entries: list[BudgetEntry] = []
            committed = Decimal(0)
            for call in calls:
                if call.call_id == reservation_call_id:
                    raise BudgetConflict("gateway call collides with the run reservation")
                if call.model != run_entry.reservation.model:
                    raise BudgetConflict("gateway report changed the reserved model")
                entry = self._reported_entry(call)
                committed += (
                    cast(Decimal, entry.actual_usd)
                    if entry.status == "settled"
                    else entry.reservation.reserved_usd
                )
                entries.append(entry)
            if committed > run_entry.reservation.reserved_usd:
                raise BudgetConflict("gateway calls exceed the conservative run reservation")
            report_document = self._report_document(entries)
            report_digest = hashlib.sha256(report_document).hexdigest()

            if run_entry.status == "rejected":
                if str(run_row["response_artifact_digest"]) != report_digest:
                    raise BudgetConflict("gateway reconciliation replay differs")
                self._require_reconciled_replay(connection, entries)
                return tuple(entries)

            for entry in entries:
                existing = connection.execute(
                    "SELECT * FROM model_calls WHERE idempotency_key = ?",
                    (entry.reservation.call_id,),
                ).fetchone()
                if existing is not None:
                    raise BudgetConflict("gateway call ID already exists before run reconciliation")
                usage = entry.usage
                connection.execute(
                    """
                    INSERT INTO model_calls(
                        experiment_id, organism_id, phase, provider, model,
                        max_input_tokens, max_output_tokens,
                        input_tokens, cached_input_tokens, output_tokens,
                        reserved_usd, actual_usd, status, idempotency_key,
                        response_artifact_digest, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        self._experiment_id,
                        self._organism_id,
                        self._phase,
                        self._provider,
                        entry.reservation.model,
                        entry.reservation.max_input_tokens,
                        entry.reservation.max_output_tokens,
                        0 if usage is None else usage.input_tokens,
                        0 if usage is None else usage.cached_input_tokens,
                        0 if usage is None else usage.output_tokens,
                        str(entry.reservation.reserved_usd),
                        None if entry.actual_usd is None else str(entry.actual_usd),
                        entry.status,
                        entry.reservation.call_id,
                        _now(),
                    ),
                )
            timestamp = _now()
            connection.execute(
                """
                INSERT INTO artifacts(
                    digest, kind, size_bytes, relative_path, created_at
                ) VALUES (?, 'gateway-usage-report', ?, ?, ?)
                ON CONFLICT(digest) DO NOTHING
                """,
                (
                    report_digest,
                    len(report_document),
                    f"model-calls/{report_digest}.json",
                    timestamp,
                ),
            )
            artifact = connection.execute(
                """
                SELECT kind, size_bytes, relative_path
                FROM artifacts
                WHERE digest = ?
                """,
                (report_digest,),
            ).fetchone()
            if artifact is None:  # pragma: no cover - guarded by transaction
                raise RuntimeError("usage-report artifact insert did not become visible")
            if (
                str(artifact["kind"]) != "gateway-usage-report"
                or int(artifact["size_bytes"]) != len(report_document)
                or str(artifact["relative_path"]) != f"model-calls/{report_digest}.json"
            ):
                raise BudgetConflict(
                    "gateway usage-report digest has conflicting artifact metadata"
                )
            connection.execute(
                """
                UPDATE model_calls
                SET status = 'rejected', response_artifact_digest = ?
                WHERE id = ? AND status = 'inflight'
                """,
                (report_digest, int(run_row["id"])),
            )
            return tuple(entries)

    def _load_context(self) -> _Context:
        with self._database.connect() as connection:
            row = connection.execute(
                """
                SELECT manifest_hash, manifest_json
                FROM experiments
                WHERE id = ?
                """,
                (self._experiment_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"experiment does not exist: {self._experiment_id}")
        manifest_json = str(row["manifest_json"])
        digest = hashlib.sha256(manifest_json.encode()).hexdigest()
        if digest != str(row["manifest_hash"]):
            raise ValueError("experiment manifest hash does not match persisted JSON")
        try:
            payload = json.loads(manifest_json)
        except json.JSONDecodeError as error:
            raise ValueError("experiment manifest is not valid JSON") from error
        if not isinstance(payload, dict) or "max_usd" not in payload:
            raise ValueError("experiment manifest has no max_usd")
        raw_spec = dict(payload)
        raw_max_usd = raw_spec.pop("max_usd")
        try:
            max_usd = Decimal(str(raw_max_usd))
        except InvalidOperation as error:
            raise ValueError("experiment max_usd is not a decimal") from error
        if not max_usd.is_finite() or max_usd <= 0:
            raise ValueError("experiment max_usd must be positive and finite")
        spec = ExperimentSpec.model_validate_json(
            json.dumps(raw_spec, sort_keys=True, separators=(",", ":"))
        )
        if spec.canonical_json(max_usd=max_usd) != manifest_json:
            raise ValueError("experiment manifest is not canonical")
        return _Context(
            max_usd=max_usd,
            pricing={snapshot.model: snapshot for snapshot in spec.pricing},
        )

    def _reservation(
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
        return BudgetReservation(
            call_id=call_id,
            model=model,
            max_input_tokens=max_input_tokens,
            max_output_tokens=max_output_tokens,
            reserved_usd=reserved_usd,
        )

    def _committed(self, connection: sqlite3.Connection) -> Decimal:
        rows = connection.execute(
            """
            SELECT status, reserved_usd, actual_usd
            FROM model_calls
            WHERE experiment_id = ?
              AND status IN ('reserved', 'inflight', 'settled', 'uncertain')
            """,
            (self._experiment_id,),
        ).fetchall()
        committed = Decimal(0)
        for row in rows:
            if str(row["status"]) == "settled":
                if row["actual_usd"] is None:
                    raise RuntimeError("settled model call has no actual_usd")
                committed += self._decimal(str(row["actual_usd"]))
            else:
                committed += self._decimal(str(row["reserved_usd"]))
        return committed

    def _row(self, connection: sqlite3.Connection, call_id: str) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM model_calls WHERE idempotency_key = ?",
            (call_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"call was not reserved: {call_id}")
        return cast(sqlite3.Row, row)

    def _entry_from_row(self, row: sqlite3.Row) -> BudgetEntry:
        status = str(row["status"])
        if status not in {"reserved", "inflight", "settled", "uncertain", "rejected"}:
            raise RuntimeError(f"model call has unsupported budget status: {status}")
        reservation = BudgetReservation(
            call_id=str(row["idempotency_key"]),
            model=str(row["model"]),
            max_input_tokens=int(row["max_input_tokens"]),
            max_output_tokens=int(row["max_output_tokens"]),
            reserved_usd=self._decimal(str(row["reserved_usd"])),
        )
        if status == "settled":
            if row["actual_usd"] is None:
                raise RuntimeError("settled model call has no actual_usd")
            return BudgetEntry(
                reservation=reservation,
                status="settled",
                usage=TokenUsage(
                    input_tokens=int(row["input_tokens"]),
                    cached_input_tokens=int(row["cached_input_tokens"]),
                    output_tokens=int(row["output_tokens"]),
                ),
                actual_usd=self._decimal(str(row["actual_usd"])),
            )
        if status == "reserved":
            return BudgetEntry(reservation=reservation, status="reserved")
        if status == "inflight":
            return BudgetEntry(reservation=reservation, status="inflight")
        if status == "uncertain":
            return BudgetEntry(reservation=reservation, status="uncertain")
        return BudgetEntry(reservation=reservation, status="rejected")

    def _reported_entry(self, call: ReportedCall) -> BudgetEntry:
        reservation = self._reservation(
            call_id=call.call_id,
            model=call.model,
            max_input_tokens=call.max_input_tokens,
            max_output_tokens=call.max_output_tokens,
        )
        if call.reported_reserved_usd != reservation.reserved_usd:
            raise BudgetConflict("reported reservation cost differs from frozen pricing")
        if call.status == "uncertain":
            return BudgetEntry(reservation=reservation, status="uncertain")
        usage = call.usage
        if usage is None:  # pragma: no cover - guarded by ReportedCall
            raise BudgetConflict("settled gateway call has no usage")
        if (
            usage.input_tokens > reservation.max_input_tokens
            or usage.output_tokens > reservation.max_output_tokens
        ):
            raise BudgetConflict("gateway usage exceeds its reported reservation")
        actual_usd = self._pricing[reservation.model].cost(
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            output_tokens=usage.output_tokens,
        )
        if actual_usd > reservation.reserved_usd:
            raise BudgetConflict("gateway cost exceeds its reported reservation")
        if call.reported_actual_usd != actual_usd:
            raise BudgetConflict("reported actual cost differs from frozen pricing")
        return BudgetEntry(
            reservation=reservation,
            status="settled",
            usage=usage,
            actual_usd=actual_usd,
        )

    def _require_reconciled_replay(
        self,
        connection: sqlite3.Connection,
        expected: list[BudgetEntry],
    ) -> None:
        for entry in expected:
            row = connection.execute(
                "SELECT * FROM model_calls WHERE idempotency_key = ?",
                (entry.reservation.call_id,),
            ).fetchone()
            if row is None:
                raise BudgetConflict("gateway reconciliation replay is incomplete")
            self._require_same_context(row)
            if self._entry_from_row(row) != entry:
                raise BudgetConflict("gateway reconciliation replay differs")

    @staticmethod
    def _report_document(entries: list[BudgetEntry]) -> bytes:
        document = json.dumps(
            [
                {
                    "actual_usd": (None if entry.actual_usd is None else str(entry.actual_usd)),
                    "call_id": entry.reservation.call_id,
                    "max_input_tokens": entry.reservation.max_input_tokens,
                    "max_output_tokens": entry.reservation.max_output_tokens,
                    "model": entry.reservation.model,
                    "reserved_usd": str(entry.reservation.reserved_usd),
                    "status": entry.status,
                    "usage": (
                        None
                        if entry.usage is None
                        else {
                            "cached_input_tokens": entry.usage.cached_input_tokens,
                            "input_tokens": entry.usage.input_tokens,
                            "output_tokens": entry.usage.output_tokens,
                        }
                    ),
                }
                for entry in entries
            ],
            sort_keys=True,
            separators=(",", ":"),
        )
        return document.encode()

    def _require_same_context(self, row: sqlite3.Row) -> None:
        row_organism = None if row["organism_id"] is None else int(row["organism_id"])
        if (
            int(row["experiment_id"]) != self._experiment_id
            or row_organism != self._organism_id
            or str(row["phase"]) != self._phase
            or str(row["provider"]) != self._provider
        ):
            raise BudgetConflict("call_id was already reserved in another context")

    @staticmethod
    def _decimal(raw: str) -> Decimal:
        try:
            value = Decimal(raw)
        except InvalidOperation as error:
            raise RuntimeError("persisted model-call cost is not a decimal") from error
        if not value.is_finite() or value < 0:
            raise RuntimeError("persisted model-call cost is invalid")
        return value

    @contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Connection]:
        with self._database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.rollback()
                raise
            else:
                connection.commit()
