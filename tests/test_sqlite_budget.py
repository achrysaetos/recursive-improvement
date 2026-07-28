from __future__ import annotations

import hashlib
import hmac
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path
from threading import Barrier

import pytest
from pydantic import AnyHttpUrl

from rsi.budget import BudgetConflict, BudgetExhausted, TokenUsage
from rsi.database import Database
from rsi.models import ExperimentSpec, PricingSnapshot, ResourceLimits
from rsi.sqlite_budget import ReportedCall, SqliteBudgetLedger

ATTESTATION_KEY = "f" * 64


def _pricing() -> PricingSnapshot:
    return PricingSnapshot(
        model="candidate-exact",
        effective_date=date(2026, 7, 26),
        source_url=AnyHttpUrl("https://example.test/pricing"),
        input_usd_per_million=Decimal("2"),
        cached_input_usd_per_million=Decimal("0.5"),
        output_usd_per_million=Decimal("8"),
    )


def _database(tmp_path: Path, *, max_usd: str = "0.01") -> tuple[Database, int]:
    database = Database(tmp_path / "results.sqlite")
    database.migrate()
    spec = ExperimentSpec(
        name="durable-budget-test",
        seed=1,
        meta_model="candidate-exact",
        candidate_model="candidate-exact",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        meta_rollout_tokens=4_096,
        iterations=1,
        resource_limits=ResourceLimits(),
        pricing=(_pricing(),),
        task_bundle_digests={
            "development": "a" * 64,
            "promotion": "b" * 64,
            "audit": "c" * 64,
        },
        task_ids={
            "development": tuple(f"development-{index}" for index in range(8)),
            "promotion": tuple(f"promotion-{index}" for index in range(4)),
            "audit": tuple(f"audit-{index}" for index in range(4)),
        },
        image_digests={
            "solve": "sha256:" + "d" * 64,
            "gateway": "sha256:" + "e" * 64,
            "score": "sha256:" + "f" * 64,
        },
    )
    manifest = spec.canonical_json(max_usd=Decimal(max_usd))
    experiment_id = database.create_experiment(
        hashlib.sha256(manifest.encode()).hexdigest(),
        manifest,
    )
    return database, experiment_id


def _ledger(database: Database, experiment_id: int) -> SqliteBudgetLedger:
    return SqliteBudgetLedger(
        database=database,
        experiment_id=experiment_id,
        phase="candidate_solve",
        provider="openai",
    )


def _attested_report(calls: list[dict[str, object]]) -> str:
    body: dict[str, object] = {
        "calls": calls,
        "terminal_call_count": len(calls),
        "version": 2,
    }
    canonical_body = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    attestation = hmac.new(
        bytes.fromhex(ATTESTATION_KEY),
        canonical_body,
        hashlib.sha256,
    ).hexdigest()
    return (
        json.dumps(
            {**body, "attestation": attestation},
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )


def test_reservation_and_settlement_survive_process_reopen(tmp_path: Path) -> None:
    database, experiment_id = _database(tmp_path, max_usd="1")
    first = _ledger(database, experiment_id)
    reservation = first.reserve(
        call_id="call-1",
        model="candidate-exact",
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )

    reopened = _ledger(Database(database.path), experiment_id)
    assert reopened.entry("call-1").reservation == reservation
    settled = reopened.settle(
        call_id="call-1",
        usage=TokenUsage(input_tokens=800, cached_input_tokens=600, output_tokens=500),
    )

    assert settled.actual_usd == Decimal("0.0047")
    assert _ledger(Database(database.path), experiment_id).committed_usd == Decimal("0.0047")


def test_identical_replay_is_idempotent_and_changed_reuse_conflicts(
    tmp_path: Path,
) -> None:
    database, experiment_id = _database(tmp_path, max_usd="1")
    first = _ledger(database, experiment_id)
    expected = first.reserve(
        call_id="call-1",
        model="candidate-exact",
        max_input_tokens=100,
        max_output_tokens=200,
    )

    second = _ledger(Database(database.path), experiment_id)
    assert (
        second.reserve(
            call_id="call-1",
            model="candidate-exact",
            max_input_tokens=100,
            max_output_tokens=200,
        )
        == expected
    )
    with pytest.raises(BudgetConflict):
        second.reserve(
            call_id="call-1",
            model="candidate-exact",
            max_input_tokens=101,
            max_output_tokens=200,
        )


def test_only_one_sqlite_client_can_claim_a_reserved_call(tmp_path: Path) -> None:
    database, experiment_id = _database(tmp_path, max_usd="1")
    _ledger(database, experiment_id).reserve(
        call_id="meta-call",
        model="candidate-exact",
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )
    clients = (
        _ledger(Database(database.path), experiment_id),
        _ledger(Database(database.path), experiment_id),
    )
    barrier = Barrier(2)

    def claim(index: int) -> str:
        barrier.wait()
        try:
            clients[index].mark_inflight(call_id="meta-call")
        except BudgetConflict:
            return "conflict"
        return "claimed"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(claim, (0, 1)))

    assert sorted(outcomes) == ["claimed", "conflict"]
    assert _ledger(database, experiment_id).entry("meta-call").status == "inflight"


def test_exact_usage_settles_directly_from_inflight(tmp_path: Path) -> None:
    database, experiment_id = _database(tmp_path, max_usd="1")
    ledger = _ledger(database, experiment_id)
    ledger.reserve(
        call_id="meta-call",
        model="candidate-exact",
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )
    ledger.mark_inflight(call_id="meta-call")

    settled = ledger.settle(
        call_id="meta-call",
        usage=TokenUsage(
            input_tokens=800,
            cached_input_tokens=600,
            output_tokens=500,
        ),
    )

    assert settled.status == "settled"
    assert settled.actual_usd == Decimal("0.0047")
    assert ledger.entry("meta-call") == settled


def test_two_sqlite_clients_cannot_oversubscribe_frozen_budget(tmp_path: Path) -> None:
    database, experiment_id = _database(tmp_path)
    clients = (
        _ledger(Database(database.path), experiment_id),
        _ledger(Database(database.path), experiment_id),
    )
    barrier = Barrier(2)

    def attempt(index: int) -> str:
        barrier.wait()
        try:
            clients[index].reserve(
                call_id=f"call-{index}",
                model="candidate-exact",
                max_input_tokens=1_000,
                max_output_tokens=500,
            )
        except BudgetExhausted:
            return "exhausted"
        return "reserved"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, (0, 1)))

    assert sorted(outcomes) == ["exhausted", "reserved"]
    assert _ledger(database, experiment_id).committed_usd == Decimal("0.006")


def test_uncertain_call_keeps_full_reservation_after_reopen(tmp_path: Path) -> None:
    database, experiment_id = _database(tmp_path, max_usd="1")
    ledger = _ledger(database, experiment_id)
    reservation = ledger.reserve(
        call_id="call-1",
        model="candidate-exact",
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )
    ledger.mark_uncertain(call_id="call-1")

    reopened = _ledger(Database(database.path), experiment_id)
    assert reopened.entry("call-1").status == "uncertain"
    assert reopened.committed_usd == reservation.reserved_usd
    with pytest.raises(BudgetConflict):
        reopened.settle(
            call_id="call-1",
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        )


def test_ledger_uses_budget_and_prices_frozen_in_manifest(tmp_path: Path) -> None:
    database, experiment_id = _database(tmp_path, max_usd="0.00001")
    ledger = _ledger(database, experiment_id)

    with pytest.raises(BudgetExhausted):
        ledger.reserve(
            call_id="call-1",
            model="candidate-exact",
            max_input_tokens=100,
            max_output_tokens=100,
        )

    with database.connect() as connection:
        manifest = json.loads(database.experiment_manifest(experiment_id))
        manifest["max_usd"] = "100"
        connection.execute(
            "UPDATE experiments SET manifest_json = ? WHERE id = ?",
            (json.dumps(manifest), experiment_id),
        )
        connection.commit()

    with pytest.raises(ValueError, match="manifest hash"):
        _ledger(Database(database.path), experiment_id)


def test_run_reservation_reconciles_to_exact_settled_and_uncertain_calls(
    tmp_path: Path,
) -> None:
    database, experiment_id = _database(tmp_path, max_usd="1")
    ledger = _ledger(database, experiment_id)
    reservation = ledger.reserve(
        call_id="run-1-reservation",
        model="candidate-exact",
        max_input_tokens=5_000,
        max_output_tokens=2_000,
    )
    calls = (
        ReportedCall(
            call_id="gateway-call-1",
            model="candidate-exact",
            max_input_tokens=1_000,
            max_output_tokens=500,
            status="settled",
            reported_reserved_usd=Decimal("0.006"),
            reported_actual_usd=Decimal("0.0037"),
            usage=TokenUsage(
                input_tokens=800,
                cached_input_tokens=200,
                output_tokens=300,
            ),
        ),
        ReportedCall(
            call_id="gateway-call-2",
            model="candidate-exact",
            max_input_tokens=1_000,
            max_output_tokens=500,
            status="uncertain",
            reported_reserved_usd=Decimal("0.006"),
            reported_actual_usd=None,
        ),
    )
    ledger.mark_inflight(call_id="run-1-reservation")

    reconciled = ledger.reconcile_run(
        reservation_call_id="run-1-reservation",
        calls=calls,
    )
    replayed = ledger.reconcile_run(
        reservation_call_id="run-1-reservation",
        calls=calls,
    )

    assert reconciled == replayed
    assert ledger.entry("run-1-reservation").status == "rejected"
    assert ledger.entry("gateway-call-1").actual_usd == Decimal("0.0037")
    assert ledger.entry("gateway-call-2").status == "uncertain"
    assert ledger.committed_usd < reservation.reserved_usd
    with pytest.raises(BudgetConflict, match="replay differs"):
        ledger.reconcile_run(
            reservation_call_id="run-1-reservation",
            calls=(),
        )


def test_run_reconciliation_rejects_usage_or_commitment_over_reservation(
    tmp_path: Path,
) -> None:
    database, experiment_id = _database(tmp_path, max_usd="1")
    ledger = _ledger(database, experiment_id)
    ledger.reserve(
        call_id="run-1-reservation",
        model="candidate-exact",
        max_input_tokens=100,
        max_output_tokens=100,
    )
    ledger.mark_inflight(call_id="run-1-reservation")

    with pytest.raises(BudgetConflict):
        ledger.reconcile_run(
            reservation_call_id="run-1-reservation",
            calls=(
                ReportedCall(
                    call_id="gateway-call-1",
                    model="candidate-exact",
                    max_input_tokens=1_000,
                    max_output_tokens=1_000,
                    status="uncertain",
                    reported_reserved_usd=Decimal("0.01"),
                    reported_actual_usd=None,
                ),
            ),
        )

    assert ledger.entry("run-1-reservation").status == "inflight"
    assert ledger.committed_usd == Decimal("0.001")


def test_run_reconciliation_recomputes_and_rejects_reported_dollars(
    tmp_path: Path,
) -> None:
    database, experiment_id = _database(tmp_path, max_usd="1")
    ledger = _ledger(database, experiment_id)
    reservation = ledger.reserve(
        call_id="run-1-reservation",
        model="candidate-exact",
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )
    ledger.mark_inflight(call_id="run-1-reservation")

    with pytest.raises(BudgetConflict, match="reported"):
        ledger.reconcile_run(
            reservation_call_id="run-1-reservation",
            calls=(
                ReportedCall(
                    call_id="gateway-call-1",
                    model="candidate-exact",
                    max_input_tokens=100,
                    max_output_tokens=100,
                    status="settled",
                    usage=TokenUsage(
                        input_tokens=50,
                        cached_input_tokens=0,
                        output_tokens=25,
                    ),
                    reported_reserved_usd=Decimal("999"),
                    reported_actual_usd=Decimal("999"),
                ),
            ),
        )

    assert ledger.entry("run-1-reservation").status == "inflight"
    assert ledger.committed_usd == reservation.reserved_usd


def test_empty_gateway_report_releases_unused_run_reservation(tmp_path: Path) -> None:
    database, experiment_id = _database(tmp_path, max_usd="1")
    ledger = _ledger(database, experiment_id)
    ledger.reserve(
        call_id="run-1-reservation",
        model="candidate-exact",
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )
    ledger.mark_inflight(call_id="run-1-reservation")

    assert (
        ledger.reconcile_run(
            reservation_call_id="run-1-reservation",
            calls=(),
        )
        == ()
    )
    assert ledger.committed_usd == 0


def test_candidate_usage_accounting_reserves_the_full_run_envelope(
    tmp_path: Path,
) -> None:
    from rsi.candidate_usage import CandidateUsageAccounting

    database, experiment_id = _database(tmp_path, max_usd="100")
    accounting = CandidateUsageAccounting(ledger=_ledger(database, experiment_id))

    reservation_call_id = accounting.reserve_run(
        manifest_hash="a" * 64,
        run_id="run-1",
        model="candidate-exact",
        max_calls=7,
        max_output_tokens=4_096,
    )

    reservation = _ledger(database, experiment_id).entry(reservation_call_id).reservation
    assert reservation.max_input_tokens == 7 * 262_400
    assert reservation.max_output_tokens == 4_096
    assert reservation.model == "candidate-exact"


def test_stale_inflight_candidate_run_recovers_uncertain_and_cannot_rerun(
    tmp_path: Path,
) -> None:
    from rsi.candidate_usage import CandidateUsageAccounting

    database, experiment_id = _database(tmp_path, max_usd="100")
    accounting = CandidateUsageAccounting(ledger=_ledger(database, experiment_id))
    reservation_call_id = accounting.reserve_run(
        manifest_hash="a" * 64,
        run_id="run-crashed",
        model="candidate-exact",
        max_calls=2,
        max_output_tokens=1_000,
    )

    accounting.mark_run_inflight(reservation_call_id=reservation_call_id)

    assert _ledger(database, experiment_id).entry(reservation_call_id).status == "inflight"
    recovered = CandidateUsageAccounting(ledger=_ledger(Database(database.path), experiment_id))
    assert _ledger(database, experiment_id).entry(reservation_call_id).status == "uncertain"
    with pytest.raises(BudgetConflict, match="uncertain"):
        recovered.reserve_run(
            manifest_hash="a" * 64,
            run_id="run-crashed",
            model="candidate-exact",
            max_calls=2,
            max_output_tokens=1_000,
        )


def test_candidate_usage_accounting_reconciles_a_canonical_export_idempotently(
    tmp_path: Path,
) -> None:
    from rsi.candidate_usage import CandidateUsageAccounting

    database, experiment_id = _database(tmp_path, max_usd="100")
    accounting = CandidateUsageAccounting(ledger=_ledger(database, experiment_id))
    reservation_call_id = accounting.reserve_run(
        manifest_hash="a" * 64,
        run_id="run-1",
        model="candidate-exact",
        max_calls=2,
        max_output_tokens=1_000,
    )
    report = _attested_report(
        [
            {
                "actual_usd": "0.0003",
                "call_id": "gateway-call-1",
                "max_input_tokens": 262_400,
                "max_output_tokens": 100,
                "model": "candidate-exact",
                "reserved_usd": "0.5256",
                "status": "settled",
                "usage": {
                    "cached_input_tokens": 0,
                    "input_tokens": 50,
                    "output_tokens": 25,
                },
            }
        ]
    )
    accounting.mark_run_inflight(reservation_call_id=reservation_call_id)

    reconciled = accounting.reconcile_export(
        reservation_call_id=reservation_call_id,
        report=report,
        attestation_key=ATTESTATION_KEY,
        max_calls=2,
        max_output_tokens=1_000,
    )
    replayed = accounting.reconcile_export(
        reservation_call_id=reservation_call_id,
        report=report,
        attestation_key=ATTESTATION_KEY,
        max_calls=2,
        max_output_tokens=1_000,
    )

    assert reconciled == replayed
    assert reconciled[0].actual_usd == Decimal("0.0003")
    assert _ledger(database, experiment_id).entry(reservation_call_id).status == "rejected"


def test_candidate_usage_accounting_rejects_a_canonical_partial_export(
    tmp_path: Path,
) -> None:
    from rsi.candidate_usage import CandidateUsageAccounting, CandidateUsageError

    database, experiment_id = _database(tmp_path, max_usd="100")
    ledger = _ledger(database, experiment_id)
    accounting = CandidateUsageAccounting(ledger=ledger)
    reservation_call_id = accounting.reserve_run(
        manifest_hash="a" * 64,
        run_id="run-1",
        model="candidate-exact",
        max_calls=2,
        max_output_tokens=1_000,
    )
    complete = _attested_report(
        [
            {
                "actual_usd": "0.0003",
                "call_id": "gateway-call-1",
                "max_input_tokens": 262_400,
                "max_output_tokens": 100,
                "model": "candidate-exact",
                "reserved_usd": "0.5256",
                "status": "settled",
                "usage": {
                    "cached_input_tokens": 0,
                    "input_tokens": 50,
                    "output_tokens": 25,
                },
            }
        ]
    )
    partial_value = json.loads(complete)
    partial_value["calls"] = []
    partial_value["terminal_call_count"] = 0
    partial = (
        json.dumps(
            partial_value,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )

    with pytest.raises(CandidateUsageError, match="attestation"):
        accounting.reconcile_export(
            reservation_call_id=reservation_call_id,
            report=partial,
            attestation_key=ATTESTATION_KEY,
            max_calls=2,
            max_output_tokens=1_000,
        )

    assert ledger.entry(reservation_call_id).status == "uncertain"


def test_candidate_usage_accounting_accepts_an_attested_unused_run(
    tmp_path: Path,
) -> None:
    from rsi.candidate_usage import CandidateUsageAccounting

    database, experiment_id = _database(tmp_path, max_usd="100")
    ledger = _ledger(database, experiment_id)
    accounting = CandidateUsageAccounting(ledger=ledger)
    reservation_call_id = accounting.reserve_run(
        manifest_hash="a" * 64,
        run_id="run-unused",
        model="candidate-exact",
        max_calls=2,
        max_output_tokens=1_000,
    )
    accounting.mark_run_inflight(reservation_call_id=reservation_call_id)

    reconciled = accounting.reconcile_export(
        reservation_call_id=reservation_call_id,
        report=_attested_report([]),
        attestation_key=ATTESTATION_KEY,
        max_calls=2,
        max_output_tokens=1_000,
    )

    assert reconciled == ()
    assert ledger.entry(reservation_call_id).status == "rejected"
    assert ledger.committed_usd == 0


def test_candidate_usage_accounting_rejects_a_report_over_the_gateway_call_cap(
    tmp_path: Path,
) -> None:
    from rsi.candidate_usage import CandidateUsageAccounting, CandidateUsageError

    database, experiment_id = _database(tmp_path, max_usd="100")
    ledger = _ledger(database, experiment_id)
    accounting = CandidateUsageAccounting(ledger=ledger)
    reservation_call_id = accounting.reserve_run(
        manifest_hash="a" * 64,
        run_id="run-1",
        model="candidate-exact",
        max_calls=1,
        max_output_tokens=100,
    )
    report = _attested_report(
        [
            {
                "actual_usd": None,
                "call_id": "gateway-call-1",
                "max_input_tokens": 1,
                "max_output_tokens": 1,
                "model": "candidate-exact",
                "reserved_usd": "0.00001",
                "status": "uncertain",
                "usage": None,
            },
            {
                "actual_usd": None,
                "call_id": "gateway-call-2",
                "max_input_tokens": 1,
                "max_output_tokens": 1,
                "model": "candidate-exact",
                "reserved_usd": "0.00001",
                "status": "uncertain",
                "usage": None,
            },
        ]
    )

    with pytest.raises(CandidateUsageError, match="limit"):
        accounting.reconcile_export(
            reservation_call_id=reservation_call_id,
            report=report,
            attestation_key=ATTESTATION_KEY,
            max_calls=1,
            max_output_tokens=100,
        )

    assert ledger.entry(reservation_call_id).status == "uncertain"


@pytest.mark.parametrize(
    "report",
    [
        "",
        "{}\n",
        '{"calls":[],"version":1}',
        '{"calls":[],"version":1}\n',
        (
            '{"calls":[{"actual_usd":null,"call_id":"gateway-call-1",'
            '"max_input_tokens":262400,"max_output_tokens":1,'
            '"model":"candidate-exact","reserved_usd":"0.524808",'
            '"status":"reserved","usage":null}],"version":1}\n'
        ),
        '{"calls":[],"version":1,"version":1}\n',
        '{"calls":[],"secret":"sk-nope","version":1}\n',
    ],
)
def test_candidate_usage_accounting_fails_closed_on_missing_or_malformed_export(
    tmp_path: Path,
    report: str,
) -> None:
    from rsi.candidate_usage import CandidateUsageAccounting, CandidateUsageError

    database, experiment_id = _database(tmp_path, max_usd="100")
    ledger = _ledger(database, experiment_id)
    accounting = CandidateUsageAccounting(ledger=ledger)
    reservation_call_id = accounting.reserve_run(
        manifest_hash="a" * 64,
        run_id="run-1",
        model="candidate-exact",
        max_calls=1,
        max_output_tokens=100,
    )

    with pytest.raises(CandidateUsageError):
        accounting.reconcile_export(
            reservation_call_id=reservation_call_id,
            report=report,
            attestation_key=ATTESTATION_KEY,
            max_calls=1,
            max_output_tokens=100,
        )

    assert ledger.entry(reservation_call_id).status == "uncertain"


def test_candidate_usage_accounting_rejects_a_changed_successful_replay(
    tmp_path: Path,
) -> None:
    from rsi.candidate_usage import CandidateUsageAccounting, CandidateUsageError

    database, experiment_id = _database(tmp_path, max_usd="100")
    ledger = _ledger(database, experiment_id)
    accounting = CandidateUsageAccounting(ledger=ledger)
    reservation_call_id = accounting.reserve_run(
        manifest_hash="a" * 64,
        run_id="run-1",
        model="candidate-exact",
        max_calls=1,
        max_output_tokens=100,
    )
    settled = _attested_report(
        [
            {
                "actual_usd": "0.0003",
                "call_id": "gateway-call-1",
                "max_input_tokens": 262_400,
                "max_output_tokens": 100,
                "model": "candidate-exact",
                "reserved_usd": "0.5256",
                "status": "settled",
                "usage": {
                    "cached_input_tokens": 0,
                    "input_tokens": 50,
                    "output_tokens": 25,
                },
            }
        ]
    )
    changed = _attested_report(
        [
            {
                "actual_usd": None,
                "call_id": "gateway-call-1",
                "max_input_tokens": 262_400,
                "max_output_tokens": 100,
                "model": "candidate-exact",
                "reserved_usd": "0.5256",
                "status": "uncertain",
                "usage": None,
            }
        ]
    )
    accounting.mark_run_inflight(reservation_call_id=reservation_call_id)
    accounting.reconcile_export(
        reservation_call_id=reservation_call_id,
        report=settled,
        attestation_key=ATTESTATION_KEY,
        max_calls=1,
        max_output_tokens=100,
    )

    with pytest.raises(CandidateUsageError):
        accounting.reconcile_export(
            reservation_call_id=reservation_call_id,
            report=changed,
            attestation_key=ATTESTATION_KEY,
            max_calls=1,
            max_output_tokens=100,
        )

    assert ledger.entry(reservation_call_id).status == "rejected"
    assert ledger.entry("gateway-call-1").status == "settled"


def test_candidate_usage_accounting_does_not_restart_an_uncertain_run(
    tmp_path: Path,
) -> None:
    from rsi.candidate_usage import CandidateUsageAccounting

    database, experiment_id = _database(tmp_path, max_usd="100")
    ledger = _ledger(database, experiment_id)
    accounting = CandidateUsageAccounting(ledger=ledger)
    reservation_call_id = accounting.reserve_run(
        manifest_hash="a" * 64,
        run_id="run-1",
        model="candidate-exact",
        max_calls=1,
        max_output_tokens=100,
    )
    accounting.mark_run_uncertain(reservation_call_id=reservation_call_id)

    with pytest.raises(BudgetConflict, match="uncertain"):
        accounting.reserve_run(
            manifest_hash="a" * 64,
            run_id="run-1",
            model="candidate-exact",
            max_calls=1,
            max_output_tokens=100,
        )
