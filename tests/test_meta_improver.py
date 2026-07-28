from __future__ import annotations

import hashlib
import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from pydantic import AnyHttpUrl

import rsi.codex_improver as codex_improver
from rsi.budget import BudgetConflict, TokenUsage
from rsi.codex_improver import (
    BackendResult,
    CodexImprover,
    CodexRunRequest,
    PythonCodexBackend,
)
from rsi.database import Database
from rsi.evolution import SpendLimitReached
from rsi.models import ExperimentSpec, MutationProposal, PricingSnapshot, ResourceLimits
from rsi.ports import ImprovementOutcome
from rsi.sqlite_budget import SqliteBudgetLedger


def _proposal() -> MutationProposal:
    return MutationProposal(
        parent_id=9,
        hypothesis="Truncate repeated output sooner.",
        expected_behavior="Lower token use without changing task passes.",
        risks=("A unique error could be hidden.",),
        unified_diff=(
            "diff --git a/agent.py b/agent.py\n"
            "--- a/agent.py\n"
            "+++ b/agent.py\n"
            "@@ -1 +1 @@\n"
            "-VALUE = 1\n"
            "+VALUE = 2\n"
        ),
    )


def _spec() -> ExperimentSpec:
    return ExperimentSpec(
        name="meta-budget-test",
        seed=1,
        meta_model="meta-exact",
        candidate_model="meta-exact",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        meta_rollout_tokens=1_000,
        iterations=1,
        resource_limits=ResourceLimits(),
        pricing=(
            PricingSnapshot(
                model="meta-exact",
                effective_date=date(2026, 7, 26),
                source_url=AnyHttpUrl("https://example.test/pricing"),
                input_usd_per_million=Decimal("2"),
                cached_input_usd_per_million=Decimal("0.5"),
                output_usd_per_million=Decimal("8"),
            ),
        ),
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


def _ledger(
    tmp_path: Path,
    *,
    max_usd: str = "1",
) -> tuple[SqliteBudgetLedger, Database]:
    database = Database(tmp_path / "results.sqlite")
    database.migrate()
    spec = _spec()
    manifest = spec.canonical_json(max_usd=Decimal(max_usd))
    experiment_id = database.create_experiment(
        hashlib.sha256(manifest.encode()).hexdigest(),
        manifest,
    )
    return (
        SqliteBudgetLedger(
            database=database,
            experiment_id=experiment_id,
            phase="meta_improvement",
            provider="codex",
        ),
        database,
    )


def _budgeted_improver(
    *,
    ledger: SqliteBudgetLedger,
    improver: object,
) -> object:
    module = importlib.import_module("rsi.meta_improver")
    return module.BudgetedImprover(
        ledger=ledger,
        improver=improver,
        spec=_spec(),
        api_key="sk-memory-only",
    )


def _propose(improver: object, tmp_path: Path, *, call_id: str = "meta-call") -> MutationProposal:
    workspace = tmp_path / f"parent-{call_id}"
    workspace.mkdir(exist_ok=True)
    return improver.propose(  # type: ignore[no-any-return, union-attr]
        call_id=call_id,
        parent_id=9,
        parent_export=workspace,
        development_results={"task-a": {"passed": False}},
        lineage_summary=[{"organism_id": 1, "hypothesis": "baseline"}],
    )


class RecordingImprover:
    def __init__(self, *, ledger: SqliteBudgetLedger, outcome: object) -> None:
        self.ledger = ledger
        self.outcome = outcome
        self.calls: list[dict[str, object]] = []
        self.status_during_call: str | None = None

    def propose(self, **kwargs: object) -> object:
        self.status_during_call = self.ledger.entry("meta-call").status
        self.calls.append(kwargs)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class TerminalBackend:
    def __init__(self, final_response: str, usage: TokenUsage) -> None:
        self.final_response = final_response
        self.usage = usage

    def run(self, request: CodexRunRequest) -> BackendResult:
        return BackendResult(final_response=self.final_response, usage=self.usage)


@pytest.mark.parametrize(
    "final_response",
    (
        "not-json",
        json.dumps({"parent_id": 9, "unified_diff": "nope"}),
        json.dumps(
            {
                "parent_id": 10,
                "hypothesis": "Truncate repeated output sooner.",
                "expected_behavior": "Lower token use without changing task passes.",
                "risks": ["A unique error could be hidden."],
                "unified_diff": (
                    "diff --git a/agent.py b/agent.py\n"
                    "--- a/agent.py\n"
                    "+++ b/agent.py\n"
                    "@@ -1 +1 @@\n"
                    "-VALUE = 1\n"
                    "+VALUE = 2\n"
                ),
            }
        ),
    ),
    ids=("malformed-json", "schema-invalid", "wrong-parent"),
)
def test_terminal_usage_settles_before_structured_response_failure(
    tmp_path: Path,
    final_response: str,
) -> None:
    ledger, _ = _ledger(tmp_path)
    usage = TokenUsage(
        input_tokens=800,
        cached_input_tokens=600,
        output_tokens=500,
    )
    codex = CodexImprover(
        backend=TerminalBackend(final_response, usage),
        homes_root=tmp_path / "homes",
    )
    improver = _budgeted_improver(ledger=ledger, improver=codex)

    with pytest.raises(ValueError):
        _propose(improver, tmp_path)

    entry = ledger.entry("meta-call")
    assert entry.status == "settled"
    assert entry.usage == usage
    assert entry.actual_usd == Decimal("0.0047")


def test_production_adapter_settles_usage_when_final_response_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import openai_codex

    usage = TokenUsage(
        input_tokens=800,
        cached_input_tokens=600,
        output_tokens=500,
    )
    sdk_result = SimpleNamespace(
        final_response=None,
        usage=SimpleNamespace(total=usage),
        status="completed",
        error="structured response missing",
    )

    class TerminalThread:
        def run(self, *args: object, **kwargs: object) -> object:
            return sdk_result

    class TerminalCodex:
        def __init__(self, config: object) -> None:
            self.config = config

        def __enter__(self) -> TerminalCodex:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def login_api_key(self, api_key: str) -> None:
            pass

        def thread_start(self, **kwargs: object) -> TerminalThread:
            return TerminalThread()

    monkeypatch.setattr(
        codex_improver,
        "probe_codex_rollout_budget",
        lambda _request: True,
    )
    monkeypatch.setattr(openai_codex, "Codex", TerminalCodex)
    ledger, _ = _ledger(tmp_path)
    codex = CodexImprover(
        backend=PythonCodexBackend(),
        homes_root=tmp_path / "homes",
    )
    improver = _budgeted_improver(ledger=ledger, improver=codex)

    with pytest.raises(RuntimeError, match="no structured response"):
        _propose(improver, tmp_path)

    entry = ledger.entry("meta-call")
    assert entry.status == "settled"
    assert entry.usage == usage
    assert entry.actual_usd == Decimal("0.0047")


def test_reserves_frozen_envelope_before_backend_and_settles_terminal_usage(
    tmp_path: Path,
) -> None:
    ledger, _ = _ledger(tmp_path)
    backend = RecordingImprover(
        ledger=ledger,
        outcome=ImprovementOutcome(
            proposal=_proposal(),
            usage=TokenUsage(
                input_tokens=800,
                cached_input_tokens=600,
                output_tokens=500,
            ),
        ),
    )
    improver = _budgeted_improver(ledger=ledger, improver=backend)

    proposal = _propose(improver, tmp_path)

    assert proposal == _proposal()
    assert backend.status_during_call == "inflight"
    assert len(backend.calls) == 1
    assert backend.calls[0]["model"] == "meta-exact"
    assert backend.calls[0]["reasoning_effort"] == "high"
    assert backend.calls[0]["rollout_token_limit"] == 1_000
    reservation = ledger.entry("meta-call").reservation
    assert reservation.model == "meta-exact"
    assert reservation.max_input_tokens == 1_000
    assert reservation.max_output_tokens == 1_000
    assert ledger.entry("meta-call").status == "settled"
    assert ledger.entry("meta-call").actual_usd == Decimal("0.0047")


def test_backend_error_marks_uncertain_and_call_id_is_never_invoked_again(
    tmp_path: Path,
) -> None:
    ledger, _ = _ledger(tmp_path)
    backend = RecordingImprover(
        ledger=ledger,
        outcome=RuntimeError("backend failed after dispatch"),
    )
    improver = _budgeted_improver(ledger=ledger, improver=backend)

    with pytest.raises(RuntimeError, match="backend failed"):
        _propose(improver, tmp_path)

    assert ledger.entry("meta-call").status == "uncertain"
    with pytest.raises(BudgetConflict, match="uncertain"):
        _propose(improver, tmp_path)
    assert len(backend.calls) == 1


def test_missing_usage_marks_call_uncertain(tmp_path: Path) -> None:
    ledger, _ = _ledger(tmp_path)
    backend = RecordingImprover(
        ledger=ledger,
        outcome=SimpleNamespace(proposal=_proposal(), usage=None),
    )
    improver = _budgeted_improver(ledger=ledger, improver=backend)

    with pytest.raises(RuntimeError, match="usage"):
        _propose(improver, tmp_path)

    assert ledger.entry("meta-call").status == "uncertain"


def test_out_of_envelope_usage_remains_uncertain(tmp_path: Path) -> None:
    ledger, _ = _ledger(tmp_path)
    backend = RecordingImprover(
        ledger=ledger,
        outcome=ImprovementOutcome(
            proposal=_proposal(),
            usage=TokenUsage(
                input_tokens=1_001,
                cached_input_tokens=0,
                output_tokens=500,
            ),
        ),
    )
    improver = _budgeted_improver(ledger=ledger, improver=backend)

    with pytest.raises(BudgetConflict, match="exceeds"):
        _propose(improver, tmp_path)

    assert ledger.entry("meta-call").status == "uncertain"


def test_budget_exhaustion_stops_before_backend_invocation(tmp_path: Path) -> None:
    ledger, _ = _ledger(tmp_path, max_usd="0.009")
    backend = RecordingImprover(
        ledger=ledger,
        outcome=ImprovementOutcome(
            proposal=_proposal(),
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        ),
    )
    improver = _budgeted_improver(ledger=ledger, improver=backend)

    with pytest.raises(SpendLimitReached):
        _propose(improver, tmp_path)

    assert backend.calls == []


def test_construction_recovers_stale_inflight_as_uncertain(tmp_path: Path) -> None:
    ledger, _ = _ledger(tmp_path)
    ledger.reserve(
        call_id="meta-call",
        model="meta-exact",
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )
    ledger.mark_inflight(call_id="meta-call")
    backend = RecordingImprover(
        ledger=ledger,
        outcome=ImprovementOutcome(
            proposal=_proposal(),
            usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
        ),
    )

    _budgeted_improver(ledger=ledger, improver=backend)

    assert ledger.entry("meta-call").status == "uncertain"
    assert backend.calls == []


class BlockingImprover(RecordingImprover):
    def __init__(self, *, ledger: SqliteBudgetLedger) -> None:
        super().__init__(
            ledger=ledger,
            outcome=ImprovementOutcome(
                proposal=_proposal(),
                usage=TokenUsage(input_tokens=1, cached_input_tokens=0, output_tokens=1),
            ),
        )
        self.entered = Event()
        self.release = Event()

    def propose(self, **kwargs: object) -> object:
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("test did not release backend")
        return super().propose(**kwargs)


def test_two_callers_cannot_invoke_the_same_reserved_call(tmp_path: Path) -> None:
    ledger, _ = _ledger(tmp_path)
    backend = BlockingImprover(ledger=ledger)
    improver = _budgeted_improver(ledger=ledger, improver=backend)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_propose, improver, tmp_path)
        assert backend.entered.wait(timeout=5)
        try:
            with pytest.raises(BudgetConflict, match="inflight"):
                _propose(improver, tmp_path)
        finally:
            backend.release.set()
        assert first.result(timeout=5) == _proposal()

    assert len(backend.calls) == 1
