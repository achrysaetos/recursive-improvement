from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from rsi.candidate_usage import CandidateUsageAccounting
from rsi.models import ResourceLimits
from rsi.sqlite_budget import SqliteBudgetLedger


@pytest.fixture
def live_module() -> ModuleType:
    path = Path(__file__).parent / "live" / "test_live_containment.py"
    spec = importlib.util.spec_from_file_location("live_containment_contract", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "values",
    (
        {},
        {
            "RSI_LIVE_SOLVE_IMAGE": "local/rsi-solve:latest",
            "RSI_LIVE_GATEWAY_IMAGE": "sha256:" + "2" * 64,
            "RSI_LIVE_SCORE_IMAGE": "sha256:" + "3" * 64,
        },
    ),
)
def test_enabled_live_gate_fails_instead_of_skipping_invalid_image_ids(
    live_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    values: dict[str, str],
) -> None:
    monkeypatch.setenv("RSI_RUN_LIVE_DOCKER", "1")
    for name in (
        "RSI_LIVE_SOLVE_IMAGE",
        "RSI_LIVE_GATEWAY_IMAGE",
        "RSI_LIVE_SCORE_IMAGE",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(pytest.fail.Exception, match="operator must supply"):
        live_module._images()


def test_live_usage_context_uses_production_durable_accounting(
    live_module: ModuleType,
    tmp_path: Path,
) -> None:
    images = {
        "solve": "sha256:" + "1" * 64,
        "gateway": "sha256:" + "2" * 64,
        "score": "sha256:" + "3" * 64,
    }
    limits = ResourceLimits(
        cpus=1,
        memory_mib=256,
        disk_mib=64,
        pids=16,
        wall_seconds=8,
        output_bytes=4096,
        model_calls=1,
        model_output_tokens=128,
    )

    context = live_module._usage_context(tmp_path, images=images, limits=limits)

    assert isinstance(context.accounting, CandidateUsageAccounting)
    assert isinstance(context.ledger, SqliteBudgetLedger)
    reservation_call_id = context.accounting.reserve_run(
        manifest_hash=context.manifest_hash,
        run_id="contract-run",
        model="candidate-exact",
        max_calls=limits.model_calls,
        max_output_tokens=limits.model_output_tokens,
    )
    reservation = context.ledger.entry(reservation_call_id).reservation
    context.accounting.mark_run_inflight(reservation_call_id=reservation_call_id)
    context.accounting.mark_run_uncertain(reservation_call_id=reservation_call_id)

    entry = context.ledger.entry(reservation_call_id)
    assert entry.status == "uncertain"
    assert entry.reservation.reserved_usd == reservation.reserved_usd
    assert context.ledger.committed_usd == reservation.reserved_usd
