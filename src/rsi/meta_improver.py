"""Durably budgeted orchestration for one Codex meta-improvement turn."""

from __future__ import annotations

from pathlib import Path

from rsi.budget import BudgetExhausted, TokenUsage
from rsi.codex_improver import CodexImprover
from rsi.evolution import SpendLimitReached
from rsi.models import ExperimentSpec, MutationProposal
from rsi.sqlite_budget import SqliteBudgetLedger

__all__ = ["BudgetedImprover"]


class BudgetedImprover:
    """Reserve, claim, execute, and settle a paid meta-improvement call."""

    def __init__(
        self,
        *,
        ledger: SqliteBudgetLedger,
        improver: CodexImprover,
        spec: ExperimentSpec,
        api_key: str,
    ) -> None:
        if not api_key:
            raise ValueError("API key must be supplied by the trusted process")
        self._ledger = ledger
        self._improver = improver
        self._spec = spec
        self._api_key = api_key
        self._ledger.recover_inflight()

    def propose(
        self,
        *,
        call_id: str,
        parent_id: int,
        parent_export: Path,
        development_results: dict[str, object],
        lineage_summary: list[dict[str, object]],
    ) -> MutationProposal:
        try:
            self._ledger.reserve(
                call_id=call_id,
                model=self._spec.meta_model,
                max_input_tokens=self._spec.meta_rollout_tokens,
                max_output_tokens=self._spec.meta_rollout_tokens,
            )
        except BudgetExhausted as error:
            raise SpendLimitReached(str(error)) from error

        self._ledger.mark_inflight(call_id=call_id)
        terminal_usage_settled = False

        def settle_terminal_usage(usage: TokenUsage) -> None:
            nonlocal terminal_usage_settled
            self._ledger.settle(call_id=call_id, usage=usage)
            terminal_usage_settled = True

        try:
            outcome = self._improver.propose(
                parent_id=parent_id,
                parent_export=parent_export,
                development_results=development_results,
                lineage_summary=lineage_summary,
                model=self._spec.meta_model,
                reasoning_effort=self._spec.meta_reasoning_effort,
                api_key=self._api_key,
                rollout_token_limit=self._spec.meta_rollout_tokens,
                terminal_usage_handler=settle_terminal_usage,
            )
            if not isinstance(outcome.usage, TokenUsage):
                raise RuntimeError("Codex completion has no exact token usage")
            if not isinstance(outcome.proposal, MutationProposal):
                raise RuntimeError("Codex completion has no validated mutation proposal")
            self._ledger.settle(call_id=call_id, usage=outcome.usage)
            return outcome.proposal
        except BaseException:
            if not terminal_usage_settled:
                self._ledger.mark_uncertain(call_id=call_id)
            raise
