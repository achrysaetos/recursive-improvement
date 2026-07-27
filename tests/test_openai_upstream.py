from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from rsi.budget import TokenUsage
from rsi.gateway import GatewayMessage, UpstreamRequest, UpstreamResponse
from rsi.openai_upstream import OpenAIResponsesUpstream


class FakeResponses:
    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        return self.response


def _request() -> UpstreamRequest:
    return UpstreamRequest(
        model="gpt-exact-2026-07-01",
        reasoning_effort="high",
        messages=(
            GatewayMessage(role="system", content="You are a coding agent."),
            GatewayMessage(role="user", content="Fix the failing test."),
        ),
        max_output_tokens=321,
        idempotency_key="a" * 64,
    )


def _response() -> object:
    return SimpleNamespace(
        status="completed",
        model="gpt-exact-2026-07-01",
        output_text="Use this patch.",
        usage=SimpleNamespace(
            input_tokens=120,
            input_tokens_details=SimpleNamespace(cached_tokens=40),
            output_tokens=50,
        ),
    )


def test_adapter_fixes_provider_policy_and_normalizes_exact_usage() -> None:
    responses = FakeResponses(_response())
    upstream = OpenAIResponsesUpstream.for_test(responses)

    result = upstream.complete(_request())

    assert result == UpstreamResponse(
        content="Use this patch.",
        usage=TokenUsage(
            input_tokens=120,
            cached_input_tokens=40,
            output_tokens=50,
        ),
    )
    assert responses.calls == [
        {
            "model": "gpt-exact-2026-07-01",
            "input": [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Fix the failing test."},
            ],
            "max_output_tokens": 321,
            "reasoning": {"effort": "high"},
            "store": False,
            "tools": [],
            "parallel_tool_calls": False,
            "truncation": "disabled",
            "extra_headers": {"Idempotency-Key": "a" * 64},
        }
    ]


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(
            status="incomplete",
            model="gpt-exact-2026-07-01",
            output_text="partial",
            usage=None,
        ),
        SimpleNamespace(
            status="completed",
            model="different-model",
            output_text="answer",
            usage=SimpleNamespace(
                input_tokens=1,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
                output_tokens=1,
            ),
        ),
        SimpleNamespace(
            status="completed",
            model="gpt-exact-2026-07-01",
            output_text="answer",
            usage=None,
        ),
        SimpleNamespace(
            status="completed",
            model="gpt-exact-2026-07-01",
            output_text=3,
            usage=SimpleNamespace(
                input_tokens=1,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
                output_tokens=1,
            ),
        ),
    ],
)
def test_adapter_rejects_non_final_or_non_normalized_responses(response: object) -> None:
    upstream = OpenAIResponsesUpstream.for_test(FakeResponses(response))

    with pytest.raises((RuntimeError, TypeError, ValueError)):
        upstream.complete(_request())


def test_production_constructor_requires_memory_only_key_and_positive_timeout() -> None:
    with pytest.raises(ValueError, match="API key"):
        OpenAIResponsesUpstream(api_key="", timeout_seconds=10)
    with pytest.raises(ValueError, match="timeout"):
        OpenAIResponsesUpstream(api_key="memory-only", timeout_seconds=0)
