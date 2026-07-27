"""Fixed OpenAI Responses API adapter used only by the trusted gateway."""

from __future__ import annotations

from typing import Protocol, cast

import httpx
from openai import OpenAI

from rsi.budget import TokenUsage
from rsi.gateway import ModelUpstream, UpstreamRequest, UpstreamResponse


class _ResponsesPort(Protocol):
    def create(self, **kwargs: object) -> object: ...


class OpenAIResponsesUpstream(ModelUpstream):
    """Provider adapter with no candidate-controlled endpoint, tools, or retries."""

    def __init__(self, *, api_key: str, timeout_seconds: float) -> None:
        if not api_key:
            raise ValueError("OpenAI API key must be supplied in trusted process memory")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        http_client = httpx.Client(
            timeout=timeout_seconds,
            trust_env=False,
            follow_redirects=False,
        )
        client = OpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
            http_client=http_client,
        )
        self._responses = cast(_ResponsesPort, client.responses)
        self._http_client: httpx.Client | None = http_client

    @classmethod
    def for_test(cls, responses: _ResponsesPort) -> OpenAIResponsesUpstream:
        """Construct around a deterministic fake without creating a network client."""

        instance = cls.__new__(cls)
        instance._responses = responses
        instance._http_client = None
        return instance

    def close(self) -> None:
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None

    def __enter__(self) -> OpenAIResponsesUpstream:
        return self

    def __exit__(self, *_error: object) -> None:
        self.close()

    def complete(self, request: UpstreamRequest) -> UpstreamResponse:
        response = self._responses.create(
            model=request.model,
            input=[
                {"role": message.role, "content": message.content} for message in request.messages
            ],
            max_output_tokens=request.max_output_tokens,
            reasoning={"effort": request.reasoning_effort},
            store=False,
            tools=[],
            parallel_tool_calls=False,
            truncation="disabled",
            extra_headers={"Idempotency-Key": request.idempotency_key},
        )
        if getattr(response, "status", None) != "completed":
            raise RuntimeError("OpenAI response did not complete")
        if getattr(response, "model", None) != request.model:
            raise RuntimeError("OpenAI response model differs from the frozen model ID")
        content = getattr(response, "output_text", None)
        if not isinstance(content, str):
            raise TypeError("OpenAI response has no normalized output text")
        raw_usage = getattr(response, "usage", None)
        if raw_usage is None:
            raise RuntimeError("OpenAI response has no exact usage")
        input_details = getattr(raw_usage, "input_tokens_details", None)
        if input_details is None:
            raise RuntimeError("OpenAI response has no cached-input usage details")
        usage = TokenUsage(
            input_tokens=_strict_token_count(
                getattr(raw_usage, "input_tokens", None),
                "input_tokens",
            ),
            cached_input_tokens=_strict_token_count(
                getattr(input_details, "cached_tokens", None),
                "cached_tokens",
            ),
            output_tokens=_strict_token_count(
                getattr(raw_usage, "output_tokens", None),
                "output_tokens",
            ),
        )
        return UpstreamResponse(content=content, usage=usage)


def _strict_token_count(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"OpenAI {name} must be a non-negative strict integer")
    return value
