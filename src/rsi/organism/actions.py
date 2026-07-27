"""Parse the organism's single provider-neutral bash tool."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from .contracts import ModelResponse

FormatErrorCode = Literal[
    "missing_tool_call",
    "multiple_tool_calls",
    "unknown_tool",
    "malformed_arguments",
    "missing_command",
    "invalid_command",
    "missing_tool_call_id",
]


class ActionFormatError(ValueError):
    """The model response did not contain one executable bash action."""

    def __init__(self, code: FormatErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ShellAction:
    command: str
    tool_call_id: str


def parse_bash_action(response: ModelResponse) -> ShellAction:
    if not response.tool_calls:
        raise ActionFormatError(
            "missing_tool_call",
            "No tool call was provided; respond with exactly one bash tool call.",
        )
    if len(response.tool_calls) != 1:
        raise ActionFormatError(
            "multiple_tool_calls",
            "Multiple tool calls were provided; respond with exactly one bash tool call.",
        )
    tool_call = response.tool_calls[0]
    if tool_call.name != "bash":
        raise ActionFormatError(
            "unknown_tool",
            f"Unknown tool {tool_call.name!r}; only the bash tool is available.",
        )
    if not tool_call.id.strip():
        raise ActionFormatError(
            "missing_tool_call_id",
            "The bash tool call is missing its correlation id.",
        )
    try:
        arguments = json.loads(tool_call.arguments)
    except json.JSONDecodeError as error:
        raise ActionFormatError(
            "malformed_arguments",
            f"The bash tool arguments are not valid JSON: {error.msg}.",
        ) from error
    if not isinstance(arguments, dict):
        raise ActionFormatError(
            "malformed_arguments",
            "The bash tool arguments must be a JSON object.",
        )
    if "command" not in arguments:
        raise ActionFormatError(
            "missing_command",
            "The bash tool arguments must contain a command.",
        )
    command = arguments["command"]
    if not isinstance(command, str) or not command.strip():
        raise ActionFormatError(
            "invalid_command",
            "The bash command must be a non-empty string.",
        )
    return ShellAction(
        command=command,
        tool_call_id=tool_call.id,
    )
