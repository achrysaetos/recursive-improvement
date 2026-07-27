from __future__ import annotations

import pytest

from rsi.organism import (
    ActionFormatError,
    ModelResponse,
    ToolCall,
    parse_bash_action,
)


def test_parse_bash_action_returns_command_and_call_id() -> None:
    response = ModelResponse(
        content="Checking the repository.",
        tool_calls=(
            ToolCall(
                id="call-7",
                name="bash",
                arguments='{"command":"rg --files"}',
            ),
        ),
    )

    action = parse_bash_action(response)

    assert action.command == "rg --files"
    assert action.tool_call_id == "call-7"


def test_parse_bash_action_rejects_missing_tool_call() -> None:
    response = ModelResponse(content="I forgot to use a tool.", tool_calls=())

    with pytest.raises(ActionFormatError) as caught:
        parse_bash_action(response)

    assert caught.value.code == "missing_tool_call"


def test_parse_bash_action_rejects_more_than_one_tool_call() -> None:
    call = ToolCall(id="call-1", name="bash", arguments='{"command":"pwd"}')
    response = ModelResponse(content="Two at once.", tool_calls=(call, call))

    with pytest.raises(ActionFormatError) as caught:
        parse_bash_action(response)

    assert caught.value.code == "multiple_tool_calls"


def test_parse_bash_action_rejects_unknown_tool() -> None:
    response = ModelResponse(
        content="Using an unsupported tool.",
        tool_calls=(ToolCall(id="call-1", name="python", arguments='{"command":"print(1)"}'),),
    )

    with pytest.raises(ActionFormatError) as caught:
        parse_bash_action(response)

    assert caught.value.code == "unknown_tool"


@pytest.mark.parametrize(
    ("arguments", "expected_code"),
    [
        ("{", "malformed_arguments"),
        ("[]", "malformed_arguments"),
        ("{}", "missing_command"),
        ('{"command": 7}', "invalid_command"),
        ('{"command": "  "}', "invalid_command"),
    ],
)
def test_parse_bash_action_rejects_malformed_arguments(
    arguments: str,
    expected_code: str,
) -> None:
    response = ModelResponse(
        content="Malformed call.",
        tool_calls=(ToolCall(id="call-1", name="bash", arguments=arguments),),
    )

    with pytest.raises(ActionFormatError) as caught:
        parse_bash_action(response)

    assert caught.value.code == expected_code


def test_parse_bash_action_requires_tool_call_id() -> None:
    response = ModelResponse(
        content="Missing correlation id.",
        tool_calls=(ToolCall(id="", name="bash", arguments='{"command":"pwd"}'),),
    )

    with pytest.raises(ActionFormatError) as caught:
        parse_bash_action(response)

    assert caught.value.code == "missing_tool_call_id"
