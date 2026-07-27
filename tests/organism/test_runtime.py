from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from rsi.organism import (
    CommandResult,
    Message,
    ModelResponse,
    OrganismAgent,
    OrganismConfig,
    PromptRenderError,
    ToolCall,
)


def bash_response(command: str, *, call_id: str = "call-1") -> ModelResponse:
    return ModelResponse(
        content="I will run one command.",
        tool_calls=(
            ToolCall(
                id=call_id,
                name="bash",
                arguments=json.dumps({"command": command}),
            ),
        ),
    )


@dataclass
class ScriptedModel:
    responses: list[ModelResponse]
    histories: list[tuple[Message, ...]] = field(default_factory=list)

    def query(self, messages: Sequence[Message]) -> ModelResponse:
        self.histories.append(tuple(messages))
        return self.responses.pop(0)


@dataclass
class ScriptedEnvironment:
    results: list[CommandResult]
    commands: list[str] = field(default_factory=list)

    def execute(self, command: str) -> CommandResult:
        self.commands.append(command)
        return self.results.pop(0)


@pytest.mark.parametrize(
    ("format_errors", "output_chars"),
    [
        (0, 10_000),
        (3, 1),
    ],
)
def test_organism_config_rejects_nonfunctional_limits(
    format_errors: int,
    output_chars: int,
) -> None:
    with pytest.raises(ValueError):
        OrganismConfig(
            max_consecutive_format_errors=format_errors,
            max_output_chars=output_chars,
        )


def test_agent_completes_after_explicit_submission_command() -> None:
    model = ScriptedModel(
        [
            bash_response("python -m pytest", call_id="test"),
            bash_response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", call_id="submit"),
        ]
    )
    environment = ScriptedEnvironment(
        [
            CommandResult(output="1 passed\n", returncode=0),
            CommandResult(
                output="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nfixed parser.py\n",
                returncode=0,
            ),
        ]
    )

    result = OrganismAgent(model=model, environment=environment).run("Fix the parser regression.")

    assert result.exit_status == "submitted"
    assert result.submission == "fixed parser.py\n"
    assert result.model_calls == 2
    assert environment.commands == [
        "python -m pytest",
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    ]
    assert '{"command":"..."}' in model.histories[0][0].content
    assert "tool call" not in model.histories[0][0].content


def test_agent_stops_after_consecutive_format_error_cutoff() -> None:
    model = ScriptedModel(
        [
            ModelResponse(content="No action.", tool_calls=()),
            ModelResponse(content="Still no action.", tool_calls=()),
        ]
    )
    environment = ScriptedEnvironment([])

    result = OrganismAgent(
        model=model,
        environment=environment,
        config=OrganismConfig(max_consecutive_format_errors=2),
    ).run("Fix the issue.")

    assert result.exit_status == "repeated_format_error"
    assert result.submission == ""
    assert result.model_calls == 2
    assert environment.commands == []
    assert [message.role for message in result.messages[-3:]] == [
        "user",
        "user",
        "exit",
    ]


def test_clean_command_resets_consecutive_format_errors() -> None:
    model = ScriptedModel(
        [
            ModelResponse(content="No action.", tool_calls=()),
            bash_response("pwd", call_id="pwd"),
            ModelResponse(content="No action again.", tool_calls=()),
            bash_response(
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
                call_id="submit",
            ),
        ]
    )
    environment = ScriptedEnvironment(
        [
            CommandResult(output="/workspace\n", returncode=0),
            CommandResult(output="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", returncode=0),
        ]
    )

    result = OrganismAgent(
        model=model,
        environment=environment,
        config=OrganismConfig(max_consecutive_format_errors=2),
    ).run("Fix the issue.")

    assert result.exit_status == "submitted"
    assert result.model_calls == 4
    assert environment.commands == [
        "pwd",
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    ]


def test_format_correction_does_not_replay_unmatched_tool_call() -> None:
    model = ScriptedModel(
        [
            ModelResponse(
                content="Bad structured call.",
                tool_calls=(ToolCall(id="bad", name="unknown", arguments="{}"),),
            ),
            bash_response(
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
                call_id="submit",
            ),
        ]
    )
    environment = ScriptedEnvironment(
        [CommandResult(output="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", returncode=0)]
    )

    OrganismAgent(model=model, environment=environment).run("Repair validation.")

    correction_history = model.histories[1]
    assert [message.role for message in correction_history] == [
        "system",
        "user",
        "user",
    ]
    assert "unknown_tool" in correction_history[-1].content
    assert all(message.tool_calls == () for message in correction_history)


def test_model_receives_linear_history_with_tool_observation() -> None:
    model = ScriptedModel(
        [
            bash_response("python -m pytest", call_id="test"),
            bash_response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", call_id="submit"),
        ]
    )
    environment = ScriptedEnvironment(
        [
            CommandResult(output="2 passed\n", returncode=0),
            CommandResult(output="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", returncode=0),
        ]
    )

    OrganismAgent(model=model, environment=environment).run("Repair validation.")

    second_history = model.histories[1]
    assert [message.role for message in second_history] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert second_history[2].tool_calls[0].id == "test"
    assert second_history[3].tool_call_id == "test"
    assert "2 passed" in second_history[3].content


def test_long_command_output_is_truncated_head_and_tail() -> None:
    model = ScriptedModel(
        [
            bash_response("emit alphabet", call_id="alphabet"),
            bash_response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", call_id="submit"),
        ]
    )
    environment = ScriptedEnvironment(
        [
            CommandResult(output="abcdefghijklmnopqrstuvwxyz", returncode=0),
            CommandResult(output="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", returncode=0),
        ]
    )

    OrganismAgent(
        model=model,
        environment=environment,
        config=OrganismConfig(max_output_chars=10),
    ).run("Inspect output.")

    observation = model.histories[1][-1].content
    assert "<output_head>abcde</output_head>" in observation
    assert "<elided_chars>16</elided_chars>" in observation
    assert "<output_tail>vwxyz</output_tail>" in observation
    assert "fghijklmnopqrstu" not in observation


def test_initial_prompts_render_task_and_trusted_context() -> None:
    model = ScriptedModel(
        [bash_response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", call_id="submit")]
    )
    environment = ScriptedEnvironment(
        [CommandResult(output="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", returncode=0)]
    )
    config = OrganismConfig(
        system_template="Work only in {{ workspace }} on {{ architecture }}.",
        task_template="Issue: {{ task }}",
    )

    OrganismAgent(model=model, environment=environment, config=config).run(
        "Repair parsing.",
        template_vars={"workspace": "/workspace", "architecture": "arm64"},
    )

    first_history = model.histories[0]
    assert first_history[0].content == "Work only in /workspace on arm64."
    assert first_history[1].content == "Issue: Repair parsing."


def test_missing_prompt_variable_fails_before_model_query() -> None:
    model = ScriptedModel(
        [bash_response("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", call_id="submit")]
    )
    environment = ScriptedEnvironment([])
    config = OrganismConfig(system_template="Workspace: {{ missing }}")

    with pytest.raises(PromptRenderError):
        OrganismAgent(model=model, environment=environment, config=config).run("Repair parsing.")

    assert model.histories == []
    assert environment.commands == []
