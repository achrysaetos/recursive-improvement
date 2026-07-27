"""Compact, editable coding-agent control loop."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from jinja2 import StrictUndefined, Template, TemplateError

from .actions import ActionFormatError, parse_bash_action
from .contracts import (
    CommandResult,
    EnvironmentPort,
    Message,
    ModelPort,
    RunResult,
)

SUBMISSION_COMMAND = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
DEFAULT_SYSTEM_TEMPLATE = """\
You are a coding agent working inside an isolated repository.
Respond with exactly one JSON object containing exactly one string field:
{"command":"..."}
Do not use Markdown or include any other text.
Each command executes in a fresh shell; working-directory and environment
changes do not persist between calls.
When the task is complete, use exactly this command:
{"command":"echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}
"""
DEFAULT_TASK_TEMPLATE = """\
Please solve this issue:

{{ task }}

Inspect the repository, make the smallest correct change, and verify it.
"""
DEFAULT_FORMAT_ERROR_TEMPLATE = """\
Format error ({{ error_code }}): {{ error }}
Respond with exactly one JSON object containing one non-empty `command` string.
"""
DEFAULT_OBSERVATION_TEMPLATE = """\
{% if exception_info %}<exception>{{ exception_info }}</exception>
{% endif %}<returncode>{{ returncode }}</returncode>
{% if truncated %}<warning>Command output was truncated.</warning>
<output_head>{{ output_head }}</output_head>
<elided_chars>{{ elided_chars }}</elided_chars>
<output_tail>{{ output_tail }}</output_tail>
{% else %}<output>{{ output }}</output>
{% endif %}"""


@dataclass(frozen=True, slots=True)
class OrganismConfig:
    max_consecutive_format_errors: int = 3
    max_output_chars: int = 10_000
    system_template: str = DEFAULT_SYSTEM_TEMPLATE
    task_template: str = DEFAULT_TASK_TEMPLATE
    format_error_template: str = DEFAULT_FORMAT_ERROR_TEMPLATE
    observation_template: str = DEFAULT_OBSERVATION_TEMPLATE

    def __post_init__(self) -> None:
        if self.max_consecutive_format_errors < 1:
            raise ValueError("max_consecutive_format_errors must be positive")
        if self.max_output_chars < 2:
            raise ValueError("max_output_chars must be at least 2")


class PromptRenderError(ValueError):
    """An editable prompt could not be rendered with its declared context."""


def _render(template: str, variables: Mapping[str, object]) -> str:
    try:
        return Template(template, undefined=StrictUndefined).render(**variables)
    except TemplateError as error:
        raise PromptRenderError(str(error)) from error


def _render_observation(
    *,
    result: CommandResult,
    config: OrganismConfig,
    template_vars: Mapping[str, object],
) -> str:
    output = result.output
    truncated = len(output) > config.max_output_chars
    head_chars = config.max_output_chars // 2
    tail_chars = config.max_output_chars - head_chars
    variables: dict[str, object] = {
        **template_vars,
        "returncode": result.returncode,
        "exception_info": result.exception_info,
        "truncated": truncated,
        "output": output if not truncated else "",
        "output_head": output[:head_chars] if truncated else "",
        "output_tail": output[-tail_chars:] if truncated else "",
        "elided_chars": len(output) - config.max_output_chars if truncated else 0,
    }
    return _render(config.observation_template, variables)


class OrganismAgent:
    def __init__(
        self,
        *,
        model: ModelPort,
        environment: EnvironmentPort,
        config: OrganismConfig | None = None,
    ) -> None:
        self.model = model
        self.environment = environment
        self.config = config or OrganismConfig()

    def run(
        self,
        task: str,
        *,
        template_vars: Mapping[str, object] | None = None,
    ) -> RunResult:
        prompt_variables = {**(template_vars or {}), "task": task}
        messages = [
            Message(
                role="system",
                content=_render(self.config.system_template, prompt_variables),
            ),
            Message(
                role="user",
                content=_render(self.config.task_template, prompt_variables),
            ),
        ]
        model_calls = 0
        consecutive_format_errors = 0

        while True:
            response = self.model.query(tuple(messages))
            model_calls += 1
            try:
                action = parse_bash_action(response)
            except ActionFormatError as error:
                consecutive_format_errors += 1
                messages.append(
                    Message(
                        role="user",
                        content=_render(
                            self.config.format_error_template,
                            {
                                **prompt_variables,
                                "error_code": error.code,
                                "error": str(error),
                                "finish_reason": response.finish_reason,
                            },
                        ),
                    )
                )
                if consecutive_format_errors >= self.config.max_consecutive_format_errors:
                    messages.append(Message(role="exit", content="Repeated format errors."))
                    return RunResult(
                        exit_status="repeated_format_error",
                        submission="",
                        messages=tuple(messages),
                        model_calls=model_calls,
                    )
                continue
            messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )
            command = action.command
            command_result = self.environment.execute(command)
            consecutive_format_errors = 0
            if command.strip() == SUBMISSION_COMMAND and command_result.returncode == 0:
                lines = command_result.output.lstrip().splitlines(keepends=True)
                if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
                    submission = "".join(lines[1:])
                    messages.append(Message(role="exit", content=submission))
                    return RunResult(
                        exit_status="submitted",
                        submission=submission,
                        messages=tuple(messages),
                        model_calls=model_calls,
                    )
            messages.append(
                Message(
                    role="tool",
                    content=_render_observation(
                        result=command_result,
                        config=self.config,
                        template_vars=prompt_variables,
                    ),
                    tool_call_id=action.tool_call_id,
                )
            )
