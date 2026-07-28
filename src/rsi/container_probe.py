"""Offline activation-probe entrypoint for an editable organism package."""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path, PurePosixPath
from types import CodeType, ModuleType
from typing import TextIO, cast

from jinja2 import Environment, StrictUndefined, TemplateError

from rsi.ports import (
    CommandResult,
    Message,
    ModelResponse,
    ToolCall,
)

_PACKAGE_NAME = "rsi.organism"
_SUBMISSION_COMMAND = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_ACTION_COMMAND = "printf activation-probe"
_TASK_MARKER = "RSI_ACTIVATION_TASK_MARKER"
_PROMPT_VARIABLES: dict[str, object] = {
    "architecture": "arm64",
    "elided_chars": 7,
    "error": "scripted format error",
    "error_code": "missing_tool_call",
    "exception_info": "",
    "finish_reason": "stop",
    "output": "activation observation",
    "output_head": "activation",
    "output_tail": "observation",
    "returncode": 0,
    "task": _TASK_MARKER,
    "truncated": False,
    "workspace": "/workspace",
}
_CHILD_SUCCESS = "activation-child-ok\n"
_CHILD_IMPORT_FAILED = "activation-child-import-failed\n"
_CHILD_SCRIPT_FAILED = "activation-child-script-failed\n"
_PROBE_OBSERVATION_TEMPLATE = """\
{% if exception_info %}<exception>{{ exception_info }}</exception>
{% endif %}<returncode>{{ returncode }}</returncode>
{% if truncated %}<warning>Command output was truncated.</warning>
<output_head>{{ output_head }}</output_head>
<elided_chars>{{ elided_chars }}</elided_chars>
<output_tail>{{ output_tail }}</output_tail>
{% else %}<output>{{ output }}</output>
{% endif %}"""


class ProbeInputError(ValueError):
    """Trusted probe arguments or the mounted tree violate the contract."""


class _DiscardingTextIO(io.TextIOBase):
    def writable(self) -> bool:
        return True

    def write(self, value: str) -> int:
        return len(value)


class _ScriptedModel:
    def __init__(self, responses: Sequence[ModelResponse]) -> None:
        self._responses = list(responses)
        self.histories: list[tuple[Message, ...]] = []

    def query(self, messages: Sequence[Message]) -> ModelResponse:
        self.histories.append(tuple(messages))
        if not self._responses:
            raise RuntimeError("organism requested an unscripted model call")
        return self._responses.pop(0)


class _ScriptedEnvironment:
    def __init__(self) -> None:
        self.commands: list[str] = []

    def execute(self, command: str) -> CommandResult:
        self.commands.append(command)
        if command == _ACTION_COMMAND:
            return CommandResult(output="activation observation\n", returncode=0)
        if command == _SUBMISSION_COMMAND:
            return CommandResult(
                output=("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nactivation-probe-submission\n"),
                returncode=0,
            )
        return CommandResult(
            output="",
            returncode=127,
            exception_info="command is outside the activation script",
        )


def run_activation_probe(
    *,
    organism_path: Path,
    prompt_paths: tuple[str, ...],
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Run deterministic import, prompt, action, retry, and termination probes."""

    try:
        root, normalized_prompts = _validate_inputs(organism_path, prompt_paths)
    except (OSError, ProbeInputError) as error:
        stderr.write(f"activation probe rejected trusted input: {error}\n")
        return 2

    executable, all_sources_compile = _executable_line_inventory(root)
    rendered = _render_prompt_sources(root, normalized_prompts)
    imports_ok = False
    scripted_probe_ok = False
    if all_sources_compile:
        child = subprocess.run(
            (
                sys.executable,
                "-I",
                "-m",
                "rsi.container_probe",
                "--candidate-child",
                "--organism",
                str(organism_path),
            ),
            env=_fixed_environment(),
            text=True,
            capture_output=True,
            check=False,
        )
        imports_ok = (
            child.returncode == 0
            and child.stderr == ""
            and child.stdout in {_CHILD_SUCCESS, _CHILD_SCRIPT_FAILED}
        )
        scripted_probe_ok = child.returncode == 0 and child.stdout == _CHILD_SUCCESS

    document = {
        "covered_lines": {path: [] for path in sorted(executable)},
        "executable_lines": {path: sorted(lines) for path, lines in sorted(executable.items())},
        "imports_ok": imports_ok,
        "rendered_prompt_paths": sorted(rendered),
        "schema": 1,
        "scripted_probe_ok": scripted_probe_ok,
    }
    stdout.write(
        json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rsi-activation-probe")
    parser.add_argument("--organism", type=Path, required=True)
    parser.add_argument("--prompt-path", action="append", default=[])
    parser.add_argument("--candidate-child", action="store_true")
    arguments = parser.parse_args(argv)
    _replace_environment_with_fixed_values()
    if arguments.candidate_child:
        return _run_candidate_child(arguments.organism)
    return run_activation_probe(
        organism_path=arguments.organism,
        prompt_paths=tuple(arguments.prompt_path),
        stdout=sys.stdout,
        stderr=sys.stderr,
    )


def _replace_environment_with_fixed_values() -> None:
    os.environ.clear()
    os.environ.update(_fixed_environment())


def _fixed_environment() -> dict[str, str]:
    return {
        "HOME": "/tmp/home",
        "LANG": "C.UTF-8",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
    }


def _run_candidate_child(organism_path: Path) -> int:
    """Run candidate imports in a disposable interpreter, never the reporter."""

    sink = _DiscardingTextIO()
    status = _CHILD_IMPORT_FAILED
    try:
        with (
            redirect_stdout(sink),
            redirect_stderr(sink),
            _mounted_organism(organism_path) as module,
        ):
            status = _CHILD_SCRIPT_FAILED
            try:
                if _exercise_agent(module):
                    status = _CHILD_SUCCESS
            except BaseException:
                pass
    except BaseException:
        status = _CHILD_IMPORT_FAILED
    os.write(1, status.encode("ascii"))
    return 0


def _validate_inputs(
    organism_path: Path,
    prompt_paths: tuple[str, ...],
) -> tuple[Path, tuple[str, ...]]:
    if not organism_path.is_absolute() or organism_path.is_symlink():
        raise ProbeInputError("organism path must be an absolute regular file")
    organism_path = organism_path.resolve(strict=True)
    root = organism_path.parent
    if organism_path.name != "agent.py" or not organism_path.is_file():
        raise ProbeInputError("organism path must name agent.py")
    if not (root / "__init__.py").is_file():
        raise ProbeInputError("organism package must contain __init__.py")
    _validate_tree(root)
    normalized = tuple(_relative_path(path) for path in prompt_paths)
    if normalized != tuple(sorted(set(normalized))):
        raise ProbeInputError("prompt paths must be sorted and unique")
    for path in normalized:
        candidate = root / path
        if not candidate.is_file() or candidate.suffix != ".py":
            raise ProbeInputError("prompt paths must name regular Python source files")
    return root, normalized


def _validate_tree(root: Path) -> None:
    for path in (root, *root.rglob("*")):
        metadata = path.lstat()
        if stat.S_ISLNK(metadata.st_mode):
            raise ProbeInputError("organism tree contains a symlink")
        if not (stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode)):
            raise ProbeInputError("organism tree contains a special file")
        if path.name == ".git":
            raise ProbeInputError("organism tree contains Git metadata")


def _relative_path(raw: str) -> str:
    if not raw or "\\" in raw or any(ord(character) < 32 for character in raw):
        raise ProbeInputError("prompt path is unsafe")
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or path.as_posix() == ".":
        raise ProbeInputError("prompt path is unsafe")
    canonical = path.as_posix()
    if raw != canonical:
        raise ProbeInputError("prompt path must be canonical")
    return canonical


def _executable_line_inventory(root: Path) -> tuple[dict[str, set[int]], bool]:
    inventory: dict[str, set[int]] = {}
    compiled = True
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        try:
            code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except (OSError, SyntaxError, UnicodeError):
            inventory[relative] = set()
            compiled = False
            continue
        inventory[relative] = _code_lines(code)
    return inventory, compiled


def _code_lines(code: CodeType) -> set[int]:
    lines = {
        line_number
        for _start, _end, line_number in code.co_lines()
        if line_number is not None and line_number > 0
    }
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            lines.update(_code_lines(constant))
    return lines


def _render_prompt_sources(root: Path, prompt_paths: tuple[str, ...]) -> set[str]:
    rendered: set[str] = set()
    environment = Environment(undefined=StrictUndefined, autoescape=False)
    for relative in prompt_paths:
        try:
            tree = ast.parse((root / relative).read_text(encoding="utf-8"))
            strings = [
                node.value
                for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
            ]
            if not strings:
                continue
            for value in strings:
                environment.from_string(value).render(**_PROMPT_VARIABLES)
        except (OSError, SyntaxError, TemplateError, UnicodeError):
            continue
        rendered.add(relative)
    return rendered


@contextmanager
def _mounted_organism(path: Path) -> Iterator[ModuleType]:
    root = path.parent
    package_init = root / "__init__.py"
    saved = {
        name: module
        for name, module in tuple(sys.modules.items())
        if name == _PACKAGE_NAME or name.startswith(f"{_PACKAGE_NAME}.")
    }
    for name in saved:
        sys.modules.pop(name, None)
    package_spec = importlib.util.spec_from_file_location(
        _PACKAGE_NAME,
        package_init,
        submodule_search_locations=[str(root)],
    )
    if package_spec is None or package_spec.loader is None:
        raise ProbeInputError("organism package could not be loaded")
    package = importlib.util.module_from_spec(package_spec)
    sys.modules[_PACKAGE_NAME] = package
    try:
        package_spec.loader.exec_module(package)
        module = importlib.import_module(f"{_PACKAGE_NAME}.agent")
        yield module
    finally:
        for name in tuple(sys.modules):
            if name == _PACKAGE_NAME or name.startswith(f"{_PACKAGE_NAME}."):
                sys.modules.pop(name, None)
        sys.modules.update(saved)


def _exercise_agent(module: ModuleType) -> bool:
    agent_type = getattr(module, "OrganismAgent", None)
    if not isinstance(agent_type, type):
        return False
    if not _exercise_output_truncation(agent_type):
        return False
    action_model = _ScriptedModel(
        (
            _bash_response(_ACTION_COMMAND, "activation-action"),
            _bash_response(_SUBMISSION_COMMAND, "activation-submit"),
        )
    )
    action_environment = _ScriptedEnvironment()
    action_agent = agent_type(model=action_model, environment=action_environment)
    action_result = action_agent.run(
        _TASK_MARKER,
        template_vars={"architecture": "arm64", "workspace": "/workspace"},
    )
    if (
        getattr(action_result, "exit_status", None) != "submitted"
        or getattr(action_result, "submission", None) != "activation-probe-submission\n"
        or getattr(action_result, "model_calls", None) != 2
        or action_environment.commands != [_ACTION_COMMAND, _SUBMISSION_COMMAND]
        or len(action_model.histories) != 2
        or not any(_TASK_MARKER in message.content for message in action_model.histories[0])
    ):
        return False

    retry_model = _ScriptedModel(
        (
            ModelResponse(
                content="scripted missing action",
                tool_calls=(),
                finish_reason="stop",
            ),
            _bash_response(_SUBMISSION_COMMAND, "retry-submit"),
        )
    )
    retry_environment = _ScriptedEnvironment()
    retry_agent = agent_type(model=retry_model, environment=retry_environment)
    retry_result = retry_agent.run(
        _TASK_MARKER,
        template_vars={"architecture": "arm64", "workspace": "/workspace"},
    )
    return (
        getattr(retry_result, "exit_status", None) == "submitted"
        and getattr(retry_result, "model_calls", None) == 2
        and retry_environment.commands == [_SUBMISSION_COMMAND]
        and len(retry_model.histories) == 2
    )


def _exercise_output_truncation(agent_type: type[object]) -> bool:
    """Verify the immutable below/above-boundary output contract."""

    runtime_module = sys.modules.get(agent_type.__module__)
    if runtime_module is None:
        return False
    config_type = getattr(runtime_module, "OrganismConfig", None)
    render_observation = getattr(runtime_module, "_render_observation", None)
    result_type = getattr(runtime_module, "CommandResult", None)
    if (
        not isinstance(config_type, type)
        or not callable(render_observation)
        or not isinstance(result_type, type)
    ):
        return False
    config = config_type(observation_template=_PROBE_OBSERVATION_TEMPLATE)
    limit = getattr(config, "max_output_chars", None)
    if type(limit) is not int or limit not in {2_000, 5_000, 10_000, 20_000}:
        return False
    for output in ("b" * (limit - 1), "e" * limit):
        rendered = cast(
            str,
            render_observation(
                result=result_type(output=output, returncode=0),
                config=config,
                template_vars={},
            ),
        )
        expected = f"<returncode>0</returncode>\n<output>{output}</output>\n"
        if rendered != expected:
            return False
    long_output = "h" * (limit // 2) + "1234567" + "t" * (limit - limit // 2)
    long = cast(
        str,
        render_observation(
            result=result_type(output=long_output, returncode=0),
            config=config,
            template_vars={},
        ),
    )
    expected_long = (
        "<returncode>0</returncode>\n"
        "<warning>Command output was truncated.</warning>\n"
        f"<output_head>{'h' * (limit // 2)}</output_head>\n"
        "<elided_chars>7</elided_chars>\n"
        f"<output_tail>{'t' * (limit - limit // 2)}</output_tail>\n"
    )
    return long == expected_long


def _bash_response(command: str, call_id: str) -> ModelResponse:
    return ModelResponse(
        content="scripted activation action",
        tool_calls=(
            ToolCall(
                id=call_id,
                name="bash",
                arguments=json.dumps(
                    {"command": command},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            ),
        ),
        finish_reason="stop",
    )


if __name__ == "__main__":  # pragma: no cover - container module path
    raise SystemExit(main())
