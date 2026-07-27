"""Entrypoint and fixed runtime ports for one untrusted solve container."""

from __future__ import annotations

import argparse
import difflib
import importlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import TextIO, cast

from rsi.ports import (
    CommandResult,
    EnvironmentPort,
    Message,
    ModelPort,
    ModelResponse,
    ToolCall,
)

_GATEWAY_URL = "http://gateway:8080/query"
_IGNORED_DIRECTORY_NAMES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
}
_MAX_GATEWAY_RESPONSE_BYTES = 1_048_576
_ACTION_PROTOCOL_MESSAGE = {
    "role": "system",
    "content": (
        "The only available action is a fresh-shell bash command. "
        "Respond with exactly one JSON object containing exactly one "
        'string field: {"command":"..."}. Do not use Markdown.'
    ),
}


class ContainerInputError(ValueError):
    """A mounted solve input violates the fixed container contract."""


class GatewayProtocolError(RuntimeError):
    """The trusted gateway returned a malformed provider-neutral response."""


type GatewayTransport = Callable[
    [str, str, Mapping[str, object]],
    Mapping[str, object],
]


class GatewayModelPort(ModelPort):
    """Translate the editable agent's linear history to the narrow HTTP gateway."""

    def __init__(
        self,
        *,
        url: str,
        run_id: str,
        token: str,
        max_output_tokens: int,
        transport: GatewayTransport | None = None,
    ) -> None:
        if url != _GATEWAY_URL:
            raise ValueError("gateway URL must be the fixed internal endpoint")
        if not run_id:
            raise ValueError("run_id must not be empty")
        if len(token) != 64 or any(character not in "0123456789abcdef" for character in token):
            raise ValueError("run token must be lowercase 64-hex")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive strict integer")
        self._url = url
        self._run_id = run_id
        self._token = token
        self._max_output_tokens = max_output_tokens
        self._transport = transport or _post_gateway_json
        self._call_seq = 0

    def query(self, messages: Sequence[Message]) -> ModelResponse:
        if not messages:
            raise ValueError("messages must not be empty")
        call_seq = self._call_seq + 1
        payload: dict[str, object] = {
            "run_id": self._run_id,
            "call_seq": call_seq,
            "messages": [
                _ACTION_PROTOCOL_MESSAGE,
                *(_gateway_message(message) for message in messages),
            ],
            "max_output_tokens": self._max_output_tokens,
        }
        result = self._transport(self._url, self._token, payload)
        if set(result) != {"call_seq", "content", "usage"}:
            raise GatewayProtocolError("gateway response fields do not match the contract")
        if result["call_seq"] != call_seq:
            raise GatewayProtocolError("gateway response sequence does not match")
        content = result["content"]
        if not isinstance(content, str):
            raise GatewayProtocolError("gateway response content must be a string")
        _validate_usage(result["usage"])
        self._call_seq = call_seq
        try:
            action = _parse_action_content(content)
        except GatewayProtocolError:
            return ModelResponse(
                content=content,
                tool_calls=(),
                finish_reason="invalid_action",
            )
        return ModelResponse(
            content=content,
            tool_calls=(
                ToolCall(
                    id=f"gateway-call-{call_seq}",
                    name="bash",
                    arguments=json.dumps(
                        {"command": action},
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                ),
            ),
            finish_reason="stop",
        )


class FreshShellEnvironment(EnvironmentPort):
    """Execute each agent action in a fresh shell with a credential-free env."""

    def __init__(
        self,
        *,
        workspace: Path,
        timeout_seconds: float = 60.0,
        output_limit_bytes: int = 262_144,
    ) -> None:
        if timeout_seconds <= 0 or output_limit_bytes <= 0:
            raise ValueError("shell limits must be positive")
        self._workspace = workspace
        self._timeout_seconds = timeout_seconds
        self._output_limit_bytes = output_limit_bytes

    def execute(self, command: str) -> CommandResult:
        if not command.strip() or "\x00" in command:
            return CommandResult(
                output="",
                returncode=2,
                exception_info="invalid shell command",
            )
        environment = {
            "HOME": "/tmp/home",
            "LANG": "C.UTF-8",
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONNOUSERSITE": "1",
        }
        try:
            completed = subprocess.run(  # noqa: S603 - the agent explicitly controls this shell
                ("/bin/bash", "--noprofile", "--norc", "-lc", command),
                cwd=self._workspace,
                env=environment,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            output = _bounded_output(
                error.stdout or b"",
                error.stderr or b"",
                self._output_limit_bytes,
            )
            return CommandResult(
                output=output,
                returncode=124,
                exception_info="command timed out",
            )
        output = _bounded_output(
            completed.stdout,
            completed.stderr,
            self._output_limit_bytes,
        )
        return CommandResult(output=output, returncode=completed.returncode)


def copy_task_tree(source: Path, destination: Path) -> None:
    """Copy a read-only task mount to a new writable workspace."""

    source = source.resolve(strict=True)
    if not source.is_dir():
        raise ContainerInputError("task source must be a directory")
    _validate_tree(source)
    unresolved_destination = destination.expanduser()
    if unresolved_destination.is_symlink():
        raise ContainerInputError("workspace must not be a symlink")
    if unresolved_destination.exists() and any(unresolved_destination.iterdir()):
        raise ContainerInputError("workspace must be empty")
    unresolved_destination.mkdir(parents=True, exist_ok=True)
    try:
        for entry in source.iterdir():
            target = unresolved_destination / entry.name
            if entry.is_dir():
                shutil.copytree(entry, target, symlinks=False)
            else:
                shutil.copy2(entry, target, follow_symlinks=False)
    except Exception:
        for entry in unresolved_destination.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
        raise
    for path in (unresolved_destination, *unresolved_destination.rglob("*")):
        mode = path.stat().st_mode
        if path.is_dir():
            path.chmod(mode | stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        elif path.is_file():
            path.chmod(mode | stat.S_IRUSR | stat.S_IWUSR)


def export_unified_patch(baseline: Path, workspace: Path) -> str:
    """Export a Git-applicable text patch without exposing repository metadata."""

    baseline = baseline.resolve(strict=True)
    workspace = workspace.resolve(strict=True)
    _validate_tree(baseline)
    _validate_tree(workspace)
    _prune_runtime_artifacts(workspace)
    _require_text_tree(baseline)
    _require_text_tree(workspace)
    baseline_files = _text_files(baseline)
    workspace_files = _text_files(workspace)
    chunks: list[str] = []
    for relative in sorted(set(baseline_files) | set(workspace_files)):
        before = baseline_files.get(relative)
        after = workspace_files.get(relative)
        if before == after:
            continue
        chunks.append(f"diff --git a/{relative} b/{relative}\n")
        if before is None:
            chunks.append("new file mode 100644\n")
            from_name = "/dev/null"
            to_name = f"b/{relative}"
            before_lines: list[str] = []
            after_lines = cast(str, after).splitlines(keepends=True)
        elif after is None:
            chunks.append("deleted file mode 100644\n")
            from_name = f"a/{relative}"
            to_name = "/dev/null"
            before_lines = before.splitlines(keepends=True)
            after_lines = []
        else:
            from_name = f"a/{relative}"
            to_name = f"b/{relative}"
            before_lines = before.splitlines(keepends=True)
            after_lines = after.splitlines(keepends=True)
        delta = difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=from_name,
            tofile=to_name,
            lineterm="\n",
        )
        chunks.extend(_normalize_diff_line(line) for line in delta)
    return "".join(chunks)


def run_solve(
    *,
    task_source: Path,
    workspace: Path,
    organism_path: Path,
    gateway_url: str,
    run_id: str,
    run_token: str,
    max_output_tokens: int,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Run one organism and write only its exported task patch to stdout."""

    copy_task_tree(task_source, workspace)
    with _load_organism(organism_path) as module:
        agent_type = getattr(module, "OrganismAgent", None)
        if not isinstance(agent_type, type):
            raise ContainerInputError("organism must expose an OrganismAgent class")
        model = GatewayModelPort(
            url=gateway_url,
            run_id=run_id,
            token=run_token,
            max_output_tokens=max_output_tokens,
        )
        environment = FreshShellEnvironment(workspace=workspace)
        agent = agent_type(model=model, environment=environment)
        readme = workspace / "README.md"
        task = (
            readme.read_text(encoding="utf-8") if readme.is_file() else "Solve the repository task."
        )
        result = agent.run(task)
        if getattr(result, "exit_status", None) != "submitted":
            stderr.write("organism did not submit a completed solution\n")
            return 3
        stdout.write(export_unified_patch(task_source, workspace))
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rsi-solve")
    parser.add_argument("--task-source", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--organism", type=Path, required=True)
    parser.add_argument("--patch-stdout", action="store_true", required=True)
    arguments = parser.parse_args(argv)
    try:
        gateway_url = os.environ.pop("RSI_GATEWAY_URL")
        run_id = os.environ.pop("RSI_RUN_ID")
        run_token = os.environ.pop("RSI_RUN_TOKEN")
        max_output_tokens = int(os.environ.pop("RSI_CALL_OUTPUT_TOKENS"))
        return run_solve(
            task_source=arguments.task_source,
            workspace=arguments.workspace,
            organism_path=arguments.organism,
            gateway_url=gateway_url,
            run_id=run_id,
            run_token=run_token,
            max_output_tokens=max_output_tokens,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
    except (ContainerInputError, GatewayProtocolError, KeyError, OSError, ValueError) as error:
        sys.stderr.write(f"solve container rejected input: {error}\n")
        return 2


@contextmanager
def _load_organism(path: Path) -> Iterator[ModuleType]:
    path = path.resolve(strict=True)
    if not path.is_file() or path.is_symlink() or path.suffix != ".py":
        raise ContainerInputError("organism path must be one regular Python file")
    package_root = path.parent
    _validate_tree(package_root)
    package_init = package_root / "__init__.py"
    if path.name != "agent.py" or not package_init.is_file():
        raise ContainerInputError("organism must be a package containing __init__.py and agent.py")
    package_name = "rsi.organism"
    package_spec = importlib.util.spec_from_file_location(
        package_name,
        package_init,
        submodule_search_locations=[str(package_root)],
    )
    if package_spec is None or package_spec.loader is None:
        raise ContainerInputError("organism package could not be loaded")
    parent_name, _, attribute_name = package_name.rpartition(".")
    parent = importlib.import_module(parent_name)
    missing_attribute = object()
    saved_parent_attribute = getattr(parent, attribute_name, missing_attribute)
    saved = {
        module_name: module
        for module_name, module in tuple(sys.modules.items())
        if module_name == package_name or module_name.startswith(f"{package_name}.")
    }
    for module_name in saved:
        sys.modules.pop(module_name, None)
    package = importlib.util.module_from_spec(package_spec)
    sys.modules[package_name] = package
    setattr(parent, attribute_name, package)
    try:
        package_spec.loader.exec_module(package)
        module = importlib.import_module(f"{package_name}.agent")
        yield module
    finally:
        for module_name in tuple(sys.modules):
            if module_name == package_name or module_name.startswith(f"{package_name}."):
                sys.modules.pop(module_name, None)
        sys.modules.update(saved)
        if saved_parent_attribute is missing_attribute:
            parent.__dict__.pop(attribute_name, None)
        else:
            setattr(parent, attribute_name, saved_parent_attribute)


def _gateway_message(message: Message) -> dict[str, str]:
    if message.role in {"system", "user"}:
        return {"role": message.role, "content": message.content}
    if message.role == "assistant":
        if message.tool_calls:
            content = json.dumps(
                {
                    "tool_calls": [
                        {
                            "arguments": call.arguments,
                            "id": call.id,
                            "name": call.name,
                        }
                        for call in message.tool_calls
                    ]
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        else:
            content = message.content
        return {"role": "assistant", "content": content or "(empty assistant response)"}
    if message.role == "tool":
        identifier = message.tool_call_id or "unknown"
        return {
            "role": "user",
            "content": f'<tool_response id="{identifier}">{message.content}</tool_response>',
        }
    raise ValueError(f"message role cannot be sent to the gateway: {message.role}")


def _post_gateway_json(
    url: str,
    token: str,
    payload: Mapping[str, object],
) -> Mapping[str, object]:
    document = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=document,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=90) as response:
            raw = response.read(_MAX_GATEWAY_RESPONSE_BYTES + 1)
    except urllib.error.URLError as error:
        raise GatewayProtocolError("gateway request failed") from error
    if len(raw) > _MAX_GATEWAY_RESPONSE_BYTES:
        raise GatewayProtocolError("gateway response exceeded its size limit")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GatewayProtocolError("gateway returned malformed JSON") from error
    if not isinstance(value, dict):
        raise GatewayProtocolError("gateway response must be an object")
    return cast(Mapping[str, object], value)


def _parse_action_content(content: str) -> str:
    try:
        value = json.loads(content, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, ValueError) as error:
        raise GatewayProtocolError("model content is not a strict action object") from error
    if not isinstance(value, dict) or set(value) != {"command"}:
        raise GatewayProtocolError("model action fields do not match the contract")
    command = value["command"]
    if not isinstance(command, str) or not command.strip() or "\x00" in command:
        raise GatewayProtocolError("model action command is invalid")
    return command


def _validate_usage(value: object) -> None:
    if not isinstance(value, dict) or set(value) != {
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
    }:
        raise GatewayProtocolError("gateway usage fields do not match the contract")
    counts = tuple(value[key] for key in ("input_tokens", "cached_input_tokens", "output_tokens"))
    if any(type(count) is not int or count < 0 for count in counts):
        raise GatewayProtocolError("gateway usage counts are invalid")
    if cast(int, counts[1]) > cast(int, counts[0]):
        raise GatewayProtocolError("cached input usage exceeds total input usage")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _validate_tree(root: Path) -> None:
    for path in (root, *root.rglob("*")):
        metadata = path.lstat()
        if stat.S_ISLNK(metadata.st_mode):
            raise ContainerInputError(f"tree contains a symlink: {path}")
        if not (stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode)):
            raise ContainerInputError(f"tree contains a special file: {path}")
        if path.name == ".git":
            raise ContainerInputError("tree contains forbidden Git metadata")


def _prune_runtime_artifacts(root: Path) -> None:
    for directory in sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_dir() and path.name in _IGNORED_DIRECTORY_NAMES
        ),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        shutil.rmtree(directory)
    for path in root.rglob("*.py[co]"):
        if path.is_file():
            path.unlink()


def _require_text_tree(root: Path) -> None:
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if any(character.isspace() or character == "\\" for character in relative):
            raise ContainerInputError("task patch paths must not contain whitespace or backslashes")
        raw = path.read_bytes()
        if b"\x00" in raw:
            raise ContainerInputError(f"binary task artifact cannot be exported: {relative}")
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ContainerInputError(
                f"non-UTF-8 task artifact cannot be exported: {relative}"
            ) from error


def _text_files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in root.rglob("*")
        if path.is_file()
    }


def _normalize_diff_line(line: str) -> str:
    if line.endswith("\n"):
        return line
    return line + "\n\\ No newline at end of file\n"


def _bounded_output(stdout: bytes, stderr: bytes, limit: int) -> str:
    combined = stdout + (b"\n" if stdout and stderr else b"") + stderr
    if len(combined) <= limit:
        return combined.decode("utf-8", errors="replace")
    marker = b"\n[command output truncated]\n"
    available = max(0, limit - len(marker))
    head = available // 2
    tail = available - head
    return (combined[:head] + marker + combined[-tail:]).decode(
        "utf-8",
        errors="replace",
    )


if __name__ == "__main__":  # pragma: no cover - console-script path
    raise SystemExit(main())
