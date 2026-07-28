"""Fixed Codex SDK adapter for proposing mutations in a disposable export."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Protocol, cast

from rsi.budget import TokenUsage
from rsi.models import MutationProposal, ReasoningEffort
from rsi.ports import ImprovementOutcome

_ENVIRONMENT_LOCK = threading.Lock()
_PINNED_CODEX_VERSION = "0.144.4"
__all__ = [
    "BackendResult",
    "CodexImprover",
    "CodexRunRequest",
    "PythonCodexBackend",
    "TerminalBackendError",
    "TokenUsage",
    "codex_sdk_config_overrides",
    "probe_codex_rollout_budget",
    "render_codex_config",
]


@dataclass(frozen=True, slots=True)
class BackendResult:
    final_response: str
    usage: TokenUsage


@dataclass(frozen=True, slots=True)
class CodexRunRequest:
    workspace: Path
    codex_home: Path
    model: str
    reasoning_effort: ReasoningEffort
    prompt: str
    output_schema: dict[str, object]
    api_key: str
    launch_environment: dict[str, str]
    rollout_token_limit: int

    def __post_init__(self) -> None:
        _require_positive_rollout_limit(self.rollout_token_limit)


class TerminalBackendError(RuntimeError):
    """Backend failure after exact terminal usage was received."""

    def __init__(self, message: str, *, usage: TokenUsage) -> None:
        super().__init__(message)
        self.usage = usage


class CodexBackend(Protocol):
    def run(self, request: CodexRunRequest) -> BackendResult: ...


class CodexImprover:
    """Run one structured meta-improvement turn and discard all Codex state."""

    def __init__(self, *, backend: CodexBackend, homes_root: Path) -> None:
        self.backend = backend
        self.homes_root = homes_root

    def propose(
        self,
        *,
        parent_id: int,
        parent_export: Path,
        development_results: dict[str, object],
        lineage_summary: list[dict[str, object]],
        model: str,
        reasoning_effort: ReasoningEffort,
        api_key: str,
        rollout_token_limit: int,
        terminal_usage_handler: Callable[[TokenUsage], None] | None = None,
    ) -> ImprovementOutcome:
        if not api_key:
            raise ValueError("API key must be supplied by the trusted process")
        _require_positive_rollout_limit(rollout_token_limit)
        workspace = parent_export.resolve(strict=True)
        if not workspace.is_dir() or workspace.is_symlink():
            raise ValueError("parent_export must be a real directory")
        _validate_parent_export(workspace)
        self.homes_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f"parent-{parent_id}-",
            dir=self.homes_root,
        ) as temporary_home:
            codex_home = Path(temporary_home)
            (codex_home / "config.toml").write_text(
                render_codex_config(
                    workspace,
                    rollout_token_limit=rollout_token_limit,
                ),
                encoding="utf-8",
            )
            request = CodexRunRequest(
                workspace=workspace,
                codex_home=codex_home,
                model=model,
                reasoning_effort=reasoning_effort,
                prompt=_improvement_prompt(
                    parent_id=parent_id,
                    development_results=development_results,
                    lineage_summary=lineage_summary,
                ),
                output_schema=MutationProposal.model_json_schema(),
                api_key=api_key,
                launch_environment=_codex_launch_environment(codex_home),
                rollout_token_limit=rollout_token_limit,
            )
            try:
                result = self.backend.run(request)
            except TerminalBackendError as error:
                if terminal_usage_handler is not None:
                    terminal_usage_handler(error.usage)
                raise
            if terminal_usage_handler is not None:
                terminal_usage_handler(result.usage)
            proposal = MutationProposal.model_validate_json(result.final_response)
            if proposal.parent_id != parent_id:
                raise ValueError(
                    f"Codex returned parent {proposal.parent_id}, expected {parent_id}"
                )
            return ImprovementOutcome(proposal=proposal, usage=result.usage)


class PythonCodexBackend:
    """The exactly pinned `openai-codex` implementation."""

    def run(self, request: CodexRunRequest) -> BackendResult:
        try:
            from openai_codex import ApprovalMode, Codex, CodexConfig
            from openai_codex.types import JsonObject
            from openai_codex.types import ReasoningEffort as CodexReasoningEffort
        except ImportError as error:  # pragma: no cover - optional dependency guard
            raise RuntimeError(
                "Install the pinned Codex SDK with `uv sync --extra codex`"
            ) from error

        if not probe_codex_rollout_budget(request):
            raise RuntimeError(
                "Pinned Codex rollout-budget configuration was not accepted; "
                "paid composition is disabled"
            )
        config = CodexConfig(
            cwd=str(request.workspace),
            env=request.launch_environment,
            config_overrides=codex_sdk_config_overrides(request.rollout_token_limit),
        )
        effort = CodexReasoningEffort(request.reasoning_effort)
        with _temporary_process_environment(request.launch_environment):
            codex = Codex(config)
            codex.__enter__()
        try:
            codex.login_api_key(request.api_key)
            thread = codex.thread_start(
                cwd=str(request.workspace),
                model=request.model,
                config={"model_reasoning_effort": effort.value},
                approval_mode=ApprovalMode.deny_all,
            )
            result = thread.run(
                request.prompt,
                cwd=str(request.workspace),
                model=request.model,
                effort=effort,
                output_schema=cast(JsonObject, request.output_schema),
                approval_mode=ApprovalMode.deny_all,
            )
        finally:
            codex.__exit__(None, None, None)

        if result.usage is None:
            raise RuntimeError("Codex completed without token usage; spend cannot be settled")
        usage = result.usage.total
        terminal_usage = TokenUsage(
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            output_tokens=usage.output_tokens,
        )
        if result.final_response is None:
            raise TerminalBackendError(
                "Codex produced no structured response: "
                f"status={result.status}, error={result.error}",
                usage=terminal_usage,
            )
        return BackendResult(
            final_response=result.final_response,
            usage=terminal_usage,
        )


def codex_sdk_config_overrides(rollout_token_limit: int) -> tuple[str, ...]:
    """Return the highest-precedence hard-budget SDK overrides."""

    _require_positive_rollout_limit(rollout_token_limit)
    return (
        'cli_auth_credentials_store="ephemeral"',
        "features.rollout_budget.enabled=true",
        f"features.rollout_budget.limit_tokens={rollout_token_limit}",
        "features.rollout_budget.reminder_at_remaining_tokens=[]",
        "features.rollout_budget.prefill_token_weight=1.0",
        "features.rollout_budget.sampling_token_weight=1.0",
    )


def probe_codex_rollout_budget(request: CodexRunRequest) -> bool:
    """Offline release gate for the pinned SDK binary and effective config."""

    try:
        from codex_cli_bin import bundled_codex_path  # type: ignore[import-untyped]

        if (
            version("openai-codex") != _PINNED_CODEX_VERSION
            or version("openai-codex-cli-bin") != _PINNED_CODEX_VERSION
        ):
            return False
        codex_bin = bundled_codex_path()
        version_probe = subprocess.run(
            (str(codex_bin), "--version"),
            cwd=request.workspace,
            env=request.launch_environment,
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
        if (
            version_probe.returncode != 0
            or version_probe.stdout.strip() != f"codex-cli {_PINNED_CODEX_VERSION}"
        ):
            return False
        arguments = [str(codex_bin)]
        for override in codex_sdk_config_overrides(request.rollout_token_limit):
            arguments.extend(("--config", override))
        arguments.extend(("features", "list"))
        config_probe = subprocess.run(
            arguments,
            cwd=request.workspace,
            env=request.launch_environment,
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
    except (
        ImportError,
        OSError,
        PackageNotFoundError,
        subprocess.SubprocessError,
    ):
        return False
    return config_probe.returncode == 0 and any(
        line.split() == ["rollout_budget", "under", "development", "true"]
        for line in config_probe.stdout.splitlines()
    )


def render_codex_config(
    workspace: Path,
    *,
    rollout_token_limit: int,
) -> str:
    """Render the pinned runtime's least-privilege profile as deterministic TOML."""

    _require_positive_rollout_limit(rollout_token_limit)
    root = json.dumps(str(workspace.resolve(strict=True)))
    return f"""\
cli_auth_credentials_store = "ephemeral"
default_permissions = "mutation-only"
approval_policy = "never"
approvals_reviewer = "user"
check_for_update_on_startup = false
include_apps_instructions = false
include_collaboration_mode_instructions = false
include_environment_context = false
web_search = "disabled"

[analytics]
enabled = false

[feedback]
enabled = false

[shell_environment_policy]
inherit = "none"
ignore_default_excludes = false

[shell_environment_policy.set]
PATH = "/usr/bin:/bin:/usr/sbin:/sbin"
LANG = "C.UTF-8"
LC_ALL = "C.UTF-8"
PYTHONDONTWRITEBYTECODE = "1"

[bundled_skills]
enabled = false

[features]
apps = false
browser_use = false
computer_use = false
connectors = false
image_generation = false
memories = false
memory_tool = false
multi_agent = false
plugins = false
remote_plugin = false
skill_search = false
standalone_web_search = false
tool_search = false
web_search = false

[features.rollout_budget]
enabled = true
limit_tokens = {rollout_token_limit}
reminder_at_remaining_tokens = []
prefill_token_weight = 1.0
sampling_token_weight = 1.0

[permissions.mutation-only.workspace_roots]
{root} = true

[permissions.mutation-only.filesystem]
":minimal" = "read"

[permissions.mutation-only.filesystem.":workspace_roots"]
"." = "write"
".git" = "deny"
"**/.git/**" = "deny"
"**/*.env" = "deny"

[permissions.mutation-only.network]
enabled = false
"""


def _require_positive_rollout_limit(value: int) -> None:
    if type(value) is not int:
        raise TypeError("rollout_token_limit must be a strict integer")
    if value <= 0:
        raise ValueError("rollout_token_limit must be positive")


def _improvement_prompt(
    *,
    parent_id: int,
    development_results: dict[str, object],
    lineage_summary: list[dict[str, object]],
) -> str:
    results_json = json.dumps(
        development_results,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    lineage_json = json.dumps(
        lineage_summary,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return f"""\
Improve the coding-agent organism in the current disposable workspace.

Produce one coherent mutation only. Do not edit dependencies, provider
endpoints, evaluator code, resource limits, or files outside the editable
organism. Your final response must conform exactly to the supplied JSON schema
and contain the complete unified diff; do not merely describe changes.

Selected parent ID: {parent_id}
Normalized development results:
{results_json}

Lineage summaries:
{lineage_json}
"""


def _codex_launch_environment(codex_home: Path) -> dict[str, str]:
    private_tmp = codex_home / "tmp"
    private_tmp.mkdir(mode=0o700)
    return {
        "CODEX_HOME": str(codex_home),
        "HOME": str(codex_home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": os.defpath,
        "TMPDIR": str(private_tmp),
    }


def _validate_parent_export(workspace: Path) -> None:
    forbidden_names = {".env", ".git"}
    for path in (workspace, *workspace.rglob("*")):
        metadata = path.lstat()
        relative = path.relative_to(workspace)
        if stat.S_ISLNK(metadata.st_mode):
            raise ValueError(f"parent_export contains a symlink: {relative}")
        if not (stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode)):
            raise ValueError(f"parent_export contains a special file: {relative}")
        if path.name in forbidden_names or path.name.endswith(".env"):
            raise ValueError(f"parent_export contains a forbidden path: {relative}")


@contextmanager
def _temporary_process_environment(environment: dict[str, str]) -> Iterator[None]:
    """Scrub the inherited app-server environment during its serial launch."""

    with _ENVIRONMENT_LOCK:
        previous = os.environ.copy()
        os.environ.clear()
        os.environ.update(environment)
        try:
            yield
        finally:
            os.environ.clear()
            os.environ.update(previous)
