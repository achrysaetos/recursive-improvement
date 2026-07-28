import json
import os
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

import rsi.codex_improver as codex_improver
from rsi.codex_improver import (
    BackendResult,
    CodexImprover,
    CodexRunRequest,
    PythonCodexBackend,
    TokenUsage,
    render_codex_config,
)


class FakeBackend:
    def __init__(self, final_response: str) -> None:
        self.final_response = final_response
        self.request: CodexRunRequest | None = None
        self.home_existed_during_call = False

    def run(self, request: CodexRunRequest) -> BackendResult:
        self.request = request
        self.home_existed_during_call = request.codex_home.is_dir()
        return BackendResult(
            final_response=self.final_response,
            usage=TokenUsage(
                input_tokens=100,
                cached_input_tokens=20,
                output_tokens=30,
            ),
        )


def valid_response() -> str:
    return json.dumps(
        {
            "parent_id": 9,
            "hypothesis": "Truncate repeated output sooner.",
            "expected_behavior": "Lower token use without changing task passes.",
            "risks": ["A unique error could be hidden."],
            "unified_diff": (
                "diff --git a/agent.py b/agent.py\n"
                "--- a/agent.py\n"
                "+++ b/agent.py\n"
                "@@ -1 +1 @@\n"
                "-VALUE = 1\n"
                "+VALUE = 2\n"
            ),
        }
    )


def test_permission_profile_is_networkless_credentialless_and_workspace_scoped(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "mutation"
    workspace.mkdir()

    parsed = tomllib.loads(render_codex_config(workspace, rollout_token_limit=4_096))

    assert parsed["cli_auth_credentials_store"] == "ephemeral"
    assert parsed["default_permissions"] == "mutation-only"
    assert parsed["approval_policy"] == "never"
    assert parsed["shell_environment_policy"]["inherit"] == "none"
    assert "OPENAI_API_KEY" not in json.dumps(parsed)
    profile = parsed["permissions"]["mutation-only"]
    assert profile["network"]["enabled"] is False
    assert profile["workspace_roots"][str(workspace.resolve())] is True
    assert profile["filesystem"][":minimal"] == "read"
    assert profile["filesystem"][":workspace_roots"]["."] == "write"
    assert parsed["features"]["apps"] is False
    assert parsed["features"]["memories"] is False
    assert parsed["features"]["web_search"] is False
    assert parsed["features"]["rollout_budget"] == {
        "enabled": True,
        "limit_tokens": 4_096,
        "prefill_token_weight": 1.0,
        "reminder_at_remaining_tokens": [],
        "sampling_token_weight": 1.0,
    }


def test_rollout_limit_is_required_and_positive(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    request = {
        "workspace": workspace,
        "codex_home": tmp_path / "codex-home",
        "model": "gpt-exact-snapshot",
        "reasoning_effort": "high",
        "prompt": "Improve it.",
        "output_schema": {"type": "object"},
        "api_key": "sk-memory-only",
        "launch_environment": {},
    }

    with pytest.raises(TypeError):
        CodexRunRequest(**request)  # type: ignore[arg-type]
    for invalid in (0, -1):
        with pytest.raises(ValueError, match="positive"):
            CodexRunRequest(**request, rollout_token_limit=invalid)  # type: ignore[arg-type]


def test_sdk_overrides_are_highest_precedence_and_credentialless() -> None:
    overrides = codex_improver.codex_sdk_config_overrides(4_096)

    assert overrides == (
        'cli_auth_credentials_store="ephemeral"',
        "features.rollout_budget.enabled=true",
        "features.rollout_budget.limit_tokens=4096",
        "features.rollout_budget.reminder_at_remaining_tokens=[]",
        "features.rollout_budget.prefill_token_weight=1.0",
        "features.rollout_budget.sampling_token_weight=1.0",
    )
    assert "API_KEY" not in "\n".join(overrides).upper()


def test_pinned_binary_accepts_exact_rollout_config_offline(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text(
        render_codex_config(workspace, rollout_token_limit=4_096),
        encoding="utf-8",
    )
    request = CodexRunRequest(
        workspace=workspace,
        codex_home=codex_home,
        model="gpt-exact-snapshot",
        reasoning_effort="high",
        prompt="Improve it.",
        output_schema={"type": "object"},
        api_key="sk-memory-only",
        launch_environment={
            "CODEX_HOME": str(codex_home),
            "HOME": str(codex_home),
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        },
        rollout_token_limit=4_096,
    )

    assert codex_improver.probe_codex_rollout_budget(request) is True


def test_failed_rollout_probe_disables_paid_composition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    request = CodexRunRequest(
        workspace=workspace,
        codex_home=codex_home,
        model="gpt-exact-snapshot",
        reasoning_effort="high",
        prompt="Improve it.",
        output_schema={"type": "object"},
        api_key="sk-memory-only",
        launch_environment={},
        rollout_token_limit=4_096,
    )
    monkeypatch.setattr(
        codex_improver,
        "probe_codex_rollout_budget",
        lambda _request: False,
    )

    with pytest.raises(RuntimeError, match="paid composition is disabled"):
        PythonCodexBackend().run(request)


def test_sdk_eager_launch_cannot_inherit_host_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import openai_codex.api as sdk_api

    class LaunchBoundaryReached(RuntimeError):
        pass

    observed_environment: dict[str, str] = {}

    class CapturingCodexClient:
        def __init__(self, config: object) -> None:
            self.config = config

        def start(self) -> None:
            observed_environment.update(os.environ)

        def initialize(self) -> object:
            raise LaunchBoundaryReached

        def close(self) -> None:
            pass

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    request = CodexRunRequest(
        workspace=workspace,
        codex_home=codex_home,
        model="gpt-exact-snapshot",
        reasoning_effort="high",
        prompt="Improve it.",
        output_schema={"type": "object"},
        api_key="sk-memory-only",
        launch_environment={
            "CODEX_HOME": str(codex_home),
            "HOME": str(codex_home),
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        },
        rollout_token_limit=4_096,
    )
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "inherited-sentinel-secret")
    monkeypatch.setattr(
        codex_improver,
        "probe_codex_rollout_budget",
        lambda _request: True,
    )
    monkeypatch.setattr(sdk_api, "CodexClient", CapturingCodexClient)

    with pytest.raises(LaunchBoundaryReached):
        PythonCodexBackend().run(request)

    assert "AWS_SECRET_ACCESS_KEY" not in observed_environment
    assert os.environ["AWS_SECRET_ACCESS_KEY"] == "inherited-sentinel-secret"


def test_improver_uses_disposable_home_and_exact_model_settings(tmp_path: Path) -> None:
    workspace = tmp_path / "parent"
    workspace.mkdir()
    (workspace / "agent.py").write_text("VALUE = 1\n")
    homes = tmp_path / "codex-homes"
    backend = FakeBackend(valid_response())
    improver = CodexImprover(backend=backend, homes_root=homes)

    result = improver.propose(
        parent_id=9,
        parent_export=workspace,
        development_results={"task-a": {"passed": False}},
        lineage_summary=[{"organism_id": 1, "hypothesis": "baseline"}],
        model="gpt-exact-snapshot",
        reasoning_effort="high",
        api_key="sk-test-never-persist",
        rollout_token_limit=4_096,
    )

    assert result.proposal.parent_id == 9
    assert result.usage.output_tokens == 30
    assert backend.request is not None
    assert backend.request.model == "gpt-exact-snapshot"
    assert backend.request.reasoning_effort == "high"
    assert backend.request.rollout_token_limit == 4_096
    assert backend.request.api_key == "sk-test-never-persist"
    assert backend.request.launch_environment["TMPDIR"].startswith(str(backend.request.codex_home))
    assert backend.home_existed_during_call
    assert not backend.request.codex_home.exists()
    assert not list(homes.glob("*"))
    assert "task-a" in backend.request.prompt
    assert "baseline" in backend.request.prompt


def test_improver_rejects_nonconforming_structured_output(tmp_path: Path) -> None:
    workspace = tmp_path / "parent"
    workspace.mkdir()
    backend = FakeBackend('{"parent_id": 9, "unified_diff": "nope"}')
    improver = CodexImprover(backend=backend, homes_root=tmp_path / "homes")

    with pytest.raises(ValidationError):
        improver.propose(
            parent_id=9,
            parent_export=workspace,
            development_results={},
            lineage_summary=[],
            model="gpt-exact-snapshot",
            reasoning_effort="high",
            api_key="sk-test",
            rollout_token_limit=4_096,
        )


def test_improver_rejects_symlinks_and_forbidden_parent_export_files(
    tmp_path: Path,
) -> None:
    external = tmp_path / "external"
    external.write_text("secret\n", encoding="utf-8")
    backend = FakeBackend(valid_response())
    improver = CodexImprover(backend=backend, homes_root=tmp_path / "homes")

    for name, create in (
        ("symlink", lambda root: (root / "link").symlink_to(external)),
        ("git", lambda root: (root / ".git").mkdir()),
        ("env", lambda root: (root / ".env").write_text("KEY=value\n", encoding="utf-8")),
    ):
        workspace = tmp_path / name
        workspace.mkdir()
        create(workspace)
        with pytest.raises(ValueError, match="parent_export"):
            improver.propose(
                parent_id=9,
                parent_export=workspace,
                development_results={},
                lineage_summary=[],
                model="gpt-exact-snapshot",
                reasoning_effort="high",
                api_key="sk-test",
                rollout_token_limit=4_096,
            )
