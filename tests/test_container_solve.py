from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path

import pytest

from rsi.container_solve import (
    ContainerInputError,
    FreshShellEnvironment,
    GatewayModelPort,
    _load_organism,
    copy_task_tree,
    export_unified_patch,
    main,
)
from rsi.ports import Message, ToolCall


def test_copy_task_tree_rejects_symlinks_before_copying(tmp_path: Path) -> None:
    source = tmp_path / "input"
    destination = tmp_path / "workspace"
    source.mkdir()
    (source / "solution.py").write_text("VALUE = 1\n", encoding="utf-8")
    (source / "escape").symlink_to(tmp_path / "outside")

    with pytest.raises(ContainerInputError, match="symlink"):
        copy_task_tree(source, destination)

    assert not destination.exists()


def test_copy_task_tree_populates_existing_tmpfs_mount_without_replacing_it(
    tmp_path: Path,
) -> None:
    source = tmp_path / "input"
    destination = tmp_path / "workspace"
    source.mkdir()
    destination.mkdir()
    inode = destination.stat().st_ino
    (source / "solution.py").write_text("VALUE = 1\n", encoding="utf-8")

    copy_task_tree(source, destination)

    assert destination.stat().st_ino == inode
    assert (destination / "solution.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_organism_loader_uses_mounted_package_for_relative_imports(
    tmp_path: Path,
) -> None:
    organism = tmp_path / "organism"
    organism.mkdir()
    (organism / "__init__.py").write_text("", encoding="utf-8")
    (organism / "agent.py").write_text(
        "from .runtime import OrganismAgent\n",
        encoding="utf-8",
    )
    (organism / "contracts.py").write_text(
        "SOURCE = 'mounted-package'\n",
        encoding="utf-8",
    )
    (organism / "runtime.py").write_text(
        ("from rsi.organism.contracts import SOURCE\nclass OrganismAgent:\n    source = SOURCE\n"),
        encoding="utf-8",
    )

    with _load_organism(organism / "agent.py") as module:
        assert module.OrganismAgent.source == "mounted-package"


def test_organism_loader_restores_existing_modules_when_agent_run_raises(
    tmp_path: Path,
) -> None:
    for module_name in (
        "rsi.organism",
        "rsi.organism.actions",
        "rsi.organism.contracts",
        "rsi.organism.runtime",
    ):
        import_module(module_name)

    organism = tmp_path / "organism"
    organism.mkdir()
    (organism / "__init__.py").write_text("", encoding="utf-8")
    (organism / "agent.py").write_text(
        "class OrganismAgent:\n    pass\n",
        encoding="utf-8",
    )
    previous = {
        name: module
        for name, module in sys.modules.items()
        if name == "rsi.organism" or name.startswith("rsi.organism.")
    }

    with (
        pytest.raises(RuntimeError, match="agent failed"),
        _load_organism(organism / "agent.py"),
    ):
        raise RuntimeError("agent failed")

    assert {
        name: module
        for name, module in sys.modules.items()
        if name == "rsi.organism" or name.startswith("rsi.organism.")
    } == previous


@pytest.mark.parametrize("agent_raises", (False, True))
@pytest.mark.parametrize("parent_had_organism_attribute", (False, True))
def test_organism_loader_isolates_and_restores_parent_package_attribute(
    tmp_path: Path,
    agent_raises: bool,
    parent_had_organism_attribute: bool,
) -> None:
    rsi = import_module("rsi")
    original = getattr(rsi, "organism", None)
    if parent_had_organism_attribute:
        original = import_module("rsi.organism")
    elif hasattr(rsi, "organism"):
        delattr(rsi, "organism")

    organism = tmp_path / "organism"
    organism.mkdir()
    (organism / "__init__.py").write_text("", encoding="utf-8")
    (organism / "agent.py").write_text(
        "class OrganismAgent:\n    pass\n",
        encoding="utf-8",
    )

    def run_agent() -> None:
        with _load_organism(organism / "agent.py"):
            assert rsi.organism is sys.modules["rsi.organism"]
            if agent_raises:
                raise RuntimeError("agent failed")

    try:
        if agent_raises:
            with pytest.raises(RuntimeError, match="agent failed"):
                run_agent()
        else:
            run_agent()

        if parent_had_organism_attribute:
            assert rsi.organism is original
        else:
            assert not hasattr(rsi, "organism")
    finally:
        if original is None:
            rsi.__dict__.pop("organism", None)
        else:
            rsi.__dict__["organism"] = original


def test_exported_patch_applies_to_clean_checkout(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    workspace = tmp_path / "workspace"
    checkout = tmp_path / "checkout"
    baseline.mkdir()
    (baseline / "old.py").write_text("VALUE = 1\n", encoding="utf-8")
    (baseline / "remove.txt").write_text("remove me\n", encoding="utf-8")
    shutil.copytree(baseline, workspace)
    shutil.copytree(baseline, checkout)
    (workspace / "old.py").write_text("VALUE = 2\n", encoding="utf-8")
    (workspace / "new.py").write_text("NEW = True\n", encoding="utf-8")
    (workspace / "remove.txt").unlink()

    patch = export_unified_patch(baseline, workspace)
    applied = subprocess.run(
        ("git", "apply", "--whitespace=nowarn", "-"),
        cwd=checkout,
        input=patch,
        text=True,
        capture_output=True,
        check=False,
    )

    assert applied.returncode == 0, applied.stderr
    assert (checkout / "old.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (checkout / "new.py").read_text(encoding="utf-8") == "NEW = True\n"
    assert not (checkout / "remove.txt").exists()


def test_exported_patch_preserves_missing_final_newline(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    workspace = tmp_path / "workspace"
    checkout = tmp_path / "checkout"
    baseline.mkdir()
    workspace.mkdir()
    checkout.mkdir()
    (baseline / "value.txt").write_text("old", encoding="utf-8")
    (workspace / "value.txt").write_text("new", encoding="utf-8")
    (checkout / "value.txt").write_text("old", encoding="utf-8")

    patch = export_unified_patch(baseline, workspace)
    applied = subprocess.run(
        ("git", "apply", "-"),
        cwd=checkout,
        input=patch,
        text=True,
        capture_output=True,
        check=False,
    )

    assert applied.returncode == 0, applied.stderr
    assert (checkout / "value.txt").read_bytes() == b"new"


def test_gateway_model_uses_provider_neutral_messages_and_parses_one_bash_action() -> None:
    captured: list[tuple[str, str, Mapping[str, object]]] = []

    def transport(
        url: str,
        token: str,
        payload: Mapping[str, object],
    ) -> Mapping[str, object]:
        captured.append((url, token, payload))
        return {
            "call_seq": 1,
            "content": json.dumps({"command": "pytest -q"}),
            "usage": {
                "input_tokens": 12,
                "cached_input_tokens": 0,
                "output_tokens": 5,
            },
        }

    model = GatewayModelPort(
        url="http://gateway:8080/query",
        run_id="run-1",
        token="f" * 64,
        max_output_tokens=512,
        transport=transport,
    )
    response = model.query(
        (
            Message(role="system", content="solve"),
            Message(
                role="assistant",
                content="",
                tool_calls=(
                    ToolCall(
                        id="previous",
                        name="bash",
                        arguments='{"command":"ls"}',
                    ),
                ),
            ),
            Message(role="tool", content="files", tool_call_id="previous"),
        )
    )

    assert response.tool_calls == (
        ToolCall(
            id="gateway-call-1",
            name="bash",
            arguments='{"command":"pytest -q"}',
        ),
    )
    assert captured == [
        (
            "http://gateway:8080/query",
            "f" * 64,
            {
                "run_id": "run-1",
                "call_seq": 1,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "The only available action is a fresh-shell bash command. "
                            "Respond with exactly one JSON object containing exactly one "
                            'string field: {"command":"..."}. Do not use Markdown.'
                        ),
                    },
                    {"role": "system", "content": "solve"},
                    {
                        "role": "assistant",
                        "content": (
                            '{"tool_calls":[{"arguments":"{\\"command\\":\\"ls\\"}",'
                            '"id":"previous","name":"bash"}]}'
                        ),
                    },
                    {
                        "role": "user",
                        "content": '<tool_response id="previous">files</tool_response>',
                    },
                ],
                "max_output_tokens": 512,
            },
        )
    ]


@pytest.mark.parametrize(
    "content",
    [
        "not-json",
        '{"command":""}',
        '{"command":"ls","extra":true}',
        '{"tool":"bash"}',
    ],
)
def test_gateway_model_rejects_non_action_content(content: str) -> None:
    def transport(
        _url: str,
        _token: str,
        _payload: Mapping[str, object],
    ) -> Mapping[str, object]:
        return {
            "call_seq": 1,
            "content": content,
            "usage": {
                "input_tokens": 1,
                "cached_input_tokens": 0,
                "output_tokens": 1,
            },
        }

    model = GatewayModelPort(
        url="http://gateway:8080/query",
        run_id="run-1",
        token="f" * 64,
        max_output_tokens=10,
        transport=transport,
    )

    response = model.query((Message(role="user", content="solve"),))

    assert response.tool_calls == ()
    assert response.finish_reason == "invalid_action"


def test_gateway_model_requires_the_executor_issued_64_hex_token() -> None:
    with pytest.raises(ValueError, match="64-hex"):
        GatewayModelPort(
            url="http://gateway:8080/query",
            run_id="run-1",
            token="not-a-valid-token",
            max_output_tokens=10,
        )


def test_solve_startup_rejects_a_missing_per_call_output_token_lease(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RSI_GATEWAY_URL", "http://gateway:8080/query")
    monkeypatch.setenv("RSI_RUN_ID", "run-1")
    monkeypatch.setenv("RSI_RUN_TOKEN", "f" * 64)
    monkeypatch.delenv("RSI_CALL_OUTPUT_TOKENS", raising=False)

    result = main(
        (
            "--task-source",
            "/input",
            "--workspace",
            "/workspace",
            "--organism",
            "/opt/organism/agent.py",
            "--patch-stdout",
        )
    )

    assert result == 2
    assert "RSI_CALL_OUTPUT_TOKENS" in capsys.readouterr().err


def test_fresh_shell_never_inherits_gateway_or_openai_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret")
    monkeypatch.setenv("RSI_RUN_TOKEN", "a" * 64)
    environment = FreshShellEnvironment(workspace=tmp_path)

    result = environment.execute(
        'python3 -c \'import os; print(os.getenv("OPENAI_API_KEY")); '
        'print(os.getenv("RSI_RUN_TOKEN"))\''
    )

    assert result.returncode == 0
    assert result.output == "None\nNone\n"
