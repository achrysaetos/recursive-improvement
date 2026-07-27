from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from rsi.artifacts import FilesystemArtifactStore
from rsi.organisms import BASELINE_FILES, BaselineOrganismExporter


def test_baseline_export_is_complete_attributed_and_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"

    BaselineOrganismExporter().export(first)
    BaselineOrganismExporter().export(second)

    assert {path.relative_to(first).as_posix() for path in first.rglob("*") if path.is_file()} == {
        *BASELINE_FILES,
        "MINI_SWE_AGENT_LICENSE.txt",
        "ORIGIN.json",
    }
    assert (
        (first / "agent.py")
        .read_text(encoding="utf-8")
        .startswith('"""Stable entrypoint for the editable organism."""')
    )
    assert "a83fcae82d2a08f0ee0c688f9d137b3566c097f8" in (first / "ORIGIN.json").read_text(
        encoding="utf-8"
    )
    assert (
        (first / "MINI_SWE_AGENT_LICENSE.txt").read_text(encoding="utf-8").startswith("MIT License")
    )
    assert all(not path.is_symlink() for path in first.rglob("*"))

    store = FilesystemArtifactStore(tmp_path / "artifacts")
    assert store.put_tree(first).digest == store.put_tree(second).digest


def test_baseline_export_refuses_nonempty_or_symlink_destination(tmp_path: Path) -> None:
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "user.txt").write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError):
        BaselineOrganismExporter().export(nonempty)

    target = tmp_path / "target"
    target.mkdir()
    symlink = tmp_path / "link"
    symlink.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        BaselineOrganismExporter().export(symlink)


def test_baseline_export_has_no_mutable_dependency_or_provider_configuration(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "organism"
    BaselineOrganismExporter().export(destination)

    names = {path.name for path in destination.rglob("*") if path.is_file()}
    assert not names & {
        "pyproject.toml",
        "requirements.txt",
        "setup.py",
        "uv.lock",
    }
    document = "\n".join(path.read_text(encoding="utf-8") for path in destination.rglob("*.py"))
    assert "OPENAI_API_KEY" not in document
    assert "api.openai.com" not in document
    assert hashlib.sha256(document.encode()).hexdigest()
