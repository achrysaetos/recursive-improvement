import stat
from pathlib import Path

import pytest

from rsi.paths import RuntimePaths, UnsafeRuntimeRoot


def test_runtime_paths_are_initialized_below_explicit_external_root(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / ".git").mkdir()
    root = tmp_path / "state"

    paths = RuntimePaths.from_root(root)
    paths.initialize(project_root=project)

    assert paths.database == root / "results.sqlite"
    assert paths.artifacts.is_dir()
    assert paths.trajectories.is_dir()
    assert paths.reports.is_dir()
    assert paths.private_corpus.is_dir()
    for directory in (
        paths.root,
        paths.artifacts,
        paths.trajectories,
        paths.reports,
        paths.private_corpus,
        paths.codex_homes,
        paths.workspaces,
    ):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700


def test_runtime_root_inside_project_is_rejected(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / ".git").mkdir()

    with pytest.raises(UnsafeRuntimeRoot, match="outside"):
        RuntimePaths.from_root(project / ".rsi").initialize(project_root=project)


def test_runtime_root_that_contains_project_is_rejected_without_chmod(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / ".git").mkdir()
    tmp_path.chmod(0o755)

    with pytest.raises(UnsafeRuntimeRoot, match="overlap"):
        RuntimePaths.from_root(tmp_path).initialize(project_root=project)

    assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o755


@pytest.mark.parametrize("unsafe_root", [Path("/"), Path.home()])
def test_filesystem_root_and_home_are_rejected_before_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unsafe_root: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()

    def fail_write(*args: object, **kwargs: object) -> None:
        pytest.fail("unsafe runtime validation attempted a filesystem write")

    monkeypatch.setattr(Path, "mkdir", fail_write)
    monkeypatch.setattr(Path, "chmod", fail_write)

    with pytest.raises(UnsafeRuntimeRoot, match="root|home"):
        RuntimePaths.from_root(unsafe_root).initialize(project_root=project)
