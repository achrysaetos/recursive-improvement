from pathlib import Path

import pytest

from rsi.artifacts import FilesystemArtifactStore, UnsafeSnapshotError


def test_tree_snapshot_is_deterministic_across_mtime_and_creation_order(tmp_path: Path) -> None:
    # Catches archive hashes depending on incidental filesystem metadata.
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "b.txt").write_text("beta\n")
    (first / "a.txt").write_text("alpha\n")
    (second / "a.txt").write_text("alpha\n")
    (second / "b.txt").write_text("beta\n")
    (second / "a.txt").touch()

    store = FilesystemArtifactStore(tmp_path / "artifacts")

    assert store.put_tree(first).digest == store.put_tree(second).digest


def test_tree_snapshot_rejects_symlinks(tmp_path: Path) -> None:
    # Catches snapshots that could escape their materialization root.
    source = tmp_path / "source"
    source.mkdir()
    (source / "real.txt").write_text("safe")
    (source / "link.txt").symlink_to(source / "real.txt")

    with pytest.raises(UnsafeSnapshotError, match="symlink"):
        FilesystemArtifactStore(tmp_path / "artifacts").put_tree(source)


def test_materialize_rejects_nonempty_destination(tmp_path: Path) -> None:
    # Catches an archive overwriting unrelated operator files.
    source = tmp_path / "source"
    source.mkdir()
    (source / "agent.py").write_text("VALUE = 1\n")
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    artifact = store.put_tree(source)
    destination = tmp_path / "destination"
    destination.mkdir()
    (destination / "keep.txt").write_text("do not replace")

    with pytest.raises(FileExistsError):
        store.materialize_tree(artifact.digest, destination)


def test_materialize_rejects_symlink_destination(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "agent.py").write_text("VALUE = 1\n")
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    artifact = store.put_tree(source)
    outside = tmp_path / "outside"
    outside.mkdir()
    destination = tmp_path / "destination"
    destination.symlink_to(outside, target_is_directory=True)

    with pytest.raises(UnsafeSnapshotError, match="symlink"):
        store.materialize_tree(artifact.digest, destination)

    assert list(outside.iterdir()) == []


def test_corrupt_archive_leaves_no_partial_destination(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "agent.py").write_text("VALUE = 1\n")
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    artifact = store.put_tree(source)
    artifact.path.write_bytes(b"corrupt")
    destination = tmp_path / "destination"

    with pytest.raises(UnsafeSnapshotError, match="digest"):
        store.materialize_tree(artifact.digest, destination)

    assert not destination.exists()


def test_put_tree_rejects_corrupt_existing_content_address(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "agent.py").write_text("VALUE = 1\n")
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    artifact = store.put_tree(source)
    artifact.path.write_bytes(b"corrupt")

    with pytest.raises(UnsafeSnapshotError, match="digest"):
        store.put_tree(source)
