import hashlib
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


def test_byte_artifact_is_deterministic_content_addressed_and_stores_actual_bytes(
    tmp_path: Path,
) -> None:
    # Catches evaluation artifacts that persist metadata without their evidence bytes.
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    data = b'{"status":"pass","task_id":"csv_fields"}\n'

    first = store.put_bytes(data, suffix=".json")
    second = store.put_bytes(data, suffix=".json")

    assert first == second
    assert first.path.read_bytes() == data
    assert first.digest == "3fb5897e8b0f487e0ff39f47c4183463b5eadeeb25094fd0c15bbf80cc490cb4"
    assert first.size_bytes == len(data)
    assert first.path.name == f"{first.digest}.json"
    assert first.media_type == "application/json"


def test_put_bytes_detects_corrupt_existing_content_address(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    artifact = store.put_bytes(b"trusted evidence\n", suffix=".json")
    artifact.path.write_bytes(b"corrupt")

    with pytest.raises(UnsafeSnapshotError, match="digest"):
        store.put_bytes(b"trusted evidence\n", suffix=".json")


def test_put_bytes_rejects_symlink_at_content_address(tmp_path: Path) -> None:
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    artifact = store.put_bytes(b"trusted evidence\n", suffix=".json")
    outside = tmp_path / "outside.json"
    outside.write_bytes(b"trusted evidence\n")
    artifact.path.unlink()
    artifact.path.symlink_to(outside)

    with pytest.raises(UnsafeSnapshotError, match="symlink"):
        store.put_bytes(b"trusted evidence\n", suffix=".json")


@pytest.mark.parametrize("symlink_level", ["root", "sha256", "prefix"])
def test_put_bytes_rejects_symlinked_content_address_ancestor_without_redirecting(
    tmp_path: Path,
    symlink_level: str,
) -> None:
    data = b"trusted evidence\n"
    digest = hashlib.sha256(data).hexdigest()
    root = tmp_path / "artifacts"
    outside = tmp_path / "outside"
    outside.mkdir()
    if symlink_level == "root":
        root.symlink_to(outside, target_is_directory=True)
    elif symlink_level == "sha256":
        root.mkdir()
        (root / "sha256").symlink_to(outside, target_is_directory=True)
    else:
        (root / "sha256").mkdir(parents=True)
        (root / "sha256" / digest[:2]).symlink_to(outside, target_is_directory=True)

    with pytest.raises(UnsafeSnapshotError, match="symlink"):
        FilesystemArtifactStore(root).put_bytes(data, suffix=".json")

    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("suffix", ["json", "../evidence", ".tar/json", ".", ".JSON"])
def test_put_bytes_rejects_unsafe_or_nonnormalized_suffix(
    tmp_path: Path,
    suffix: str,
) -> None:
    with pytest.raises(ValueError, match="suffix"):
        FilesystemArtifactStore(tmp_path / "artifacts").put_bytes(
            b"evidence",
            suffix=suffix,
        )
