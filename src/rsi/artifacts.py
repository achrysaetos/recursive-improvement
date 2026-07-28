"""Content-addressed, deterministic source archives."""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


class UnsafeSnapshotError(ValueError):
    """Raised when a source tree or archive violates snapshot safety rules."""


@dataclass(frozen=True, slots=True)
class StoredArtifact:
    digest: str
    size_bytes: int
    path: Path
    media_type: str = "application/x-tar"


class FilesystemArtifactStore:
    """Store normalized tar archives below a SHA-256 content address."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def put_tree(self, source: Path) -> StoredArtifact:
        archive = self._normalized_tar(source)
        digest = hashlib.sha256(archive).hexdigest()
        destination = self._blob_path(digest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise UnsafeSnapshotError("stored artifact digest mismatch")
        else:
            fd, temporary_name = tempfile.mkstemp(prefix=f".{digest}.", dir=destination.parent)
            temporary = Path(temporary_name)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(archive)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        return StoredArtifact(digest=digest, size_bytes=len(archive), path=destination)

    def put_bytes(self, data: bytes, *, suffix: str) -> StoredArtifact:
        """Store exact evidence bytes under a normalized content-addressed filename."""

        if not isinstance(data, bytes):
            raise TypeError("artifact data must be bytes")
        if re.fullmatch(r"\.[a-z0-9]+", suffix) is None:
            raise ValueError("artifact suffix must be one lowercase extension")
        digest = hashlib.sha256(data).hexdigest()
        destination = self.root / "sha256" / digest[:2] / f"{digest}{suffix}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink():
            raise UnsafeSnapshotError("stored artifact is a symlink")
        if destination.exists():
            existing = destination.read_bytes()
            if hashlib.sha256(existing).hexdigest() != digest or existing != data:
                raise UnsafeSnapshotError("stored artifact digest mismatch")
        else:
            fd, temporary_name = tempfile.mkstemp(prefix=f".{digest}.", dir=destination.parent)
            temporary = Path(temporary_name)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        media_type = "application/json" if suffix == ".json" else "application/octet-stream"
        return StoredArtifact(
            digest=digest,
            size_bytes=len(data),
            path=destination,
            media_type=media_type,
        )

    def materialize_tree(self, digest: str, destination: Path) -> None:
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("digest must be a lowercase SHA-256")
        if destination.is_symlink():
            raise UnsafeSnapshotError(f"destination is a symlink: {destination}")
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise FileExistsError(f"destination is not an empty directory: {destination}")

        archive_path = self._blob_path(digest)
        archive = archive_path.read_bytes()
        if hashlib.sha256(archive).hexdigest() != digest:
            raise UnsafeSnapshotError("stored artifact digest mismatch")

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
        try:
            self._extract_archive(archive, temporary)
            destination_existed = destination.exists()
            if destination_existed:
                destination.rmdir()
            try:
                temporary.replace(destination)
            except OSError:
                if destination_existed and not destination.exists():
                    destination.mkdir()
                raise
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def _blob_path(self, digest: str) -> Path:
        return self.root / "sha256" / digest[:2] / f"{digest}.tar"

    def _extract_archive(self, archive: bytes, destination: Path) -> None:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            members = tar.getmembers()
            for member in members:
                relative = self._safe_member_path(member)
                target = destination.joinpath(*relative.parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    target.chmod(member.mode)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise UnsafeSnapshotError(f"archive member has no data: {member.name}")
                with target.open("wb") as output:
                    shutil.copyfileobj(extracted, output)
                target.chmod(member.mode)

    @staticmethod
    def _safe_member_path(member: tarfile.TarInfo) -> PurePosixPath:
        if not (member.isfile() or member.isdir()):
            raise UnsafeSnapshotError(f"unsupported archive member: {member.name}")
        relative = PurePosixPath(member.name)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise UnsafeSnapshotError(f"unsafe archive path: {member.name}")
        return relative

    @staticmethod
    def _normalized_tar(source: Path) -> bytes:
        if source.is_symlink():
            raise UnsafeSnapshotError(f"source root is a symlink: {source}")
        if not source.is_dir():
            raise NotADirectoryError(source)

        entries = sorted(source.rglob("*"), key=lambda path: path.relative_to(source).as_posix())
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for path in entries:
                relative = path.relative_to(source).as_posix()
                if path.is_symlink():
                    raise UnsafeSnapshotError(f"symlink is not allowed: {relative}")
                stat = path.stat()
                info = tarfile.TarInfo(name=relative)
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mode = 0o755 if stat.st_mode & 0o111 else 0o644
                if path.is_dir():
                    info.type = tarfile.DIRTYPE
                    info.mode = 0o755
                    tar.addfile(info)
                elif path.is_file():
                    info.size = stat.st_size
                    with path.open("rb") as stream:
                        tar.addfile(info, stream)
                else:
                    raise UnsafeSnapshotError(f"unsupported file type: {relative}")
        return buffer.getvalue()
