"""Atomic application of one bounded candidate task patch."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

_MAX_PATCH_BYTES = 32 * 1024
_UNSUPPORTED_PREFIXES = (
    "Binary files ",
    "GIT binary patch",
    "copy from ",
    "copy to ",
    "dissimilarity index ",
    "index ",
    "new mode ",
    "old mode ",
    "rename from ",
    "rename to ",
    "similarity index ",
)


class TaskPatchError(ValueError):
    """A task tree or candidate patch crossed the trusted patch boundary."""


def apply_task_patch(baseline: Path, patch: str, destination: Path) -> None:
    """Copy ``baseline`` and atomically apply one strictly bounded text diff."""

    source = _canonical_source(baseline)
    target = destination.expanduser().absolute()
    _require_fresh_destination(source, target)
    encoded = _validated_patch(patch)

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        shutil.copytree(source, temporary, dirs_exist_ok=True, symlinks=False)
        if encoded:
            _git_apply(temporary, encoded, check=True)
            _git_apply(temporary, encoded, check=False)
        _validate_tree(temporary)
        temporary.replace(target)
    except TaskPatchError:
        raise
    except OSError as error:
        raise TaskPatchError("task patch destination could not be created atomically") from error
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _canonical_source(path: Path) -> Path:
    unresolved = path.expanduser().absolute()
    if unresolved.is_symlink():
        raise TaskPatchError("baseline root must not be a symlink")
    try:
        source = unresolved.resolve(strict=True)
    except OSError as error:
        raise TaskPatchError("baseline root does not exist") from error
    if source != unresolved or not source.is_dir():
        raise TaskPatchError("baseline root must be a canonical directory")
    _validate_tree(source)
    return source


def _require_fresh_destination(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise TaskPatchError("destination must not exist")
    parent = destination.parent
    try:
        resolved_parent = parent.resolve(strict=True)
    except OSError as error:
        raise TaskPatchError("destination parent must be an existing directory") from error
    if parent.is_symlink() or resolved_parent != parent or not resolved_parent.is_dir():
        raise TaskPatchError("destination parent must be canonical without symlinks")
    destination_resolved = destination.resolve(strict=False)
    if (
        destination_resolved == source
        or destination_resolved.is_relative_to(source)
        or source.is_relative_to(destination_resolved)
    ):
        raise TaskPatchError("destination must not overlap the baseline")


def _validate_tree(root: Path) -> None:
    try:
        for entry in (root, *root.rglob("*")):
            metadata = entry.lstat()
            if stat.S_ISLNK(metadata.st_mode):
                raise TaskPatchError("task tree contains a symlink")
            if not (stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode)):
                raise TaskPatchError("task tree contains a special file")
            if entry.name == ".git":
                raise TaskPatchError("task tree contains forbidden Git metadata")
    except TaskPatchError:
        raise
    except OSError as error:
        raise TaskPatchError("task tree could not be validated") from error


def _validated_patch(patch: str) -> bytes:
    if not isinstance(patch, str):
        raise TaskPatchError("patch must be text")
    try:
        encoded = patch.encode("utf-8")
    except UnicodeEncodeError as error:
        raise TaskPatchError("patch must be UTF-8 text") from error
    if len(encoded) > _MAX_PATCH_BYTES:
        raise TaskPatchError("patch must not exceed 32 KiB")
    if not patch:
        return encoded
    if "\x00" in patch or "\r" in patch:
        raise TaskPatchError("patch contains unsafe control characters")

    diff_count = 0
    current_old: str | None = None
    current_new: str | None = None
    saw_old_header = False
    saw_new_header = False
    for line in patch.splitlines():
        if line.startswith(_UNSUPPORTED_PREFIXES):
            raise TaskPatchError(
                "patch contains unsupported binary, mode, rename, or copy metadata"
            )
        if line.startswith("new file mode ") and line != "new file mode 100644":
            raise TaskPatchError("patch contains unsupported file mode metadata")
        if line.startswith("deleted file mode ") and line != "deleted file mode 100644":
            raise TaskPatchError("patch contains unsupported file mode metadata")
        if line.startswith("diff --git "):
            if diff_count and not (saw_old_header and saw_new_header):
                raise TaskPatchError("patch file section is missing path headers")
            parts = line.split(" ")
            if len(parts) != 4:
                raise TaskPatchError("patch path header is malformed")
            current_old = _validated_diff_path(parts[2], prefix="a/")
            current_new = _validated_diff_path(parts[3], prefix="b/")
            if current_old != current_new:
                raise TaskPatchError("patch path headers describe a rename")
            diff_count += 1
            saw_old_header = False
            saw_new_header = False
        elif line.startswith("--- "):
            if current_old is None or saw_old_header:
                raise TaskPatchError("patch old path header is misplaced")
            value = line[4:]
            if value != "/dev/null" and _validated_diff_path(value, prefix="a/") != current_old:
                raise TaskPatchError("patch old path does not match its diff header")
            saw_old_header = True
        elif line.startswith("+++ "):
            if current_new is None or not saw_old_header or saw_new_header:
                raise TaskPatchError("patch new path header is misplaced")
            value = line[4:]
            if value != "/dev/null" and _validated_diff_path(value, prefix="b/") != current_new:
                raise TaskPatchError("patch new path does not match its diff header")
            saw_new_header = True
    if diff_count == 0:
        raise TaskPatchError("patch contains no diff sections")
    if not (saw_old_header and saw_new_header):
        raise TaskPatchError("patch file section is missing path headers")
    return encoded


def _validated_diff_path(value: str, *, prefix: str) -> str:
    if not value.startswith(prefix):
        raise TaskPatchError("patch path has an invalid prefix")
    relative_text = value[len(prefix) :]
    relative = PurePosixPath(relative_text)
    if (
        not relative_text
        or relative.is_absolute()
        or "\\" in relative_text
        or any(part in {"", ".", "..", ".git"} for part in relative.parts)
        or any(character.isspace() or ord(character) < 32 for character in relative_text)
    ):
        raise TaskPatchError("patch path is unsafe")
    return relative.as_posix()


def _git_apply(root: Path, patch: bytes, *, check: bool) -> None:
    argv = ["git", "apply", "--whitespace=nowarn"]
    if check:
        argv.append("--check")
    try:
        completed = subprocess.run(
            tuple(argv),
            cwd=root,
            env={
                "GIT_CONFIG_NOSYSTEM": "1",
                "LANG": "C",
                "LC_ALL": "C",
                "PATH": os.environ.get("PATH", os.defpath),
            },
            input=patch,
            capture_output=True,
            check=False,
        )
    except OSError as error:
        raise TaskPatchError("git apply could not be executed") from error
    if completed.returncode != 0:
        stage = "does not apply" if check else "could not be applied"
        raise TaskPatchError(f"task patch {stage}")
