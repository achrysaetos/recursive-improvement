"""Atomic application of one bounded candidate task patch."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

_MAX_PATCH_BYTES = 32 * 1024
_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>[0-9]+)(?:,(?P<old_count>[0-9]+))? "
    r"\+(?P<new_start>[0-9]+)(?:,(?P<new_count>[0-9]+))? @@(?: .*)?$"
)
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
    if not patch.endswith("\n"):
        raise TaskPatchError("patch must end at a complete line")

    lines = patch.splitlines()
    index = 0
    section_count = 0
    while index < len(lines):
        line = lines[index]
        if not line.startswith("diff --git "):
            raise TaskPatchError("patch contains content outside a diff section")
        current_path = _parse_diff_header(line)
        section_count += 1
        index += 1

        metadata: str | None = None
        if index < len(lines) and lines[index] in {
            "new file mode 100644",
            "deleted file mode 100644",
        }:
            metadata = lines[index]
            index += 1
        elif index < len(lines):
            _reject_unsupported_metadata(lines[index])

        old_header, index = _consume_path_header(
            lines,
            index,
            marker="--- ",
        )
        new_header, index = _consume_path_header(
            lines,
            index,
            marker="+++ ",
        )
        _validate_section_paths(
            current_path=current_path,
            old_header=old_header,
            new_header=new_header,
            metadata=metadata,
        )

        hunk_count = 0
        while index < len(lines) and not lines[index].startswith("diff --git "):
            index = _consume_hunk(lines, index)
            hunk_count += 1
        if hunk_count == 0:
            raise TaskPatchError("patch file section contains no hunks")
    if section_count == 0:  # pragma: no cover - nonempty patch enters loop
        raise TaskPatchError("patch contains no diff sections")
    return encoded


def _parse_diff_header(line: str) -> str:
    parts = line.split(" ")
    if len(parts) != 4:
        raise TaskPatchError("patch path header is malformed")
    old_path = _validated_diff_path(parts[2], prefix="a/")
    new_path = _validated_diff_path(parts[3], prefix="b/")
    if old_path != new_path:
        raise TaskPatchError("patch path headers describe a rename")
    return old_path


def _reject_unsupported_metadata(line: str) -> None:
    if (
        line.startswith(_UNSUPPORTED_PREFIXES)
        or line.startswith("new file mode ")
        or line.startswith("deleted file mode ")
    ):
        raise TaskPatchError("patch contains unsupported binary, mode, rename, or copy metadata")


def _consume_path_header(
    lines: list[str],
    index: int,
    *,
    marker: str,
) -> tuple[str, int]:
    if index >= len(lines) or not lines[index].startswith(marker):
        raise TaskPatchError("patch file section is missing path headers")
    value = lines[index][len(marker) :]
    if not value:
        raise TaskPatchError("patch path header is malformed")
    return value, index + 1


def _validate_section_paths(
    *,
    current_path: str,
    old_header: str,
    new_header: str,
    metadata: str | None,
) -> None:
    expected_old = f"a/{current_path}"
    expected_new = f"b/{current_path}"
    if metadata == "new file mode 100644":
        valid = old_header == "/dev/null" and new_header == expected_new
    elif metadata == "deleted file mode 100644":
        valid = old_header == expected_old and new_header == "/dev/null"
    else:
        valid = old_header == expected_old and new_header == expected_new
    if not valid:
        raise TaskPatchError("patch path headers do not match the file operation")


def _consume_hunk(lines: list[str], index: int) -> int:
    match = _HUNK_HEADER_RE.fullmatch(lines[index])
    if match is None:
        _reject_unsupported_metadata(lines[index])
        raise TaskPatchError("patch contains an unrecognized line outside a hunk")
    old_start = int(match["old_start"])
    new_start = int(match["new_start"])
    old_count = 1 if match["old_count"] is None else int(match["old_count"])
    new_count = 1 if match["new_count"] is None else int(match["new_count"])
    if (
        (old_count == 0) != (old_start == 0)
        or (new_count == 0) != (new_start == 0)
        or old_count + new_count == 0
    ):
        raise TaskPatchError("patch hunk range is invalid")

    index += 1
    old_seen = 0
    new_seen = 0
    previous_was_data = False
    while (
        index < len(lines)
        and not lines[index].startswith("@@ ")
        and not lines[index].startswith("diff --git ")
    ):
        line = lines[index]
        if line == "\\ No newline at end of file":
            if not previous_was_data:
                raise TaskPatchError("patch no-newline marker is misplaced")
            previous_was_data = False
            index += 1
            continue
        if not line or line[0] not in {" ", "+", "-"}:
            raise TaskPatchError("patch hunk contains an unrecognized line")
        if line[0] in {" ", "-"}:
            old_seen += 1
        if line[0] in {" ", "+"}:
            new_seen += 1
        previous_was_data = True
        index += 1
    if old_seen != old_count or new_seen != new_count:
        raise TaskPatchError("patch hunk line counts do not match its header")
    return index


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
