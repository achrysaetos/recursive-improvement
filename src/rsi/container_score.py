#!/usr/local/bin/python3.12
"""Standalone, oracle-free score-case container entrypoint."""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

_MAX_REQUEST_BYTES = 1_048_576


class ScoreInputError(ValueError):
    """The trusted one-case input or mounted checkout is malformed."""


def run_score_case(
    *,
    input_root: Path,
    workspace: Path,
    driver: Path,
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Run exactly one JSON request through the fixed standalone driver."""

    try:
        request = _read_one_request(stdin)
        _copy_checkout(input_root, workspace)
        driver = driver.resolve(strict=True)
        if not driver.is_file() or driver.is_symlink():
            raise ScoreInputError("injected driver must be a regular file")
    except (OSError, ScoreInputError) as error:
        stderr.write(f"score input rejected: {error}\n")
        return 2
    completed = subprocess.run(
        (
            sys.executable,
            "-I",
            str(driver),
            str(workspace / "src"),
        ),
        cwd=workspace,
        env={
            "HOME": "/tmp/home",
            "LANG": "C.UTF-8",
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONNOUSERSITE": "1",
        },
        input=request,
        capture_output=True,
        text=True,
        check=False,
    )
    stdout.write(completed.stdout)
    stderr.write(completed.stderr)
    return completed.returncode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rsi-score")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--driver", type=Path, default=Path("/opt/rsi/injected_driver.py"))
    parser.add_argument("--result-stdout", action="store_true", required=True)
    arguments = parser.parse_args(argv)
    return run_score_case(
        input_root=arguments.input,
        workspace=arguments.workspace,
        driver=arguments.driver,
        stdin=sys.stdin,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )


def _read_one_request(stream: TextIO) -> str:
    document = stream.read(_MAX_REQUEST_BYTES + 1)
    if len(document.encode("utf-8")) > _MAX_REQUEST_BYTES:
        raise ScoreInputError("JSON request exceeds the size limit")
    lines = document.splitlines()
    if len(lines) != 1 or not lines[0].strip():
        raise ScoreInputError("exactly one JSON request is required")
    try:
        value = json.loads(
            lines[0],
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError) as error:
        raise ScoreInputError("JSON request is malformed") from error
    if not isinstance(value, dict) or set(value) != {"id", "input"}:
        raise ScoreInputError("request fields must be exactly id and input")
    if not isinstance(value["id"], str) or not value["id"]:
        raise ScoreInputError("request id must be a non-empty string")
    return json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"


def _copy_checkout(source: Path, destination: Path) -> None:
    source = source.resolve(strict=True)
    if not source.is_dir():
        raise ScoreInputError("input checkout must be a directory")
    _validate_tree(source)
    if destination.is_symlink():
        raise ScoreInputError("workspace must not be a symlink")
    if destination.exists() and any(destination.iterdir()):
        raise ScoreInputError("workspace must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        target = destination / entry.name
        if entry.is_dir():
            shutil.copytree(entry, target)
        else:
            shutil.copy2(entry, target, follow_symlinks=False)
    for path in (destination, *destination.rglob("*")):
        mode = path.stat().st_mode
        if path.is_dir():
            path.chmod(mode | stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        elif path.is_file():
            path.chmod(mode | stat.S_IRUSR | stat.S_IWUSR)


def _validate_tree(root: Path) -> None:
    for path in (root, *root.rglob("*")):
        metadata = path.lstat()
        if stat.S_ISLNK(metadata.st_mode):
            raise ScoreInputError("input checkout contains a symlink")
        if not (stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode)):
            raise ScoreInputError("input checkout contains a special file")
        if path.name == ".git" or path.name == "docker.sock":
            raise ScoreInputError("input checkout contains a forbidden artifact")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON number: {value}")


if __name__ == "__main__":  # pragma: no cover - console-script path
    raise SystemExit(main())
