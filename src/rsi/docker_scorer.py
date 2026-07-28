"""Isolated Docker bridge for the evaluator's narrow process protocol.

The bridge recognizes only the invocation emitted by :mod:`rsi.evaluator`.
It never executes candidate code on the host.  Every accepted invocation is
translated to a new :class:`~rsi.docker_executor.ScoreRunSpec`; the production
``LocalDockerExecutor.execute_score`` contract creates one inspected,
network-disabled container for that spec and removes it before returning.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from rsi.docker_executor import DockerExecutionResult, ScoreRunSpec
from rsi.evaluator import (
    INJECTED_DRIVER_SHA256,
    ProcessInvocation,
    ProcessOutput,
    ProcessRunner,
)
from rsi.models import ResourceLimits

_RUN_TOKEN_RE = re.compile(r"^[0-9a-f]{16}$")
_OWNERSHIP_NONCE_RE = re.compile(r"^[0-9a-f]{32}$")
_EXPECTED_ENVIRONMENT = frozenset({"PATH", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE"})


class UnsafeScoreInvocation(ValueError):
    """The host-side evaluator invocation crossed its fixed trust boundary."""


class ScoreOutputLimitExceeded(OSError):
    """Docker stopped a scorer after its combined output reached the hard cap."""


class ScoreExecutor(Protocol):
    """The network-disabled scoring operation exposed by LocalDockerExecutor."""

    def execute_score(self, spec: ScoreRunSpec) -> DockerExecutionResult:
        """Create, inspect, run, and remove one fresh offline score container."""


@dataclass(slots=True)
class DockerScoreRunner(ProcessRunner):
    """Translate one trusted evaluator invocation into one isolated score run."""

    executor: ScoreExecutor
    score_image: str
    clean_checkout: Path
    driver_root: Path
    limits: ResourceLimits
    run_token_factory: Callable[[], str] = field(
        default=lambda: secrets.token_hex(8),
        repr=False,
    )
    ownership_nonce_factory: Callable[[], str] = field(
        default=lambda: secrets.token_hex(16),
        repr=False,
    )
    trusted_driver_digest: str = INJECTED_DRIVER_SHA256
    _used_run_ids: set[str] = field(default_factory=set, init=False, repr=False)
    _used_ownership_nonces: set[str] = field(
        default_factory=set,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self.clean_checkout = _canonical_directory(
            self.clean_checkout,
            label="clean checkout",
        )
        self.driver_root = _canonical_directory(
            self.driver_root,
            label="trusted driver root",
        )
        if _paths_overlap(self.clean_checkout, self.driver_root):
            raise UnsafeScoreInvocation("clean checkout and trusted driver root must not overlap")
        if not re.fullmatch(r"[0-9a-f]{64}", self.trusted_driver_digest):
            raise UnsafeScoreInvocation("trusted driver digest must be lowercase SHA-256")

    def run(self, invocation: ProcessInvocation) -> ProcessOutput:
        """Run exactly one case through a fresh, network-disabled container."""

        driver = self._validate_invocation(invocation)
        run_id, ownership_nonce = self._allocate_identity()
        spec = ScoreRunSpec(
            run_id=run_id,
            score_image=self.score_image,
            clean_checkout=self.clean_checkout,
            limits=self.limits,
            case_input=_encode_stdin(invocation.stdin),
            ownership_nonce=ownership_nonce,
        )
        result = self.executor.execute_score(spec)
        if result.cleanup_errors:
            raise UnsafeScoreInvocation("Docker score cleanup failed")
        if _sha256_file(driver) != self.trusted_driver_digest:
            raise UnsafeScoreInvocation("driver changed during score execution")
        if result.timed_out or result.status == "timed_out":
            raise subprocess.TimeoutExpired(
                invocation.argv,
                invocation.timeout_seconds,
                output=result.stdout,
                stderr=result.stderr,
            )
        if result.output_limited or result.status == "output_limited":
            raise ScoreOutputLimitExceeded("score container exceeded its output limit")
        if result.status == "completed" and result.returncode != 0:
            raise UnsafeScoreInvocation(
                "Docker score result reported completion with a failing exit code"
            )
        if result.status == "failed" and result.returncode == 0:
            raise UnsafeScoreInvocation(
                "Docker score result reported failure with a successful exit code"
            )
        return ProcessOutput(
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )

    def _validate_invocation(self, invocation: ProcessInvocation) -> Path:
        _validate_checkout_tree(self.clean_checkout)
        if invocation.cwd != self.clean_checkout:
            raise UnsafeScoreInvocation("working directory must be the configured clean checkout")
        if len(invocation.argv) != 4:
            raise UnsafeScoreInvocation("score argv must contain exactly four arguments")
        if invocation.argv[0] != sys.executable or invocation.argv[1] != "-I":
            raise UnsafeScoreInvocation(
                "score argv must invoke the trusted isolated Python interpreter"
            )
        if any(not value or "\x00" in value for value in invocation.argv):
            raise UnsafeScoreInvocation("score argv contains an unsafe argument")

        expected_source = self.clean_checkout / "src"
        source = Path(invocation.argv[3])
        if source != expected_source:
            raise UnsafeScoreInvocation("task source must be the checkout src directory")
        _require_canonical_directory_within(
            source,
            root=self.clean_checkout,
            label="task source",
        )
        driver = _validate_driver(
            Path(invocation.argv[2]),
            root=self.driver_root,
            expected_digest=self.trusted_driver_digest,
        )
        _validate_environment(invocation.env)
        if invocation.timeout_seconds != float(self.limits.wall_seconds):
            raise UnsafeScoreInvocation("process timeout must equal the frozen task wall limit")
        return driver

    def _allocate_identity(self) -> tuple[str, str]:
        token = self.run_token_factory()
        if not _RUN_TOKEN_RE.fullmatch(token):
            raise UnsafeScoreInvocation(
                "run token factory must return 16 lowercase hexadecimal characters"
            )
        run_id = f"score-{token}"
        if run_id in self._used_run_ids:
            raise UnsafeScoreInvocation("run identity was already used")

        ownership_nonce = self.ownership_nonce_factory()
        if not _OWNERSHIP_NONCE_RE.fullmatch(ownership_nonce):
            raise UnsafeScoreInvocation(
                "ownership nonce factory must return 32 lowercase hexadecimal characters"
            )
        if ownership_nonce in self._used_ownership_nonces:
            raise UnsafeScoreInvocation("ownership nonce was already used")
        self._used_run_ids.add(run_id)
        self._used_ownership_nonces.add(ownership_nonce)
        return run_id, ownership_nonce


def _canonical_directory(path: Path, *, label: str) -> Path:
    if not path.is_absolute():
        raise UnsafeScoreInvocation(f"{label} must be absolute")
    if path.is_symlink():
        raise UnsafeScoreInvocation(f"{label} must not be a symlink")
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise UnsafeScoreInvocation(f"{label} does not exist") from error
    if resolved != path or not resolved.is_dir():
        raise UnsafeScoreInvocation(f"{label} must be a canonical directory without symlinks")
    return resolved


def _require_canonical_directory_within(
    path: Path,
    *,
    root: Path,
    label: str,
) -> None:
    if not path.is_absolute() or not path.is_relative_to(root):
        raise UnsafeScoreInvocation(f"{label} escapes its trusted root")
    if path.is_symlink():
        raise UnsafeScoreInvocation(f"{label} must not be a symlink")
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise UnsafeScoreInvocation(f"{label} does not exist") from error
    if resolved != path or not resolved.is_dir():
        raise UnsafeScoreInvocation(f"{label} must be a canonical directory without symlinks")


def _validate_checkout_tree(root: Path) -> None:
    try:
        entries = (root, *root.rglob("*"))
        for entry in entries:
            metadata = entry.lstat()
            if stat.S_ISLNK(metadata.st_mode):
                raise UnsafeScoreInvocation("checkout contains a symlink")
            if not (stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode)):
                raise UnsafeScoreInvocation("checkout contains a special file")
            if entry.name in {".git", "docker.sock"}:
                raise UnsafeScoreInvocation("checkout contains a forbidden host artifact")
    except UnsafeScoreInvocation:
        raise
    except OSError as error:
        raise UnsafeScoreInvocation("checkout could not be validated") from error


def _validate_driver(
    path: Path,
    *,
    root: Path,
    expected_digest: str,
) -> Path:
    if not path.is_absolute():
        raise UnsafeScoreInvocation("driver must be inside the trusted driver root")
    candidate = path.resolve(strict=False)
    if not candidate.is_relative_to(root):
        raise UnsafeScoreInvocation("driver must be inside the trusted driver root")
    if (
        candidate.name != "driver.py"
        or candidate.parent.parent != root
        or not candidate.parent.name.startswith("rsi-injected-driver-")
    ):
        raise UnsafeScoreInvocation("driver must use the evaluator's one-use temporary path")
    if path.is_symlink():
        raise UnsafeScoreInvocation("driver must be a regular file without symlinks")
    try:
        resolved = path.resolve(strict=True)
        metadata = resolved.lstat()
    except OSError as error:
        raise UnsafeScoreInvocation("driver must be a regular file") from error
    if resolved != candidate or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise UnsafeScoreInvocation("driver must be a regular file without symlinks")
    for relative_parent in resolved.relative_to(root).parents:
        if relative_parent == Path():
            continue
        if (root / relative_parent).is_symlink():
            raise UnsafeScoreInvocation("driver must be a regular file without symlinks")
    if _sha256_file(resolved) != expected_digest:
        raise UnsafeScoreInvocation("driver digest does not match the trusted evaluator")
    return resolved


def _validate_environment(environment: Mapping[str, str]) -> None:
    if frozenset(environment) != _EXPECTED_ENVIRONMENT:
        raise UnsafeScoreInvocation("score environment does not match the evaluator contract")
    if (
        environment["PYTHONDONTWRITEBYTECODE"] != "1"
        or environment["PYTHONNOUSERSITE"] != "1"
        or not environment["PATH"]
    ):
        raise UnsafeScoreInvocation("score environment contains an unsafe value")
    if any("\x00" in value or "\n" in value for value in environment.values()):
        raise UnsafeScoreInvocation("score environment contains an unsafe value")


def _encode_stdin(document: str) -> bytes:
    try:
        return document.encode("utf-8")
    except UnicodeEncodeError as error:
        raise UnsafeScoreInvocation("score stdin must be UTF-8") from error


def _sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise UnsafeScoreInvocation("driver could not be read safely") from error


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)
