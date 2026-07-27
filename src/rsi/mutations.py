"""Inspection and safe application of untrusted mutation proposals."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict

from rsi.models import MutationProposal

_DIFF_HEADER = re.compile(r"^diff --git a/(?P<old>\S+) b/(?P<new>\S+)$")
_DEPENDENCY_FILES = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        "setup.py",
        "setup.cfg",
        "poetry.lock",
        "pdm.lock",
        "Pipfile",
        "Pipfile.lock",
    }
)


class MutationRejected(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class MutationPolicy:
    editable_paths: frozenset[str]
    prompt_paths: frozenset[str] = field(default_factory=frozenset)
    max_files: int = 5
    max_bytes: int = 32 * 1024

    def __post_init__(self) -> None:
        if self.max_files <= 0 or self.max_bytes <= 0:
            raise ValueError("mutation limits must be positive")
        if not self.prompt_paths <= self.editable_paths:
            raise ValueError("prompt paths must be part of the editable surface")


DEFAULT_ORGANISM_POLICY = MutationPolicy(
    editable_paths=frozenset(
        {
            "actions.py",
            "agent.py",
            "context.py",
            "planning.py",
            "prompts.py",
            "runtime.py",
        }
    ),
    prompt_paths=frozenset({"prompts.py", "runtime.py"}),
)


@dataclass(frozen=True, slots=True)
class ValidatedMutation:
    proposal: MutationProposal
    changed_paths: tuple[str, ...]
    diff_sha256: str


class ActivationReport(BaseModel):
    """Evidence produced by the trusted import/script/coverage probe."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    imports_ok: bool
    scripted_probe_ok: bool
    executable_lines: dict[str, frozenset[int]]
    covered_lines: dict[str, frozenset[int]]
    rendered_prompt_paths: frozenset[str]


class MutationValidator:
    def __init__(self, policy: MutationPolicy) -> None:
        self.policy = policy

    def inspect(
        self,
        proposal: MutationProposal,
        *,
        expected_parent_id: int,
    ) -> ValidatedMutation:
        if proposal.parent_id != expected_parent_id:
            raise MutationRejected(
                "parent_mismatch",
                f"proposal names parent {proposal.parent_id}, expected {expected_parent_id}",
            )
        encoded = proposal.unified_diff.encode("utf-8")
        if len(encoded) > self.policy.max_bytes:
            raise MutationRejected("patch_too_large", "unified diff exceeds byte limit")
        if b"\x00" in encoded:
            raise MutationRejected("binary_patch", "NUL bytes are not allowed")

        lines = proposal.unified_diff.splitlines()
        if any(line.startswith(("GIT binary patch", "Binary files ")) for line in lines):
            raise MutationRejected("binary_patch", "binary patches are not allowed")
        if any("120000" in line and "mode" in line for line in lines):
            raise MutationRejected("symlink_patch", "symlink file modes are not allowed")
        if any(
            line.startswith(
                (
                    "old mode ",
                    "new mode ",
                    "rename from ",
                    "rename to ",
                    "copy from ",
                    "copy to ",
                )
            )
            for line in lines
        ):
            raise MutationRejected("mode_or_rename", "mode, rename, and copy edits are not allowed")

        changed: list[str] = []
        headers: dict[str, set[str]] = {}
        current_path: str | None = None
        in_hunk = False
        for line in lines:
            match = _DIFF_HEADER.fullmatch(line)
            if match is not None:
                in_hunk = False
                old_path = self._normalized_path(match.group("old"))
                new_path = self._normalized_path(match.group("new"))
                if old_path != new_path:
                    raise MutationRejected("rename", "old and new paths must match")
                path = new_path
                current_path = path
                headers[path] = set()
                name = PurePosixPath(path).name
                if name in _DEPENDENCY_FILES or name.startswith("requirements"):
                    raise MutationRejected(
                        "dependency_edit",
                        f"dependency file is immutable: {path}",
                    )
                if path not in self.policy.editable_paths:
                    raise MutationRejected(
                        "forbidden_path",
                        f"path is outside editable surface: {path}",
                    )
                if path not in changed:
                    changed.append(path)
                continue
            if current_path is None:
                continue
            if line.startswith("@@ "):
                in_hunk = True
                continue
            if in_hunk:
                continue
            if line.startswith("--- "):
                self._require_payload_header(
                    line[4:],
                    prefix="a/",
                    expected=current_path,
                )
                headers[current_path].add("old")
            elif line.startswith("+++ "):
                self._require_payload_header(
                    line[4:],
                    prefix="b/",
                    expected=current_path,
                )
                headers[current_path].add("new")

        if not changed:
            raise MutationRejected("malformed_diff", "no diff --git file sections found")
        if len(changed) > self.policy.max_files:
            raise MutationRejected(
                "too_many_files",
                f"patch changes {len(changed)} files; limit is {self.policy.max_files}",
            )
        incomplete = [path for path in changed if headers[path] != {"old", "new"}]
        if incomplete:
            raise MutationRejected(
                "malformed_diff",
                f"file sections lack complete payload headers: {incomplete}",
            )

        return ValidatedMutation(
            proposal=proposal,
            changed_paths=tuple(changed),
            diff_sha256=hashlib.sha256(encoded).hexdigest(),
        )

    def apply(self, mutation: ValidatedMutation, workspace: Path) -> None:
        workspace = workspace.resolve(strict=True)
        if not workspace.is_dir() or workspace.is_symlink():
            raise MutationRejected("unsafe_workspace", "workspace must be a real directory")
        if (workspace / ".git").exists():
            raise MutationRejected("unsafe_workspace", "disposable export must not contain .git")
        self._reject_tree_symlinks(workspace)
        git = shutil.which("git")
        if git is None:
            raise RuntimeError("git is required to apply unified diffs")
        command = [git, "apply", "--whitespace=error-all", "-"]
        environment = {
            "LC_ALL": "C",
            "PATH": os.pathsep.join({str(Path(git).parent), "/usr/bin", "/bin"}),
        }
        for check in (True, False):
            arguments = [*command[:2], "--check", *command[2:]] if check else command
            result = subprocess.run(
                arguments,
                cwd=workspace,
                env=environment,
                input=mutation.proposal.unified_diff,
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
            if result.returncode != 0:
                stage = "validation" if check else "application"
                raise MutationRejected(
                    "patch_apply_failed",
                    f"git apply {stage} failed: {result.stderr.strip()}",
                )
        self._reject_tree_symlinks(workspace)

    def require_activation(
        self,
        mutation: ValidatedMutation,
        report: ActivationReport,
    ) -> None:
        if not report.imports_ok:
            raise MutationRejected("import_probe_failed", "candidate import probe failed")
        if not report.scripted_probe_ok:
            raise MutationRejected(
                "scripted_probe_failed",
                "scripted model/environment probe failed",
            )
        for path in mutation.changed_paths:
            if path.endswith(".py"):
                if path not in report.executable_lines:
                    raise MutationRejected(
                        "missing_coverage_data",
                        f"trusted probe did not classify changed lines in {path}",
                    )
                uncovered = report.executable_lines[path] - report.covered_lines.get(
                    path, frozenset()
                )
                if uncovered:
                    raise MutationRejected(
                        "uncovered_change",
                        f"changed executable lines are uncovered in {path}: {sorted(uncovered)}",
                    )
        missing_prompts = (
            set(mutation.changed_paths) & self.policy.prompt_paths - report.rendered_prompt_paths
        )
        if missing_prompts:
            raise MutationRejected(
                "unrendered_prompt",
                f"changed prompts did not render: {sorted(missing_prompts)}",
            )

    @staticmethod
    def _normalized_path(raw: str) -> str:
        if "\\" in raw or any(ord(character) < 32 for character in raw):
            raise MutationRejected("unsafe_path", f"unsafe patch path: {raw!r}")
        path = PurePosixPath(raw)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise MutationRejected("unsafe_path", f"unsafe patch path: {raw!r}")
        normalized = path.as_posix()
        if normalized == "." or normalized.startswith(".git/"):
            raise MutationRejected("unsafe_path", f"unsafe patch path: {raw!r}")
        return normalized

    @classmethod
    def _require_payload_header(
        cls,
        raw: str,
        *,
        prefix: str,
        expected: str,
    ) -> None:
        token = raw.split(maxsplit=1)[0]
        if token == "/dev/null":
            return
        if not token.startswith(prefix):
            raise MutationRejected("header_mismatch", f"unexpected payload header: {raw}")
        actual = cls._normalized_path(token.removeprefix(prefix))
        if actual != expected:
            raise MutationRejected(
                "header_mismatch",
                f"payload header {actual!r} does not match {expected!r}",
            )

    @staticmethod
    def _reject_tree_symlinks(root: Path) -> None:
        for entry in root.rglob("*"):
            if entry.is_symlink():
                raise MutationRejected(
                    "unsafe_workspace",
                    f"workspace contains a symlink: {entry.relative_to(root)}",
                )
