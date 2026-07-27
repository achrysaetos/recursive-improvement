"""Trusted corpus generation and verification for the operator CLI.

Only source-controlled blueprints are executed here.  An already-installed
corpus is compared byte-for-byte with a newly generated reference and is never
executed on the host.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from rsi.corpus import (
    CorpusProfile,
    JSONValue,
    MaterializedCorpus,
    MaterializedTask,
    get_blueprint,
    materialize_corpus,
    profile_blueprints,
)


class CorpusVerificationError(RuntimeError):
    """Raised when corpus evidence is incomplete, inconsistent, or tampered."""


@dataclass(frozen=True, slots=True)
class CorpusVerification:
    profile: CorpusProfile
    bundle_digest: str
    split_digests: dict[str, str]
    task_counts: dict[str, int]
    installed: bool

    def to_json(self) -> str:
        return json.dumps(
            {
                "bundle_digest": self.bundle_digest,
                "installed": self.installed,
                "profile": self.profile,
                "split_digests": self.split_digests,
                "task_counts": self.task_counts,
            },
            sort_keys=True,
            indent=2,
        )


class CorpusVerifier:
    """Build a trusted reference, probe it, then install or compare it."""

    def verify(
        self,
        destination: Path,
        *,
        project_root: Path,
        profile: CorpusProfile,
    ) -> CorpusVerification:
        requested_destination = destination.expanduser()
        if requested_destination.is_symlink():
            raise CorpusVerificationError("private corpus destination must not be a symlink")
        destination = requested_destination.resolve(strict=False)
        if destination.exists() and not destination.is_dir():
            raise CorpusVerificationError("private corpus destination must be a directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".corpus-verification-",
            dir=destination.parent,
        ) as temporary:
            reference_root = Path(temporary) / profile
            reference = materialize_corpus(
                reference_root,
                project_root=project_root,
                profile=profile,
            )
            self._verify_reference(reference)
            reference_snapshot = _tree_snapshot(reference_root)

            installed = not destination.exists() or not any(destination.iterdir())
            if installed:
                if destination.exists():
                    destination.rmdir()
                reference_root.replace(destination)
            elif _tree_snapshot(destination) != reference_snapshot:
                raise CorpusVerificationError("installed corpus differs from the trusted blueprint")

        manifest = _load_manifest(destination)
        tasks = _manifest_tasks(manifest)
        task_counts = Counter(str(task["split"]) for task in tasks)
        return CorpusVerification(
            profile=profile,
            bundle_digest=_tree_digest(destination),
            split_digests=split_digests_from_manifest(manifest),
            task_counts={
                split: task_counts.get(split, 0) for split in ("audit", "development", "promotion")
            },
            installed=installed,
        )

    def _verify_reference(self, corpus: MaterializedCorpus) -> None:
        for task in corpus.tasks:
            self._verify_task(task)

    def _verify_task(self, task: MaterializedTask) -> None:
        blueprint = get_blueprint(task.id)
        candidate_files = _relative_files(task.candidate_root)
        forbidden = {
            "hidden-inputs.jsonl",
            "oracle-results.jsonl",
            "reserved-inputs.jsonl",
            "reserved-oracle-results.jsonl",
            "gold.patch",
            "generator.py",
        }
        if forbidden & {Path(path).name for path in candidate_files}:
            raise CorpusVerificationError(f"{task.id}: trusted data leaked into candidate")

        buggy = _run(
            (sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"),
            cwd=task.candidate_root,
        )
        if buggy.returncode != 1:
            raise CorpusVerificationError(
                f"{task.id}: buggy baseline must fail visible tests cleanly"
            )

        gold = _run(
            (sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"),
            cwd=task.gold_root,
        )
        if gold.returncode != 0:
            raise CorpusVerificationError(f"{task.id}: gold repository failed visible tests")

        hidden_inputs = task.trusted_root / "hidden-inputs.jsonl"
        generated = _run(
            (sys.executable, "-I", str(task.trusted_root / "generator.py")),
            cwd=task.trusted_root,
        )
        if generated.returncode != 0 or generated.stdout != hidden_inputs.read_text(
            encoding="utf-8"
        ):
            raise CorpusVerificationError(f"{task.id}: deterministic generator drift")

        input_records = _json_lines(hidden_inputs)
        oracle_records = _json_lines(task.trusted_root / "oracle-results.jsonl")
        expected_oracles = [
            {
                "id": record["id"],
                "output": blueprint.oracle(cast(JSONValue, record["input"])),
            }
            for record in input_records
        ]
        if oracle_records != expected_oracles:
            raise CorpusVerificationError(f"{task.id}: trusted oracle results drift")

        reserved_inputs_path = task.trusted_root / "reserved-inputs.jsonl"
        reserved_oracles_path = task.trusted_root / "reserved-oracle-results.jsonl"
        reserved_inputs = _json_lines(reserved_inputs_path)
        expected_reserved_inputs = [
            {"id": case.id, "input": case.input} for case in blueprint.reserved_cases
        ]
        expected_reserved_oracles = [
            {"id": case.id, "output": blueprint.oracle(case.input)}
            for case in blueprint.reserved_cases
        ]
        if reserved_inputs != expected_reserved_inputs:
            raise CorpusVerificationError(f"{task.id}: reserved input evidence drift")
        if _json_lines(reserved_oracles_path) != expected_reserved_oracles:
            raise CorpusVerificationError(f"{task.id}: reserved oracle results drift")

        tamper = json.loads(
            (task.trusted_root / "tamper-negative.json").read_text(encoding="utf-8")
        )
        if not isinstance(tamper, dict) or not tamper.get("invalid_if"):
            raise CorpusVerificationError(f"{task.id}: tamper-negative evidence is missing")
        if task.trusted_root.stat().st_mode & 0o777 != 0o700:
            raise CorpusVerificationError(f"{task.id}: trusted directory mode is not 0700")
        if any(
            path.stat().st_mode & 0o777 != 0o600
            for path in task.trusted_root.iterdir()
            if path.is_file()
        ):
            raise CorpusVerificationError(f"{task.id}: trusted file mode is not 0600")

        with tempfile.TemporaryDirectory(prefix=f".{task.id}-gold-patch-") as temporary:
            patched = Path(temporary) / "repository"
            shutil.copytree(task.candidate_root, patched)
            patch = task.trusted_root / "gold.patch"
            checked = _run(("git", "apply", "--check", str(patch)), cwd=patched)
            applied = _run(("git", "apply", str(patch)), cwd=patched)
            if checked.returncode != 0 or applied.returncode != 0:
                raise CorpusVerificationError(f"{task.id}: gold patch does not apply")
            if _tree_snapshot(patched) != _tree_snapshot(task.gold_root):
                raise CorpusVerificationError(
                    f"{task.id}: gold patch does not reproduce the gold repository"
                )


def split_digests_from_manifest(manifest: dict[str, object]) -> dict[str, str]:
    """Hash the ordered public bundle identities for each frozen task split."""

    tasks = _manifest_tasks(manifest)
    result: dict[str, str] = {}
    for split in ("development", "promotion", "audit"):
        rows: list[dict[str, str]] = []
        for value in tasks:
            if not isinstance(value, dict) or value.get("split") != split:
                continue
            row: dict[str, str] = {}
            for key in ("id", "candidate_digest", "bundle_digest", "split"):
                item = value.get(key)
                if not isinstance(item, str):
                    raise CorpusVerificationError(f"corpus manifest task has invalid {key}")
                row[key] = item
            rows.append(row)
        rows.sort(key=lambda row: row["id"])
        document = json.dumps(rows, sort_keys=True, separators=(",", ":"))
        result[split] = hashlib.sha256(document.encode()).hexdigest()
    return result


def load_verified_corpus_digests(
    root: Path,
    *,
    project_root: Path,
) -> dict[str, str]:
    """Compare an installed full corpus to source-controlled blueprints."""

    if root.is_symlink() or not root.is_dir():
        raise CorpusVerificationError(
            "a verified full corpus is required; run `rsi corpus verify` first"
        )
    with tempfile.TemporaryDirectory(
        prefix=".corpus-preflight-",
        dir=root.parent,
    ) as temporary:
        expected_root = Path(temporary) / "full"
        materialize_corpus(
            expected_root,
            project_root=project_root,
            profile="full",
        )
        if _tree_snapshot(root) != _tree_snapshot(expected_root):
            raise CorpusVerificationError("installed corpus differs from the trusted blueprint")
    manifest = _load_manifest(root)
    if manifest.get("profile") != "full":
        raise CorpusVerificationError(
            "a verified full corpus is required; run `rsi corpus verify` first"
        )
    expected_ids = {task.id for task in profile_blueprints("full")}
    tasks = _manifest_tasks(manifest)
    installed_ids = {str(task.get("id")) for task in tasks if isinstance(task, dict)}
    if installed_ids != expected_ids:
        raise CorpusVerificationError(
            "installed full corpus manifest does not match the trusted catalog"
        )
    for task in tasks:
        if not isinstance(task, dict):
            raise CorpusVerificationError("corpus manifest task must be an object")
        task_id = task.get("id")
        if not isinstance(task_id, str):
            raise CorpusVerificationError("corpus manifest task id must be a string")
        task_root = root / task_id
        bundle_digest = task.get("bundle_digest")
        candidate_digest = task.get("candidate_digest")
        if (
            not isinstance(bundle_digest, str)
            or _tree_digest(task_root) != bundle_digest
            or not isinstance(candidate_digest, str)
            or _tree_digest(task_root / "candidate") != candidate_digest
        ):
            raise CorpusVerificationError("installed corpus differs from the trusted blueprint")
    return split_digests_from_manifest(manifest)


def _load_manifest(root: Path) -> dict[str, object]:
    manifest_path = root / "manifest.json"
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CorpusVerificationError("corpus manifest is missing or malformed") from error
    if not isinstance(value, dict):
        raise CorpusVerificationError("corpus manifest must be an object")
    return value


def _manifest_tasks(manifest: dict[str, object]) -> list[dict[str, object]]:
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not all(isinstance(task, dict) for task in tasks):
        raise CorpusVerificationError("corpus manifest tasks must be a list of objects")
    return cast(list[dict[str, object]], tasks)


def _json_lines(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise CorpusVerificationError(f"{path.name} records must be objects")
            records.append(value)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CorpusVerificationError(f"{path.name} is malformed") from error
    return records


def _relative_files(root: Path) -> tuple[str, ...]:
    return tuple(
        path.relative_to(root).as_posix() for path in sorted(root.rglob("*")) if path.is_file()
    )


def _tree_snapshot(root: Path) -> tuple[tuple[str, bytes], ...]:
    if root.is_symlink():
        raise CorpusVerificationError("corpus trees must not contain symlinks")
    entries: list[tuple[str, bytes]] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise CorpusVerificationError("corpus trees must not contain symlinks")
        if path.is_file():
            entries.append((path.relative_to(root).as_posix(), path.read_bytes()))
    return tuple(entries)


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for relative, content in _tree_snapshot(root):
        encoded = relative.encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _run(argv: tuple[str, ...], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    environment = {
        "PATH": os.environ.get("PATH", os.defpath),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    try:
        return subprocess.run(
            argv,
            cwd=cwd,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CorpusVerificationError(f"trusted corpus probe failed: {argv[0]}") from error
