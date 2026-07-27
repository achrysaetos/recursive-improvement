from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from rsi.corpus import materialize_corpus
from rsi.corpus_verifier import (
    CorpusVerificationError,
    load_verified_corpus_digests,
)


def test_paid_preflight_compares_installed_corpus_to_trusted_blueprints(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    corpus_root = tmp_path / "runtime" / "private-corpus" / "full"
    materialize_corpus(
        corpus_root,
        project_root=project_root,
        profile="full",
    )
    candidate = corpus_root / "csv_fields" / "candidate"
    (candidate / "README.md").write_text("operator-forged corpus\n", encoding="utf-8")

    manifest_path = corpus_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    task = next(value for value in manifest["tasks"] if value["id"] == "csv_fields")
    task["candidate_digest"] = _tree_digest(candidate)
    task["bundle_digest"] = _tree_digest(corpus_root / "csv_fields")
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(CorpusVerificationError, match="trusted blueprint"):
        load_verified_corpus_digests(corpus_root, project_root=project_root)


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        relative = path.relative_to(root).as_posix().encode()
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()
