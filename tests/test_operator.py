from __future__ import annotations

import hashlib
from decimal import Decimal
from pathlib import Path

from rsi.database import Database
from rsi.models import ScoreVector
from rsi.operator import build_report


def _score(task_id: str, *, passed: bool) -> ScoreVector:
    return ScoreVector(
        successful_runs=int(passed),
        total_runs=1,
        invalid_runs=0,
        task_passes={task_id: passed},
        usd_cost=Decimal("0.01"),
        wall_seconds=0.1,
    )


def _finish_audit(
    database: Database,
    *,
    experiment_id: int,
    organism_id: int,
    task_id: str,
    passed: bool,
) -> None:
    evaluation_id = database.create_or_get_evaluation(
        experiment_id=experiment_id,
        organism_id=organism_id,
        task_id=task_id,
        split="audit",
        repetition=0,
        purpose="audit",
        case_set="hidden",
    )
    database.start_evaluation(evaluation_id)
    digest = hashlib.sha256(f"{organism_id}:{task_id}".encode()).hexdigest()
    database.finish_evaluation(
        evaluation_id,
        status="valid",
        score=_score(task_id, passed=passed),
        artifact_digest=digest,
        artifact_kind="evaluation-result",
        artifact_size_bytes=1,
        artifact_relative_path=f"evaluations/{digest}.json",
        detail="audit fixture",
    )


def test_audit_report_compares_candidate_to_original_baseline_not_lineage_parent(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "results.sqlite")
    database.migrate()
    manifest = '{"iterations":1,"max_usd":"5"}'
    experiment_id = database.create_experiment(
        hashlib.sha256(manifest.encode()).hexdigest(),
        manifest,
    )
    baseline_id = database.register_baseline_organism(
        experiment_id=experiment_id,
        source_hash="1" * 64,
        source_artifact_size_bytes=1,
        source_artifact_relative_path=f"sources/{'1' * 64}.tar",
        development_score=_score("development-task", passed=True),
    )
    intermediary_id = database.create_organism(
        experiment_id,
        "2" * 64,
        baseline_id,
        "rejected",
    )
    candidate_id = database.create_organism(
        experiment_id,
        "3" * 64,
        intermediary_id,
        "promoted",
    )
    _finish_audit(
        database,
        experiment_id=experiment_id,
        organism_id=baseline_id,
        task_id="audit-task",
        passed=True,
    )
    _finish_audit(
        database,
        experiment_id=experiment_id,
        organism_id=candidate_id,
        task_id="audit-task",
        passed=False,
    )

    report = build_report(database, experiment_id=experiment_id, data_root=tmp_path)

    candidate_audit = next(
        summary
        for summary in report.evaluations
        if summary.organism_id == candidate_id and summary.split == "audit"
    )
    assert candidate_audit.regressions == ("audit-task",)
    assert "development-task" not in candidate_audit.regressions
