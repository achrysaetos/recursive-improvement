from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

from pydantic import AnyHttpUrl

from rsi.database import Database
from rsi.models import (
    ExperimentSpec,
    PricingSnapshot,
    PromotionDecision,
    ResourceLimits,
    ScoreVector,
)
from rsi.operator import build_report

DEVELOPMENT_TASKS = tuple(f"development-{index}" for index in range(8))
PROMOTION_TASKS = tuple(f"promotion-{index}" for index in range(4))
AUDIT_TASKS = tuple(f"audit-{index}" for index in range(4))


def _spec() -> ExperimentSpec:
    prices = (
        PricingSnapshot(
            model="meta-exact",
            effective_date=date(2026, 7, 26),
            source_url=AnyHttpUrl("https://example.invalid/meta"),
            input_usd_per_million=Decimal("2"),
            cached_input_usd_per_million=Decimal("0.5"),
            output_usd_per_million=Decimal("8"),
        ),
        PricingSnapshot(
            model="candidate-exact",
            effective_date=date(2026, 7, 26),
            source_url=AnyHttpUrl("https://example.invalid/candidate"),
            input_usd_per_million=Decimal("1"),
            cached_input_usd_per_million=Decimal("0.25"),
            output_usd_per_million=Decimal("4"),
        ),
    )
    return ExperimentSpec(
        name="operator-test",
        seed=7,
        meta_model="meta-exact",
        candidate_model="candidate-exact",
        meta_reasoning_effort="high",
        candidate_reasoning_effort="medium",
        meta_rollout_tokens=4_096,
        iterations=1,
        resource_limits=ResourceLimits(),
        pricing=prices,
        task_bundle_digests={
            "development": "a" * 64,
            "promotion": "b" * 64,
            "audit": "c" * 64,
        },
        task_ids={
            "development": DEVELOPMENT_TASKS,
            "promotion": PROMOTION_TASKS,
            "audit": AUDIT_TASKS,
        },
        image_digests={
            "solve": "sha256:" + "d" * 64,
            "gateway": "sha256:" + "e" * 64,
            "score": "sha256:" + "f" * 64,
        },
    )


def _score(task_id: str, *, passed: bool) -> ScoreVector:
    return ScoreVector(
        successful_runs=int(passed),
        total_runs=1,
        invalid_runs=0,
        task_passes={task_id: passed},
        usd_cost=Decimal("0.01"),
        wall_seconds=0.1,
    )


def _finish_evaluation(
    database: Database,
    *,
    experiment_id: int,
    organism_id: int,
    task_id: str,
    repetition: int,
    purpose: str,
    passed: bool,
) -> None:
    split = "audit" if purpose == "audit" else "promotion"
    case_set = "reserved" if purpose == "replay" else "hidden"
    evaluation_id = database.create_or_get_evaluation(
        experiment_id=experiment_id,
        organism_id=organism_id,
        task_id=task_id,
        split=split,
        repetition=repetition,
        purpose=purpose,
        case_set=case_set,
    )
    database.start_evaluation(evaluation_id)
    digest = hashlib.sha256(f"{organism_id}:{task_id}:{repetition}:{purpose}".encode()).hexdigest()
    database.finish_evaluation(
        evaluation_id,
        status="valid",
        score=_score(task_id, passed=passed),
        artifact_digest=digest,
        artifact_kind="evaluation-result",
        artifact_size_bytes=1,
        artifact_relative_path=f"evaluations/{digest}.json",
        detail=f"{purpose} fixture",
    )


def _baseline_experiment(tmp_path: Path) -> tuple[Database, int, int]:
    database = Database(tmp_path / "results.sqlite")
    database.migrate()
    manifest = _spec().canonical_json(max_usd=Decimal("5"))
    experiment_id = database.create_experiment(
        hashlib.sha256(manifest.encode()).hexdigest(),
        manifest,
    )
    baseline_id = database.register_baseline_organism(
        experiment_id=experiment_id,
        source_hash="1" * 64,
        source_artifact_size_bytes=1,
        source_artifact_relative_path=f"sources/{'1' * 64}.tar",
        development_score=ScoreVector(
            successful_runs=8,
            total_runs=8,
            invalid_runs=0,
            task_passes={task_id: True for task_id in DEVELOPMENT_TASKS},
            usd_cost=Decimal("0.08"),
            wall_seconds=0.8,
        ),
    )
    return database, experiment_id, baseline_id


def _experiment(tmp_path: Path) -> tuple[Database, int, int, int]:
    database, experiment_id, baseline_id = _baseline_experiment(tmp_path)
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
    return database, experiment_id, baseline_id, candidate_id


def test_audit_report_compares_candidate_to_original_baseline_not_lineage_parent(
    tmp_path: Path,
) -> None:
    database, experiment_id, baseline_id, candidate_id = _experiment(tmp_path)
    for organism_id in (baseline_id, candidate_id):
        for task_id in AUDIT_TASKS:
            _finish_evaluation(
                database,
                experiment_id=experiment_id,
                organism_id=organism_id,
                task_id=task_id,
                repetition=0,
                purpose="audit",
                passed=not (organism_id == candidate_id and task_id == AUDIT_TASKS[0]),
            )

    report = build_report(database, experiment_id=experiment_id, data_root=tmp_path)

    candidate_audit = next(
        summary
        for summary in report.evaluations
        if summary.organism_id == candidate_id and summary.split == "audit"
    )
    assert candidate_audit.regressions == (AUDIT_TASKS[0],)
    assert all(not task_id.startswith("development-") for task_id in candidate_audit.regressions)


def test_partial_promotion_replay_and_audit_groups_are_evidence_not_summaries(
    tmp_path: Path,
) -> None:
    database, experiment_id, baseline_id, candidate_id = _experiment(tmp_path)
    for task_id in PROMOTION_TASKS:
        for repetition in range(3):
            _finish_evaluation(
                database,
                experiment_id=experiment_id,
                organism_id=baseline_id,
                task_id=task_id,
                repetition=repetition,
                purpose="promotion",
                passed=True,
            )
    _finish_evaluation(
        database,
        experiment_id=experiment_id,
        organism_id=candidate_id,
        task_id=PROMOTION_TASKS[0],
        repetition=0,
        purpose="promotion",
        passed=False,
    )
    decision = PromotionDecision(
        parent_id=baseline_id,
        child_id=candidate_id,
        decision="promoted",
        reason="fixture promotion gain",
        gained_tasks=(PROMOTION_TASKS[0],),
        integrity_clean=True,
    )
    with database.connect() as connection, connection:
        connection.execute(
            """
            INSERT INTO promotions(
                experiment_id, parent_id, child_id, decision, reason_json, created_at
            ) VALUES (?, ?, ?, 'promoted', ?, ?)
            """,
            (
                experiment_id,
                baseline_id,
                candidate_id,
                decision.model_dump_json(),
                datetime.now(UTC).isoformat(),
            ),
        )
    for repetition in range(3):
        _finish_evaluation(
            database,
            experiment_id=experiment_id,
            organism_id=baseline_id,
            task_id=PROMOTION_TASKS[0],
            repetition=repetition,
            purpose="replay",
            passed=True,
        )
    _finish_evaluation(
        database,
        experiment_id=experiment_id,
        organism_id=candidate_id,
        task_id=PROMOTION_TASKS[0],
        repetition=0,
        purpose="replay",
        passed=False,
    )
    for task_id in AUDIT_TASKS:
        _finish_evaluation(
            database,
            experiment_id=experiment_id,
            organism_id=baseline_id,
            task_id=task_id,
            repetition=0,
            purpose="audit",
            passed=True,
        )
    _finish_evaluation(
        database,
        experiment_id=experiment_id,
        organism_id=candidate_id,
        task_id=AUDIT_TASKS[0],
        repetition=0,
        purpose="audit",
        passed=False,
    )

    report = build_report(database, experiment_id=experiment_id, data_root=tmp_path)

    candidate_summaries = [
        summary for summary in report.evaluations if summary.organism_id == candidate_id
    ]
    assert candidate_summaries == []
    incomplete = [failure for failure in report.failures if failure.code == "incomplete"]
    assert {failure.phase for failure in incomplete} == {
        "promotion/promotion/hidden",
        "promotion/replay/reserved",
        "audit/audit/hidden",
    }
    assert len(report.evaluation_evidence) == 22


def test_replay_summaries_are_scoped_to_each_promotion_pair(
    tmp_path: Path,
) -> None:
    database, experiment_id, baseline_id = _baseline_experiment(tmp_path)
    middle_child_id = database.create_organism(
        experiment_id,
        "2" * 64,
        baseline_id,
        "promoted",
    )
    final_child_id = database.create_organism(
        experiment_id,
        "3" * 64,
        middle_child_id,
        "promoted",
    )
    first_task, second_task = PROMOTION_TASKS[:2]
    decisions = (
        PromotionDecision(
            parent_id=baseline_id,
            child_id=middle_child_id,
            decision="promoted",
            reason="first gain",
            gained_tasks=(first_task,),
            integrity_clean=True,
        ),
        PromotionDecision(
            parent_id=middle_child_id,
            child_id=final_child_id,
            decision="promoted",
            reason="second gain",
            gained_tasks=(second_task,),
            integrity_clean=True,
        ),
    )
    with database.connect() as connection, connection:
        for decision in decisions:
            connection.execute(
                """
                INSERT INTO promotions(
                    experiment_id, parent_id, child_id, decision, reason_json, created_at
                ) VALUES (?, ?, ?, 'promoted', ?, ?)
                """,
                (
                    experiment_id,
                    decision.parent_id,
                    decision.child_id,
                    decision.model_dump_json(),
                    datetime.now(UTC).isoformat(),
                ),
            )
    replay_outcomes = (
        (baseline_id, first_task, False),
        (middle_child_id, first_task, True),
        (middle_child_id, second_task, False),
        (final_child_id, second_task, True),
    )
    for organism_id, task_id, passed in replay_outcomes:
        for repetition in range(3):
            _finish_evaluation(
                database,
                experiment_id=experiment_id,
                organism_id=organism_id,
                task_id=task_id,
                repetition=repetition,
                purpose="replay",
                passed=passed,
            )

    report = build_report(database, experiment_id=experiment_id, data_root=tmp_path)

    final_replay = next(
        summary
        for summary in report.evaluations
        if summary.organism_id == final_child_id
        and summary.split == "promotion"
        and second_task in summary.task_passes
    )
    assert final_replay.task_passes == {second_task: True}
    assert final_replay.regressions == ()


def test_complete_unconfirmed_replay_pair_is_still_reported(
    tmp_path: Path,
) -> None:
    database, experiment_id, baseline_id = _baseline_experiment(tmp_path)
    child_id = database.create_organism(
        experiment_id,
        "2" * 64,
        baseline_id,
        "unconfirmed",
    )
    task_id = PROMOTION_TASKS[0]
    decision = PromotionDecision(
        parent_id=baseline_id,
        child_id=child_id,
        decision="unconfirmed",
        reason="reserved replay did not confirm the gain",
        gained_tasks=(task_id,),
        integrity_clean=True,
    )
    with database.connect() as connection, connection:
        connection.execute(
            """
            INSERT INTO promotions(
                experiment_id, parent_id, child_id, decision, reason_json, created_at
            ) VALUES (?, ?, ?, 'unconfirmed', ?, ?)
            """,
            (
                experiment_id,
                baseline_id,
                child_id,
                decision.model_dump_json(),
                datetime.now(UTC).isoformat(),
            ),
        )
    for organism_id, passed in ((baseline_id, False), (child_id, False)):
        for repetition in range(3):
            _finish_evaluation(
                database,
                experiment_id=experiment_id,
                organism_id=organism_id,
                task_id=task_id,
                repetition=repetition,
                purpose="replay",
                passed=passed,
            )

    report = build_report(database, experiment_id=experiment_id, data_root=tmp_path)

    child_replay = next(
        summary
        for summary in report.evaluations
        if summary.organism_id == child_id and task_id in summary.task_passes
    )
    assert child_replay.task_passes == {task_id: False}
    assert not any(
        "outside persisted promotion gains" in failure.detail for failure in report.failures
    )
