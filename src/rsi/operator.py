"""Trusted operator queries, report assembly, and paid-command preflight."""

from __future__ import annotations

import hashlib
import json
import shlex
import sqlite3
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from rsi.corpus import profile_blueprints
from rsi.corpus_verifier import (
    CorpusVerificationError,
    load_verified_corpus_digests,
)
from rsi.database import Database
from rsi.models import ExperimentSpec, PromotionDecision, ScoreVector, TaskSplit
from rsi.paths import RuntimePaths
from rsi.reporting import (
    CausalReplaySummary,
    EvaluationSummary,
    FailureSummary,
    LineageNode,
    ReportData,
)


class OperatorValidationError(ValueError):
    """Raised when an operator request cannot safely enter execution."""


@dataclass(frozen=True, slots=True)
class ExperimentContext:
    experiment_id: int | None
    status: str
    spec: ExperimentSpec
    max_usd: Decimal
    manifest_hash: str
    manifest_json: str


def load_experiment_spec(path: Path) -> ExperimentSpec:
    try:
        document = path.read_text(encoding="utf-8")
        return ExperimentSpec.model_validate_json(document)
    except (OSError, UnicodeError, ValidationError) as error:
        raise OperatorValidationError(f"invalid experiment spec: {error}") from error


def preflight_baseline(
    *,
    spec_path: Path,
    max_usd: Decimal,
    paths: RuntimePaths,
) -> ExperimentContext:
    spec = load_experiment_spec(spec_path)
    manifest_json = spec.canonical_json(max_usd=max_usd)
    _require_corpus_matches(spec, paths)
    return ExperimentContext(
        experiment_id=None,
        status="new",
        spec=spec,
        max_usd=max_usd,
        manifest_hash=hashlib.sha256(manifest_json.encode()).hexdigest(),
        manifest_json=manifest_json,
    )


def preflight_evolve(
    *,
    database: Database,
    paths: RuntimePaths,
    experiment_id: int,
    iterations: int,
    max_usd: Decimal,
) -> ExperimentContext:
    context = load_experiment_context(database, experiment_id, max_usd=max_usd)
    if context.status != "open":
        raise OperatorValidationError("only an open experiment can evolve")
    with database.connect() as connection:
        baseline_count = int(
            connection.execute(
                """
                SELECT COUNT(*) FROM organisms
                WHERE experiment_id = ? AND parent_id IS NULL
                  AND archive_member = 1 AND parent_eligible = 1
                """,
                (experiment_id,),
            ).fetchone()[0]
        )
        used_iterations = int(
            connection.execute(
                "SELECT COUNT(*) FROM mutations WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()[0]
        )
        outstanding = int(
            connection.execute(
                """
                SELECT COUNT(*) FROM mutations
                WHERE experiment_id = ?
                  AND stage != 'complete'
                """,
                (experiment_id,),
            ).fetchone()[0]
        )
    if baseline_count != 1:
        raise OperatorValidationError(
            "experiment must contain exactly one eligible archived baseline"
        )
    if outstanding:
        raise OperatorValidationError(
            "experiment has an outstanding incomplete mutation; use `rsi resume`"
        )
    remaining = context.spec.iterations - used_iterations
    if iterations > remaining:
        raise OperatorValidationError(
            f"requested {iterations} iterations but frozen manifest has {remaining} remaining"
        )
    _require_budget_remaining(database, context)
    _require_corpus_matches(context.spec, paths)
    return context


def preflight_resume(
    *,
    database: Database,
    paths: RuntimePaths,
    experiment_id: int,
    max_usd: Decimal,
) -> ExperimentContext:
    context = load_experiment_context(database, experiment_id, max_usd=max_usd)
    if context.status != "open":
        raise OperatorValidationError("only an open experiment can resume")
    with database.connect() as connection:
        resumable = int(
            connection.execute(
                """
                SELECT COUNT(*) FROM mutations
                WHERE experiment_id = ?
                  AND stage != 'complete'
                """,
                (experiment_id,),
            ).fetchone()[0]
        )
    if resumable != 1:
        raise OperatorValidationError(
            "experiment must have exactly one outstanding incomplete mutation to resume"
        )
    _require_budget_remaining(database, context)
    _require_corpus_matches(context.spec, paths)
    return context


def preflight_audit(
    *,
    database: Database,
    paths: RuntimePaths,
    experiment_id: int,
    candidate_id: int,
    max_usd: Decimal,
) -> ExperimentContext:
    context = load_experiment_context(database, experiment_id, max_usd=max_usd)
    if context.status != "closed":
        raise OperatorValidationError("terminal audit requires a closed experiment")
    with database.connect() as connection:
        candidate = connection.execute(
            "SELECT experiment_id, state FROM organisms WHERE id = ?",
            (candidate_id,),
        ).fetchone()
    if candidate is None:
        raise OperatorValidationError(f"candidate does not exist: {candidate_id}")
    if int(candidate["experiment_id"]) != experiment_id:
        raise OperatorValidationError(
            f"candidate {candidate_id} does not belong to experiment {experiment_id}"
        )
    if str(candidate["state"]) != "promoted":
        raise OperatorValidationError("audit candidate must be frozen in promoted state")
    _require_budget_remaining(database, context)
    _require_corpus_matches(context.spec, paths)
    return context


def load_experiment_context(
    database: Database,
    experiment_id: int,
    *,
    max_usd: Decimal,
) -> ExperimentContext:
    with database.connect() as connection:
        row = connection.execute(
            """
            SELECT manifest_hash, manifest_json, status
            FROM experiments WHERE id = ?
            """,
            (experiment_id,),
        ).fetchone()
    if row is None:
        raise OperatorValidationError(f"experiment does not exist: {experiment_id}")
    manifest_json = str(row["manifest_json"])
    manifest_hash = hashlib.sha256(manifest_json.encode()).hexdigest()
    if manifest_hash != str(row["manifest_hash"]):
        raise OperatorValidationError("persisted experiment manifest hash does not match")
    try:
        manifest = json.loads(manifest_json)
    except json.JSONDecodeError as error:
        raise OperatorValidationError("persisted experiment manifest is malformed") from error
    if not isinstance(manifest, dict):
        raise OperatorValidationError("persisted experiment manifest must be an object")
    frozen_budget = _decimal(manifest.pop("max_usd", None), field="max_usd")
    if max_usd != frozen_budget:
        raise OperatorValidationError(
            f"--max-usd {max_usd} does not match frozen experiment budget {frozen_budget}"
        )
    try:
        spec = ExperimentSpec.model_validate_json(
            json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        )
    except ValidationError as error:
        raise OperatorValidationError(f"persisted experiment spec is invalid: {error}") from error
    if spec.canonical_json(max_usd=frozen_budget) != manifest_json:
        raise OperatorValidationError("persisted experiment manifest is not canonical")
    return ExperimentContext(
        experiment_id=experiment_id,
        status=str(row["status"]),
        spec=spec,
        max_usd=frozen_budget,
        manifest_hash=manifest_hash,
        manifest_json=manifest_json,
    )


def inspection(database: Database, experiment_id: int | None) -> dict[str, object]:
    """Return stable, secret-free lifecycle data for terminal or JSON consumers."""

    with database.connect() as connection:
        if experiment_id is None:
            rows = connection.execute(
                """
                SELECT e.id, e.manifest_hash, e.status, e.created_at,
                       COUNT(DISTINCT o.id) AS organisms,
                       COUNT(DISTINCT m.id) AS mutations,
                       COUNT(DISTINCT v.id) AS evaluations,
                       COUNT(DISTINCT c.id) AS model_calls
                FROM experiments AS e
                LEFT JOIN organisms AS o ON o.experiment_id = e.id
                LEFT JOIN mutations AS m ON m.experiment_id = e.id
                LEFT JOIN evaluations AS v ON v.experiment_id = e.id
                LEFT JOIN model_calls AS c ON c.experiment_id = e.id
                GROUP BY e.id
                ORDER BY e.id
                """
            ).fetchall()
            return {
                "experiments": [
                    {
                        "created_at": str(row["created_at"]),
                        "evaluations": int(row["evaluations"]),
                        "id": int(row["id"]),
                        "manifest_hash": str(row["manifest_hash"]),
                        "model_calls": int(row["model_calls"]),
                        "mutations": int(row["mutations"]),
                        "organisms": int(row["organisms"]),
                        "status": str(row["status"]),
                    }
                    for row in rows
                ]
            }

        experiment = connection.execute(
            """
            SELECT id, manifest_hash, status, created_at
            FROM experiments WHERE id = ?
            """,
            (experiment_id,),
        ).fetchone()
        if experiment is None:
            raise OperatorValidationError(f"experiment does not exist: {experiment_id}")
        experiment_transitions = connection.execute(
            """
            SELECT id, from_status, to_status, detail, created_at
            FROM experiment_transitions
            WHERE experiment_id = ? ORDER BY id
            """,
            (experiment_id,),
        ).fetchall()
        organisms = connection.execute(
            """
            SELECT id, source_hash, parent_id, state, archive_member,
                   parent_eligible, development_score_json,
                   source_artifact_digest, created_at
            FROM organisms WHERE experiment_id = ? ORDER BY id
            """,
            (experiment_id,),
        ).fetchall()
        mutations = connection.execute(
            """
            SELECT id, organism_id, parent_id, hypothesis, stage, status,
                   iteration, idempotency_key, created_at
            FROM mutations WHERE experiment_id = ? ORDER BY id
            """,
            (experiment_id,),
        ).fetchall()
        evaluations = connection.execute(
            """
            SELECT id, organism_id, task_id, split, repetition, purpose,
                   case_set, status, score_json, artifact_digest, detail,
                   created_at, updated_at
            FROM evaluations WHERE experiment_id = ? ORDER BY id
            """,
            (experiment_id,),
        ).fetchall()
        promotions = connection.execute(
            """
            SELECT id, parent_id, child_id, decision, reason_json, created_at
            FROM promotions WHERE experiment_id = ? ORDER BY id
            """,
            (experiment_id,),
        ).fetchall()
        causal_replays = connection.execute(
            """
            SELECT id, mutation_id, parent_id, child_id, task_id,
                   reproduced, detail, created_at
            FROM causal_replays WHERE experiment_id = ? ORDER BY id
            """,
            (experiment_id,),
        ).fetchall()
        model_calls = connection.execute(
            """
            SELECT id, organism_id, phase, provider, model,
                   max_input_tokens, max_output_tokens,
                   input_tokens, cached_input_tokens, output_tokens,
                   reserved_usd, actual_usd, status, idempotency_key,
                   response_artifact_digest, created_at
            FROM model_calls
            WHERE experiment_id = ? ORDER BY id
            """,
            (experiment_id,),
        ).fetchall()
        transitions = connection.execute(
            """
            SELECT t.id, t.organism_id, t.from_state, t.to_state,
                   t.reason, t.created_at
            FROM state_transitions AS t
            JOIN organisms AS o ON o.id = t.organism_id
            WHERE o.experiment_id = ? ORDER BY t.id
            """,
            (experiment_id,),
        ).fetchall()
        mutation_transitions = connection.execute(
            """
            SELECT t.id, t.mutation_id, t.from_stage, t.to_stage,
                   t.from_status, t.to_status, t.reason, t.created_at
            FROM mutation_transitions AS t
            JOIN mutations AS m ON m.id = t.mutation_id
            WHERE m.experiment_id = ? ORDER BY t.id
            """,
            (experiment_id,),
        ).fetchall()
        evaluation_transitions = connection.execute(
            """
            SELECT t.id, t.evaluation_id, t.from_status, t.to_status,
                   t.detail, t.created_at
            FROM evaluation_transitions AS t
            JOIN evaluations AS e ON e.id = t.evaluation_id
            WHERE e.experiment_id = ? ORDER BY t.id
            """,
            (experiment_id,),
        ).fetchall()
        row_counts = {
            table: int(
                connection.execute(
                    f'SELECT COUNT(*) FROM "{table}" WHERE experiment_id = ?',
                    (experiment_id,),
                ).fetchone()[0]
            )
            for table in (
                "causal_replays",
                "evaluations",
                "model_calls",
                "mutations",
                "organisms",
                "promotions",
            )
        }
    return {
        "evaluations": [_row_dict(row, json_fields=("score_json",)) for row in evaluations],
        "causal_replays": [_row_dict(row, bool_fields=("reproduced",)) for row in causal_replays],
        "evaluation_transitions": [_row_dict(row) for row in evaluation_transitions],
        "experiment": _row_dict(experiment),
        "experiment_transitions": [_row_dict(row) for row in experiment_transitions],
        "model_calls": [_row_dict(row) for row in model_calls],
        "mutation_transitions": [_row_dict(row) for row in mutation_transitions],
        "mutations": [_row_dict(row) for row in mutations],
        "organisms": [
            _row_dict(
                row,
                bool_fields=("archive_member", "parent_eligible"),
                json_fields=("development_score_json",),
            )
            for row in organisms
        ],
        "promotions": [_row_dict(row, json_fields=("reason_json",)) for row in promotions],
        "row_counts": row_counts,
        "state_transitions": [_row_dict(row) for row in transitions],
    }


def build_report(
    database: Database,
    *,
    experiment_id: int,
    data_root: Path,
) -> ReportData:
    with database.connect() as connection:
        experiment = connection.execute(
            """
            SELECT manifest_hash, manifest_json
            FROM experiments WHERE id = ?
            """,
            (experiment_id,),
        ).fetchone()
        if experiment is None:
            raise OperatorValidationError(f"experiment does not exist: {experiment_id}")
        organisms = connection.execute(
            """
            SELECT o.id, o.parent_id, o.source_hash, o.state,
                   o.development_score_json,
                   COALESCE(m.hypothesis, 'Original baseline') AS hypothesis
            FROM organisms AS o
            LEFT JOIN mutations AS m ON m.organism_id = o.id
            WHERE o.experiment_id = ? ORDER BY o.id
            """,
            (experiment_id,),
        ).fetchall()
        evaluations = connection.execute(
            """
            SELECT organism_id, split, status, score_json, task_id,
                   repetition, detail
            FROM evaluations WHERE experiment_id = ?
            ORDER BY organism_id, split, task_id, repetition
            """,
            (experiment_id,),
        ).fetchall()
        promotions = connection.execute(
            """
            SELECT reason_json FROM promotions
            WHERE experiment_id = ? ORDER BY id
            """,
            (experiment_id,),
        ).fetchall()
        replay_observations = connection.execute(
            """
            SELECT child_id, task_id, reproduced
            FROM causal_replays
            WHERE experiment_id = ?
            ORDER BY mutation_id, task_id
            """,
            (experiment_id,),
        ).fetchall()
        mutation_failures = connection.execute(
            """
            SELECT m.stage, m.status,
                   COALESCE(
                       (
                           SELECT t.reason FROM mutation_transitions AS t
                           WHERE t.mutation_id = m.id
                           ORDER BY t.id DESC LIMIT 1
                       ),
                       m.hypothesis
                   ) AS detail
            FROM mutations AS m
            WHERE m.experiment_id = ?
              AND m.status NOT IN ('active', 'applied')
            ORDER BY m.id
            """,
            (experiment_id,),
        ).fetchall()

    manifest_json = str(experiment["manifest_json"])
    manifest_hash = hashlib.sha256(manifest_json.encode()).hexdigest()
    if manifest_hash != str(experiment["manifest_hash"]):
        raise OperatorValidationError("persisted experiment manifest hash does not match")
    try:
        manifest_value = json.loads(manifest_json)
    except json.JSONDecodeError as error:
        raise OperatorValidationError("persisted experiment manifest is malformed") from error
    if not isinstance(manifest_value, dict):
        raise OperatorValidationError("persisted experiment manifest must be an object")

    score_by_organism: dict[int, ScoreVector] = {}
    lineage: list[LineageNode] = []
    summaries: list[EvaluationSummary] = []
    for row in organisms:
        organism_id = int(row["id"])
        lineage.append(
            LineageNode(
                organism_id=organism_id,
                parent_id=None if row["parent_id"] is None else int(row["parent_id"]),
                source_hash=str(row["source_hash"]),
                state=str(row["state"]),
                mutation_hypothesis=str(row["hypothesis"]),
            )
        )
        if row["development_score_json"] is not None:
            persisted_score = _score(str(row["development_score_json"]))
            score_by_organism[organism_id] = persisted_score

    explicit_development = {
        int(row["organism_id"])
        for row in evaluations
        if str(row["split"]) == "development" and row["score_json"] is not None
    }
    for row in organisms:
        organism_id = int(row["id"])
        development_score = score_by_organism.get(organism_id)
        if development_score is None or organism_id in explicit_development:
            continue
        parent_id = None if row["parent_id"] is None else int(row["parent_id"])
        summaries.append(
            _evaluation_summary(
                organism_id=organism_id,
                split="development",
                score=development_score,
                parent_score=score_by_organism.get(parent_id) if parent_id else None,
            )
        )

    organism_parent = {
        int(row["id"]): (None if row["parent_id"] is None else int(row["parent_id"]))
        for row in organisms
    }
    failures = [
        FailureSummary(
            phase=str(row["stage"]),
            code=str(row["status"]),
            detail=str(row["detail"]),
        )
        for row in mutation_failures
    ]
    for row in evaluations:
        status = str(row["status"])
        if row["score_json"] is None:
            if status not in {"pending", "running"}:
                failures.append(
                    FailureSummary(
                        phase=str(row["split"]),
                        code=status,
                        detail=str(row["detail"])
                        if row["detail"] is not None
                        else (
                            f"task {row['task_id']} repetition {row['repetition']} "
                            "has no valid score"
                        ),
                    )
                )
            continue
        organism_id = int(row["organism_id"])
        score = _score(str(row["score_json"]))
        parent_id = organism_parent.get(organism_id)
        split = str(row["split"])
        if split not in {"development", "promotion", "audit"}:
            raise OperatorValidationError(f"persisted evaluation split is invalid: {split}")
        summaries.append(
            _evaluation_summary(
                organism_id=organism_id,
                split=cast(TaskSplit, split),
                score=score,
                parent_score=score_by_organism.get(parent_id) if parent_id else None,
            )
        )

    decisions = [
        PromotionDecision.model_validate_json(str(row["reason_json"])) for row in promotions
    ]
    replays = [
        CausalReplaySummary(
            child_id=int(row["child_id"]),
            task_id=str(row["task_id"]),
            reproduced=bool(row["reproduced"]),
        )
        for row in replay_observations
    ]
    quoted_root = shlex.quote(str(data_root))
    return ReportData(
        experiment_id=experiment_id,
        manifest_hash=manifest_hash,
        manifest=cast(dict[str, object], manifest_value),
        lineage=tuple(lineage),
        evaluations=tuple(summaries),
        promotion_reasons=tuple(decision.reason for decision in decisions),
        failures=tuple(failures),
        causal_replays=tuple(replays),
        reproducibility_commands=(
            f"rsi inspect --experiment {experiment_id} --data-root {quoted_root}",
            f"rsi report --experiment {experiment_id} --data-root {quoted_root}",
        ),
    )


def _require_corpus_matches(spec: ExperimentSpec, paths: RuntimePaths) -> None:
    try:
        installed = load_verified_corpus_digests(
            paths.private_corpus / "full",
            project_root=Path.cwd(),
        )
    except CorpusVerificationError as error:
        raise OperatorValidationError(str(error)) from error
    if installed != spec.task_bundle_digests:
        raise OperatorValidationError(
            "experiment task bundle digests do not match the verified full corpus"
        )
    splits: tuple[TaskSplit, ...] = ("development", "promotion", "audit")
    installed_task_ids: dict[TaskSplit, tuple[str, ...]] = {
        split: tuple(
            blueprint.id for blueprint in profile_blueprints("full") if blueprint.split == split
        )
        for split in splits
    }
    if spec.task_ids != installed_task_ids:
        raise OperatorValidationError(
            "experiment task identities do not match the verified full corpus"
        )


def _require_budget_remaining(database: Database, context: ExperimentContext) -> None:
    committed = Decimal(0)
    with database.connect() as connection:
        rows = connection.execute(
            """
            SELECT status, reserved_usd, actual_usd
            FROM model_calls WHERE experiment_id = ?
            ORDER BY id
            """,
            (context.experiment_id,),
        ).fetchall()
    for row in rows:
        if str(row["status"]) == "rejected":
            continue
        value = row["actual_usd"] if str(row["status"]) == "settled" else row["reserved_usd"]
        committed += _decimal(value, field="model call cost", allow_zero=True)
    if committed >= context.max_usd:
        raise OperatorValidationError(
            f"frozen experiment budget is exhausted ({committed} of {context.max_usd} USD)"
        )


def _decimal(value: object, *, field: str, allow_zero: bool = False) -> Decimal:
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise OperatorValidationError(f"{field} must be a decimal") from error
    minimum_invalid = parsed < 0 if allow_zero else parsed <= 0
    if not parsed.is_finite() or minimum_invalid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise OperatorValidationError(f"{field} must be {qualifier} and finite")
    return parsed


def _score(document: str) -> ScoreVector:
    try:
        return ScoreVector.model_validate_json(document)
    except ValidationError as error:
        raise OperatorValidationError("persisted score vector is invalid") from error


def _evaluation_summary(
    *,
    organism_id: int,
    split: TaskSplit,
    score: ScoreVector,
    parent_score: ScoreVector | None,
) -> EvaluationSummary:
    regressions = (
        tuple(
            sorted(
                task_id
                for task_id, passed in parent_score.task_passes.items()
                if passed and not score.task_passes.get(task_id, False)
            )
        )
        if parent_score is not None
        else ()
    )
    return EvaluationSummary(
        organism_id=organism_id,
        split=split,
        task_passes=score.task_passes,
        regressions=regressions,
        usd_cost=score.usd_cost,
        wall_seconds=score.wall_seconds,
        invalid_runs=score.invalid_runs,
    )


def _row_dict(
    row: sqlite3.Row,
    *,
    bool_fields: tuple[str, ...] = (),
    json_fields: tuple[str, ...] = (),
) -> dict[str, object]:
    result: dict[str, object] = {}
    row_keys = row.keys()
    for key in row_keys:
        value = row[key]
        if key in bool_fields:
            result[key] = bool(value)
        elif key in json_fields and value is not None:
            try:
                result[key.removesuffix("_json")] = json.loads(str(value))
            except json.JSONDecodeError as error:
                raise OperatorValidationError(f"persisted {key} is malformed") from error
        elif key not in json_fields:
            result[key] = value
    return result
