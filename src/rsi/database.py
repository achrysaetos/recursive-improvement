"""Transactional SQLite persistence and lifecycle enforcement."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import cast

from pydantic import ValidationError

from rsi.knob_mutation import ValidationEvidence
from rsi.models import MutationProposal, PromotionDecision, ScoreVector
from rsi.mutations import DEFAULT_ORGANISM_POLICY, MutationValidator


class InvalidTransition(ValueError):
    """Raised when an organism attempts to skip a lifecycle boundary."""


class MigrationDrift(RuntimeError):
    """Raised when an already-applied numbered migration changed on disk."""


class OperationInProgress(RuntimeError):
    """Raised when another process owns a non-reentrant lifecycle operation."""


@dataclass(frozen=True, slots=True)
class OrganismFlags:
    archive_member: bool
    parent_eligible: bool


@dataclass(frozen=True, slots=True)
class MutationRecord:
    id: int
    experiment_id: int
    organism_id: int | None
    parent_id: int
    hypothesis: str
    proposal_json: str
    validation_json: str | None
    selection_json: str
    stage: str
    status: str
    iteration: int
    idempotency_key: str


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    id: int
    experiment_id: int
    organism_id: int
    task_id: str
    split: str
    repetition: int
    purpose: str
    case_set: str
    status: str
    score: ScoreVector | None
    artifact_digest: str | None
    detail: str | None


_MIGRATION_NAME = re.compile(r"^(?P<version>[0-9]{4})_[a-z0-9_]+\.sql$")
_ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "proposed": frozenset({"validated"}),
    "validated": frozenset({"screened"}),
    "screened": frozenset({"archived"}),
    "archived": frozenset({"promotion_pending", "rejected"}),
    "promotion_pending": frozenset({"promoted", "rejected"}),
    "promoted": frozenset({"unconfirmed"}),
    "rejected": frozenset(),
    "unconfirmed": frozenset(),
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    """Small connection-per-operation SQLite facade for the trusted controller."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.parent.chmod(0o700)
        connection = sqlite3.connect(self.path, timeout=30)
        self.path.chmod(0o600)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
        finally:
            connection.close()

    def migrate(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        migrations = self._migration_sources()
        with self.connect() as connection:
            existing = (
                {
                    int(row[0]): str(row[1])
                    for row in connection.execute(
                        "SELECT version, sha256 FROM schema_migrations"
                    ).fetchall()
                }
                if self._has_table(connection, "schema_migrations")
                else {}
            )
            for version, sql in migrations:
                checksum = hashlib.sha256(sql.encode()).hexdigest()
                if version in existing:
                    if existing[version] != checksum:
                        raise MigrationDrift(
                            f"migration {version} checksum changed after application"
                        )
                    continue
                applied_at = _now().replace("'", "''")
                script = (
                    "BEGIN IMMEDIATE;\n"
                    f"{sql}\n"
                    "INSERT INTO schema_migrations(version, sha256, applied_at) "
                    f"VALUES ({version}, '{checksum}', '{applied_at}');\n"
                    "COMMIT;\n"
                )
                try:
                    connection.executescript(script)
                except sqlite3.Error:
                    connection.rollback()
                    raise
                existing[version] = checksum

    def table_names(self) -> set[str]:
        with self.connect() as connection:
            return {
                str(row[0])
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }

    def applied_migrations(self) -> list[int]:
        with self.connect() as connection:
            return [
                int(row[0])
                for row in connection.execute(
                    "SELECT version FROM schema_migrations ORDER BY version"
                )
            ]

    def create_experiment(self, manifest_hash: str, manifest_json: str) -> int:
        self._require_manifest_hash(manifest_hash, manifest_json)
        timestamp = _now()
        with self.connect() as connection, connection:
            cursor = connection.execute(
                """
                INSERT INTO experiments(manifest_hash, manifest_json, created_at)
                VALUES (?, ?, ?)
                """,
                (manifest_hash, manifest_json, timestamp),
            )
            experiment_id = self._last_id(cursor)
            connection.execute(
                """
                INSERT INTO experiment_transitions(
                    experiment_id, from_status, to_status, detail, created_at
                ) VALUES (?, NULL, 'open', 'experiment created', ?)
                """,
                (experiment_id, timestamp),
            )
            return experiment_id

    def get_or_create_experiment(self, manifest_hash: str, manifest_json: str) -> int:
        self._require_manifest_hash(manifest_hash, manifest_json)
        timestamp = _now()
        with self.connect() as connection, connection:
            connection.execute(
                """
                INSERT INTO experiments(manifest_hash, manifest_json, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(manifest_hash) DO NOTHING
                """,
                (manifest_hash, manifest_json, timestamp),
            )
            row = connection.execute(
                "SELECT id, manifest_json FROM experiments WHERE manifest_hash = ?",
                (manifest_hash,),
            ).fetchone()
            if row is None:  # pragma: no cover - guarded by transaction
                raise RuntimeError("experiment insert did not become visible")
            if str(row["manifest_json"]) != manifest_json:
                raise RuntimeError("manifest hash collision or non-canonical manifest")
            experiment_id = int(row["id"])
            transition_count = int(
                connection.execute(
                    """
                    SELECT COUNT(*) FROM experiment_transitions
                    WHERE experiment_id = ?
                    """,
                    (experiment_id,),
                ).fetchone()[0]
            )
            if transition_count == 0:
                connection.execute(
                    """
                    INSERT INTO experiment_transitions(
                        experiment_id, from_status, to_status, detail, created_at
                    ) VALUES (?, NULL, 'open', 'experiment created', ?)
                    """,
                    (experiment_id, timestamp),
                )
            return experiment_id

    def experiment_manifest(self, experiment_id: int) -> str:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT manifest_json FROM experiments WHERE id = ?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"experiment does not exist: {experiment_id}")
            return str(row["manifest_json"])

    def experiment_status(self, experiment_id: int) -> str:
        """Return the persisted lifecycle status for one experiment."""

        with self.connect() as connection:
            row = connection.execute(
                "SELECT status FROM experiments WHERE id = ?",
                (experiment_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"experiment does not exist: {experiment_id}")
        return str(row["status"])

    def close_experiment(
        self,
        experiment_id: int,
        *,
        expected_iterations: int,
    ) -> None:
        """Close an experiment only after its frozen iteration count is terminal."""

        if type(expected_iterations) is not int or expected_iterations <= 0:
            raise ValueError("expected_iterations must be a positive strict integer")
        timestamp = _now()
        with self.connect() as connection, connection:
            experiment = connection.execute(
                """
                SELECT status, manifest_hash, manifest_json
                FROM experiments
                WHERE id = ?
                """,
                (experiment_id,),
            ).fetchone()
            if experiment is None:
                raise KeyError(f"experiment does not exist: {experiment_id}")
            manifest_json = str(experiment["manifest_json"])
            self._require_manifest_hash(
                str(experiment["manifest_hash"]),
                manifest_json,
            )
            try:
                manifest = json.loads(manifest_json)
            except json.JSONDecodeError as error:
                raise ValueError("experiment frozen manifest is not valid JSON") from error
            if not isinstance(manifest, dict):
                raise ValueError("experiment frozen manifest must be an object")
            frozen_iterations = manifest.get("iterations")
            if type(frozen_iterations) is not int or frozen_iterations <= 0:
                raise ValueError(
                    "experiment frozen manifest must contain positive integer iterations"
                )
            if expected_iterations != frozen_iterations:
                raise ValueError(
                    "caller iteration count differs from frozen manifest: "
                    f"{expected_iterations} != {frozen_iterations}"
                )
            rows = connection.execute(
                """
                SELECT iteration, stage, status FROM mutations
                WHERE experiment_id = ? ORDER BY id
                """,
                (experiment_id,),
            ).fetchall()
            if len(rows) != expected_iterations:
                raise ValueError(
                    f"experiment has {len(rows)} iterations; expected {expected_iterations}"
                )
            iterations = [int(row["iteration"]) for row in rows]
            if sorted(iterations) != list(range(expected_iterations)):
                raise ValueError(
                    "experiment iteration identities are not the exact contiguous "
                    f"range 0..{expected_iterations - 1}: {sorted(iterations)}"
                )
            unfinished = [str(row["status"]) for row in rows if str(row["stage"]) != "complete"]
            if unfinished:
                raise ValueError(f"experiment iterations are not terminal: {unfinished}")
            status = str(experiment["status"])
            if status == "closed":
                return
            if status != "open":
                raise ValueError(f"unknown experiment status: {status}")
            connection.execute(
                "UPDATE experiments SET status = 'closed' WHERE id = ?",
                (experiment_id,),
            )
            connection.execute(
                """
                INSERT INTO experiment_transitions(
                    experiment_id, from_status, to_status, detail, created_at
                ) VALUES (?, 'open', 'closed',
                          'all frozen iterations reached terminal states', ?)
                """,
                (experiment_id, timestamp),
            )

    def register_baseline_organism(
        self,
        *,
        experiment_id: int,
        source_hash: str,
        source_artifact_size_bytes: int,
        source_artifact_relative_path: str,
        development_score: ScoreVector,
    ) -> int:
        score_json = development_score.model_dump_json()
        timestamp = _now()
        with self.connect() as connection, connection:
            source_path = self._validated_artifact_metadata(
                digest=source_hash,
                kind="organism-source",
                size_bytes=source_artifact_size_bytes,
                relative_path=source_artifact_relative_path,
            )
            self._register_artifact_tx(
                connection,
                digest=source_hash,
                kind="organism-source",
                size_bytes=source_artifact_size_bytes,
                relative_path=source_path,
                timestamp=timestamp,
            )
            existing = connection.execute(
                """
                SELECT id, development_score_json
                FROM organisms
                WHERE experiment_id = ? AND source_hash = ?
                """,
                (experiment_id, source_hash),
            ).fetchone()
            if existing is not None:
                if str(existing["development_score_json"]) != score_json:
                    raise ValueError("baseline source already has a different score")
                return int(existing["id"])
            cursor = connection.execute(
                """
                INSERT INTO organisms(
                    experiment_id, source_hash, parent_id, state,
                    archive_member, parent_eligible, development_score_json,
                    source_artifact_digest, created_at
                ) VALUES (?, ?, NULL, 'archived', 1, 1, ?, ?, ?)
                """,
                (experiment_id, source_hash, score_json, source_hash, timestamp),
            )
            organism_id = self._last_id(cursor)
            transitions = (
                (None, "proposed", "baseline created"),
                ("proposed", "validated", "baseline contracts passed"),
                ("validated", "screened", "baseline development evaluation complete"),
                ("screened", "archived", "baseline archived"),
            )
            for from_state, to_state, reason in transitions:
                connection.execute(
                    """
                    INSERT INTO state_transitions(
                        organism_id, from_state, to_state, reason, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (organism_id, from_state, to_state, reason, timestamp),
                )
            return organism_id

    def baseline_organism_id(self, experiment_id: int) -> int | None:
        """Return the experiment's sole original organism, if one exists."""

        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id FROM organisms
                WHERE experiment_id = ? AND parent_id IS NULL
                ORDER BY id
                """,
                (experiment_id,),
            ).fetchall()
        if len(rows) > 1:
            raise ValueError("experiment has more than one original baseline")
        return None if not rows else int(rows[0]["id"])

    def create_pending_baseline_organism(
        self,
        *,
        experiment_id: int,
        source_hash: str,
        source_artifact_size_bytes: int,
        source_artifact_relative_path: str,
    ) -> int:
        """Persist an ineligible baseline identity before development evaluation."""

        timestamp = _now()
        with self.connect() as connection, connection:
            source_path = self._validated_artifact_metadata(
                digest=source_hash,
                kind="organism-source",
                size_bytes=source_artifact_size_bytes,
                relative_path=source_artifact_relative_path,
            )
            self._register_artifact_tx(
                connection,
                digest=source_hash,
                kind="organism-source",
                size_bytes=source_artifact_size_bytes,
                relative_path=source_path,
                timestamp=timestamp,
            )
            rows = connection.execute(
                """
                SELECT id, source_hash FROM organisms
                WHERE experiment_id = ? AND parent_id IS NULL
                ORDER BY id
                """,
                (experiment_id,),
            ).fetchall()
            if rows:
                if len(rows) != 1 or str(rows[0]["source_hash"]) != source_hash:
                    raise ValueError("experiment baseline identity differs on replay")
                return int(rows[0]["id"])
            cursor = connection.execute(
                """
                INSERT INTO organisms(
                    experiment_id, source_hash, parent_id, state,
                    archive_member, parent_eligible, development_score_json,
                    source_artifact_digest, created_at
                ) VALUES (?, ?, NULL, 'proposed', 0, 0, NULL, ?, ?)
                """,
                (experiment_id, source_hash, source_hash, timestamp),
            )
            organism_id = self._last_id(cursor)
            connection.execute(
                """
                INSERT INTO state_transitions(
                    organism_id, from_state, to_state, reason, created_at
                ) VALUES (?, NULL, 'proposed', 'baseline created', ?)
                """,
                (organism_id, timestamp),
            )
            return organism_id

    def complete_baseline_organism(
        self,
        organism_id: int,
        development_score: ScoreVector,
    ) -> None:
        """Atomically archive and enable a baseline after its complete aggregate."""

        score_json = development_score.model_dump_json()
        timestamp = _now()
        with self.connect() as connection, connection:
            row = connection.execute(
                """
                SELECT parent_id, state, archive_member, parent_eligible,
                       development_score_json
                FROM organisms WHERE id = ?
                """,
                (organism_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"organism does not exist: {organism_id}")
            if row["parent_id"] is not None:
                raise ValueError("only an original baseline can use baseline completion")
            if str(row["state"]) == "archived":
                if (
                    row["development_score_json"] != score_json
                    or int(row["archive_member"]) != 1
                    or int(row["parent_eligible"]) != 1
                ):
                    raise ValueError("completed baseline differs on replay")
                return
            if (
                str(row["state"]) != "proposed"
                or row["development_score_json"] is not None
                or int(row["archive_member"]) != 0
                or int(row["parent_eligible"]) != 0
            ):
                raise ValueError("baseline is not pending development evaluation")
            connection.execute(
                """
                UPDATE organisms
                SET state = 'archived', archive_member = 1, parent_eligible = 1,
                    development_score_json = ?
                WHERE id = ?
                """,
                (score_json, organism_id),
            )
            transitions = (
                ("proposed", "validated", "baseline contracts passed"),
                ("validated", "screened", "baseline development evaluation complete"),
                ("screened", "archived", "baseline archived"),
            )
            for from_state, to_state, reason in transitions:
                connection.execute(
                    """
                    INSERT INTO state_transitions(
                        organism_id, from_state, to_state, reason, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (organism_id, from_state, to_state, reason, timestamp),
                )

    def create_or_get_mutation(
        self,
        *,
        experiment_id: int,
        parent_id: int,
        iteration: int,
        idempotency_key: str,
        selection_json: str,
    ) -> MutationRecord:
        if type(iteration) is not int or iteration < 0:
            raise ValueError("iteration must be a non-negative strict integer")
        timestamp = _now()
        with self.connect() as connection, connection:
            connection.execute(
                """
                INSERT INTO mutations(
                    experiment_id, organism_id, parent_id, hypothesis,
                    proposal_json, validation_json, selection_json, stage,
                    status, iteration, idempotency_key, created_at
                ) VALUES (?, NULL, ?, '', '{}', NULL, ?, 'proposing',
                          'active', ?, ?, ?)
                ON CONFLICT(idempotency_key) DO NOTHING
                """,
                (
                    experiment_id,
                    parent_id,
                    selection_json,
                    iteration,
                    idempotency_key,
                    timestamp,
                ),
            )
            row = connection.execute(
                "SELECT * FROM mutations WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if row is None:  # pragma: no cover - guarded by transaction
                raise RuntimeError("mutation insert did not become visible")
            record = self._mutation_record(row)
            if (
                record.experiment_id != experiment_id
                or record.parent_id != parent_id
                or record.iteration != iteration
                or record.selection_json != selection_json
            ):
                raise ValueError("idempotency key was reused for another mutation")
            if record.stage == "proposing" and record.status == "active":
                count = connection.execute(
                    """
                    SELECT COUNT(*) FROM mutation_transitions
                    WHERE mutation_id = ?
                    """,
                    (record.id,),
                ).fetchone()[0]
                if int(count) == 0:
                    self._insert_mutation_transition(
                        connection,
                        mutation_id=record.id,
                        from_stage=None,
                        to_stage="proposing",
                        from_status=None,
                        to_status="active",
                        reason="iteration created",
                        timestamp=timestamp,
                    )
            return record

    def mutation_by_key(self, idempotency_key: str) -> MutationRecord | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM mutations WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            return None if row is None else self._mutation_record(row)

    def set_mutation_proposal(
        self,
        mutation_id: int,
        *,
        proposal_json: str,
        hypothesis: str,
    ) -> None:
        timestamp = _now()
        with self.connect() as connection, connection:
            row = self._mutation_row(connection, mutation_id)
            if str(row["stage"]) == "proposed":
                if (
                    str(row["proposal_json"]) != proposal_json
                    or str(row["hypothesis"]) != hypothesis
                ):
                    raise ValueError("persisted mutation proposal differs on replay")
                return
            if str(row["stage"]) != "proposing":
                raise ValueError(f"cannot persist proposal at stage {row['stage']}")
            connection.execute(
                """
                UPDATE mutations
                SET proposal_json = ?, hypothesis = ?, stage = 'proposed',
                    status = 'active'
                WHERE id = ?
                """,
                (proposal_json, hypothesis, mutation_id),
            )
            self._insert_mutation_transition(
                connection,
                mutation_id=mutation_id,
                from_stage="proposing",
                to_stage="proposed",
                from_status=str(row["status"]),
                to_status="active",
                reason="proposal persisted",
                timestamp=timestamp,
            )

    def mark_mutation_status(
        self,
        mutation_id: int,
        *,
        status: str,
        reason: str,
        terminal: bool,
    ) -> None:
        if status not in {
            "active",
            "applied",
            "forbidden",
            "broken",
            "duplicate",
            "interrupted",
            "tampered",
            "budget_exhausted",
        }:
            raise ValueError(f"unknown mutation status: {status}")
        timestamp = _now()
        with self.connect() as connection, connection:
            row = self._mutation_row(connection, mutation_id)
            from_stage = str(row["stage"])
            from_status = str(row["status"])
            to_stage = "complete" if terminal else from_stage
            if from_status == status and from_stage == to_stage:
                return
            connection.execute(
                "UPDATE mutations SET stage = ?, status = ? WHERE id = ?",
                (to_stage, status, mutation_id),
            )
            self._insert_mutation_transition(
                connection,
                mutation_id=mutation_id,
                from_stage=from_stage,
                to_stage=to_stage,
                from_status=from_status,
                to_status=status,
                reason=reason,
                timestamp=timestamp,
            )

    def reactivate_mutation(self, mutation_id: int) -> None:
        with self.connect() as connection, connection:
            row = self._mutation_row(connection, mutation_id)
            current = str(row["status"])
            if current == "active":
                return
            if current not in {"interrupted", "budget_exhausted"}:
                raise ValueError(f"mutation status is terminal: {current}")
            timestamp = _now()
            connection.execute(
                "UPDATE mutations SET status = 'active' WHERE id = ?",
                (mutation_id,),
            )
            self._insert_mutation_transition(
                connection,
                mutation_id=mutation_id,
                from_stage=str(row["stage"]),
                to_stage=str(row["stage"]),
                from_status=current,
                to_status="active",
                reason="operator resumed mutation",
                timestamp=timestamp,
            )

    def register_prepared_child(
        self,
        mutation_id: int,
        *,
        source_hash: str,
        source_artifact_size_bytes: int,
        source_artifact_relative_path: str,
        validation_json: str,
    ) -> int | None:
        try:
            validation_document = json.loads(validation_json)
        except (json.JSONDecodeError, UnicodeError) as error:
            raise ValueError("validation evidence must be canonical JSON") from error
        if (
            not isinstance(validation_document, dict)
            or json.dumps(
                validation_document,
                sort_keys=True,
                separators=(",", ":"),
            )
            != validation_json
        ):
            raise ValueError("validation evidence must be a canonical JSON object")
        try:
            evidence = ValidationEvidence.model_validate(validation_document)
        except ValidationError as error:
            raise ValueError("validation evidence does not match the exact schema") from error
        timestamp = _now()
        with self.connect() as connection, connection:
            source_path = self._validated_artifact_metadata(
                digest=source_hash,
                kind="organism-source",
                size_bytes=source_artifact_size_bytes,
                relative_path=source_artifact_relative_path,
            )
            self._register_artifact_tx(
                connection,
                digest=source_hash,
                kind="organism-source",
                size_bytes=source_artifact_size_bytes,
                relative_path=source_path,
                timestamp=timestamp,
            )
            mutation = self._mutation_row(connection, mutation_id)
            try:
                proposal = MutationProposal.model_validate_json(str(mutation["proposal_json"]))
                validated = MutationValidator(DEFAULT_ORGANISM_POLICY).inspect(
                    proposal,
                    expected_parent_id=int(mutation["parent_id"]),
                )
            except (ValidationError, ValueError) as error:
                raise ValueError("persisted mutation proposal is invalid") from error
            if (
                evidence.changed_paths != tuple(sorted(validated.changed_paths))
                or evidence.diff_sha256 != validated.diff_sha256
            ):
                raise ValueError("validation evidence does not match the persisted proposal")
            if mutation["organism_id"] is not None:
                if str(mutation["validation_json"]) != validation_json:
                    raise ValueError("persisted validation evidence differs on replay")
                return int(mutation["organism_id"])
            if str(mutation["stage"]) != "proposed":
                raise ValueError(f"cannot register child at stage {mutation['stage']}")
            connection.execute(
                "UPDATE mutations SET validation_json = ? WHERE id = ?",
                (validation_json, mutation_id),
            )
            duplicate = connection.execute(
                """
                SELECT id FROM organisms
                WHERE experiment_id = ? AND source_hash = ?
                """,
                (int(mutation["experiment_id"]), source_hash),
            ).fetchone()
            if duplicate is not None:
                return None
            cursor = connection.execute(
                """
                INSERT INTO organisms(
                    experiment_id, source_hash, parent_id, state,
                    archive_member, parent_eligible, source_artifact_digest,
                    created_at
                ) VALUES (?, ?, ?, 'validated', 1, 0, ?, ?)
                """,
                (
                    int(mutation["experiment_id"]),
                    source_hash,
                    int(mutation["parent_id"]),
                    source_hash,
                    timestamp,
                ),
            )
            organism_id = self._last_id(cursor)
            connection.execute(
                """
                INSERT INTO state_transitions(
                    organism_id, from_state, to_state, reason, created_at
                ) VALUES (?, NULL, 'proposed', 'child source registered', ?)
                """,
                (organism_id, timestamp),
            )
            connection.execute(
                """
                INSERT INTO state_transitions(
                    organism_id, from_state, to_state, reason, created_at
                ) VALUES (?, 'proposed', 'validated',
                          'activation contracts passed', ?)
                """,
                (organism_id, timestamp),
            )
            connection.execute(
                """
                UPDATE mutations
                SET organism_id = ?, stage = 'validated', status = 'active'
                WHERE id = ?
                """,
                (organism_id, mutation_id),
            )
            self._insert_mutation_transition(
                connection,
                mutation_id=mutation_id,
                from_stage="proposed",
                to_stage="validated",
                from_status=str(mutation["status"]),
                to_status="active",
                reason="unique execution-capable child registered",
                timestamp=timestamp,
            )
            return organism_id

    def record_development_score(
        self,
        mutation_id: int,
        score: ScoreVector,
    ) -> None:
        timestamp = _now()
        score_json = score.model_dump_json()
        with self.connect() as connection, connection:
            mutation = self._mutation_row(connection, mutation_id)
            organism_id = self._required_organism_id(mutation)
            if str(mutation["stage"]) == "screened":
                existing = connection.execute(
                    "SELECT development_score_json FROM organisms WHERE id = ?",
                    (organism_id,),
                ).fetchone()
                if existing is None or str(existing[0]) != score_json:
                    raise ValueError("development score differs on replay")
                return
            if str(mutation["stage"]) != "validated":
                raise ValueError(f"cannot screen child at stage {mutation['stage']}")
            connection.execute(
                """
                UPDATE organisms
                SET state = 'screened', development_score_json = ?,
                    parent_eligible = 1
                WHERE id = ? AND state = 'validated'
                """,
                (score_json, organism_id),
            )
            connection.execute(
                """
                INSERT INTO state_transitions(
                    organism_id, from_state, to_state, reason, created_at
                ) VALUES (?, 'validated', 'screened',
                          'development evaluation complete', ?)
                """,
                (organism_id, timestamp),
            )
            connection.execute(
                """
                UPDATE mutations SET stage = 'screened', status = 'active'
                WHERE id = ?
                """,
                (mutation_id,),
            )
            self._insert_mutation_transition(
                connection,
                mutation_id=mutation_id,
                from_stage="validated",
                to_stage="screened",
                from_status=str(mutation["status"]),
                to_status="active",
                reason="development score persisted",
                timestamp=timestamp,
            )

    def archive_mutation_child(self, mutation_id: int) -> None:
        timestamp = _now()
        with self.connect() as connection, connection:
            mutation = self._mutation_row(connection, mutation_id)
            if str(mutation["stage"]) == "archived":
                return
            if str(mutation["stage"]) != "screened":
                raise ValueError(f"cannot archive child at stage {mutation['stage']}")
            organism_id = self._required_organism_id(mutation)
            connection.execute(
                """
                UPDATE organisms
                SET state = 'archived'
                WHERE id = ? AND state = 'screened'
                """,
                (organism_id,),
            )
            connection.execute(
                """
                INSERT INTO state_transitions(
                    organism_id, from_state, to_state, reason, created_at
                ) VALUES (?, 'screened', 'archived',
                          'unique execution-capable child archived', ?)
                """,
                (organism_id, timestamp),
            )
            connection.execute(
                "UPDATE mutations SET stage = 'archived' WHERE id = ?",
                (mutation_id,),
            )
            self._insert_mutation_transition(
                connection,
                mutation_id=mutation_id,
                from_stage="screened",
                to_stage="archived",
                from_status=str(mutation["status"]),
                to_status="active",
                reason="archive membership persisted",
                timestamp=timestamp,
            )

    def mark_promotion_pending(self, mutation_id: int) -> None:
        timestamp = _now()
        with self.connect() as connection, connection:
            mutation = self._mutation_row(connection, mutation_id)
            if str(mutation["stage"]) == "promotion_pending":
                return
            if str(mutation["stage"]) != "archived":
                raise ValueError(f"cannot promote child at stage {mutation['stage']}")
            organism_id = self._required_organism_id(mutation)
            connection.execute(
                """
                UPDATE organisms SET state = 'promotion_pending'
                WHERE id = ? AND state = 'archived'
                """,
                (organism_id,),
            )
            connection.execute(
                """
                INSERT INTO state_transitions(
                    organism_id, from_state, to_state, reason, created_at
                ) VALUES (?, 'archived', 'promotion_pending',
                          'paired promotion evaluation started', ?)
                """,
                (organism_id, timestamp),
            )
            connection.execute(
                "UPDATE mutations SET stage = 'promotion_pending' WHERE id = ?",
                (mutation_id,),
            )
            self._insert_mutation_transition(
                connection,
                mutation_id=mutation_id,
                from_stage="archived",
                to_stage="promotion_pending",
                from_status=str(mutation["status"]),
                to_status="active",
                reason="promotion round started",
                timestamp=timestamp,
            )

    def record_promotion_decision(
        self,
        mutation_id: int,
        decision: PromotionDecision,
    ) -> None:
        timestamp = _now()
        reason_json = decision.model_dump_json()
        with self.connect() as connection, connection:
            mutation = self._mutation_row(connection, mutation_id)
            organism_id = self._required_organism_id(mutation)
            if decision.child_id != organism_id or decision.parent_id != int(mutation["parent_id"]):
                raise ValueError("promotion decision does not match mutation lineage")
            if str(mutation["stage"]) == "promotion_decided":
                existing = connection.execute(
                    """
                    SELECT decision, reason_json FROM promotions
                    WHERE experiment_id = ? AND parent_id = ? AND child_id = ?
                    """,
                    (
                        int(mutation["experiment_id"]),
                        int(mutation["parent_id"]),
                        organism_id,
                    ),
                ).fetchone()
                if (
                    existing is None
                    or str(existing["decision"]) != decision.decision
                    or str(existing["reason_json"]) != reason_json
                ):
                    raise ValueError("promotion decision differs on replay")
                return
            if str(mutation["stage"]) != "promotion_pending":
                raise ValueError(f"cannot record promotion at stage {mutation['stage']}")
            connection.execute(
                """
                INSERT INTO promotions(
                    experiment_id, parent_id, child_id, decision,
                    reason_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(mutation["experiment_id"]),
                    int(mutation["parent_id"]),
                    organism_id,
                    decision.decision,
                    reason_json,
                    timestamp,
                ),
            )
            connection.execute(
                "UPDATE organisms SET state = ? WHERE id = ?",
                (decision.decision, organism_id),
            )
            connection.execute(
                """
                INSERT INTO state_transitions(
                    organism_id, from_state, to_state, reason, created_at
                ) VALUES (?, 'promotion_pending', ?, ?, ?)
                """,
                (organism_id, decision.decision, decision.reason, timestamp),
            )
            connection.execute(
                """
                UPDATE mutations
                SET stage = 'promotion_decided', status = 'active'
                WHERE id = ?
                """,
                (mutation_id,),
            )
            self._insert_mutation_transition(
                connection,
                mutation_id=mutation_id,
                from_stage="promotion_pending",
                to_stage="promotion_decided",
                from_status=str(mutation["status"]),
                to_status="active",
                reason="promotion decision persisted",
                timestamp=timestamp,
            )

    def promotion_decision(self, mutation_id: int) -> PromotionDecision:
        with self.connect() as connection:
            mutation = self._mutation_row(connection, mutation_id)
            organism_id = self._required_organism_id(mutation)
            row = connection.execute(
                """
                SELECT reason_json FROM promotions
                WHERE experiment_id = ? AND parent_id = ? AND child_id = ?
                """,
                (
                    int(mutation["experiment_id"]),
                    int(mutation["parent_id"]),
                    organism_id,
                ),
            ).fetchone()
            if row is None:
                raise KeyError(f"promotion decision does not exist for mutation {mutation_id}")
            return PromotionDecision.model_validate_json(str(row["reason_json"]))

    def update_promotion_confirmation(
        self,
        mutation_id: int,
        decision: PromotionDecision,
    ) -> None:
        if decision.decision != "unconfirmed":
            return
        timestamp = _now()
        with self.connect() as connection, connection:
            mutation = self._mutation_row(connection, mutation_id)
            organism_id = self._required_organism_id(mutation)
            connection.execute(
                """
                UPDATE promotions SET decision = ?, reason_json = ?
                WHERE experiment_id = ? AND parent_id = ? AND child_id = ?
                """,
                (
                    decision.decision,
                    decision.model_dump_json(),
                    int(mutation["experiment_id"]),
                    int(mutation["parent_id"]),
                    organism_id,
                ),
            )
            current = connection.execute(
                "SELECT state FROM organisms WHERE id = ?",
                (organism_id,),
            ).fetchone()
            if current is not None and str(current["state"]) == "promoted":
                connection.execute(
                    "UPDATE organisms SET state = 'unconfirmed' WHERE id = ?",
                    (organism_id,),
                )
                connection.execute(
                    """
                    INSERT INTO state_transitions(
                        organism_id, from_state, to_state, reason, created_at
                    ) VALUES (?, 'promoted', 'unconfirmed', ?, ?)
                    """,
                    (organism_id, decision.reason, timestamp),
                )

    def record_causal_replay(
        self,
        mutation_id: int,
        *,
        task_id: str,
        reproduced: bool,
        detail: str,
    ) -> None:
        if not task_id:
            raise ValueError("causal replay task_id must not be empty")
        if type(reproduced) is not bool:
            raise TypeError("causal replay reproduced must be a strict boolean")
        if not detail.strip():
            raise ValueError("causal replay detail must not be empty")
        timestamp = _now()
        with self.connect() as connection, connection:
            mutation = self._mutation_row(connection, mutation_id)
            child_id = self._required_organism_id(mutation)
            connection.execute(
                """
                INSERT INTO causal_replays(
                    experiment_id, mutation_id, parent_id, child_id,
                    task_id, reproduced, detail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mutation_id, task_id) DO NOTHING
                """,
                (
                    int(mutation["experiment_id"]),
                    mutation_id,
                    int(mutation["parent_id"]),
                    child_id,
                    task_id,
                    int(reproduced),
                    detail,
                    timestamp,
                ),
            )
            row = connection.execute(
                """
                SELECT reproduced, detail
                FROM causal_replays
                WHERE mutation_id = ? AND task_id = ?
                """,
                (mutation_id, task_id),
            ).fetchone()
            if row is None:  # pragma: no cover - guarded by transaction
                raise RuntimeError("causal replay insert did not become visible")
            if bool(row["reproduced"]) is not reproduced or str(row["detail"]) != detail:
                raise ValueError("causal replay observation differs on replay")

    def organism_source_hash(self, organism_id: int) -> str:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT source_hash FROM organisms WHERE id = ?",
                (organism_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"organism does not exist: {organism_id}")
            return str(row["source_hash"])

    def eligible_parent_scores(self, experiment_id: int) -> list[tuple[int, ScoreVector]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, development_score_json
                FROM organisms
                WHERE experiment_id = ?
                  AND archive_member = 1
                  AND parent_eligible = 1
                  AND development_score_json IS NOT NULL
                ORDER BY id
                """,
                (experiment_id,),
            ).fetchall()
            return [
                (int(row["id"]), ScoreVector.model_validate_json(row["development_score_json"]))
                for row in rows
            ]

    def create_or_get_evaluation(
        self,
        *,
        experiment_id: int,
        organism_id: int,
        task_id: str,
        split: str,
        repetition: int,
        purpose: str | None = None,
        case_set: str = "hidden",
    ) -> int:
        if not task_id:
            raise ValueError("task_id must not be empty")
        if split not in {"development", "promotion", "audit"}:
            raise ValueError(f"unknown evaluation split: {split}")
        if type(repetition) is not int or repetition < 0:
            raise ValueError("repetition must be a non-negative strict integer")
        selected_purpose = split if purpose is None else purpose
        allowed_identity = {
            ("development", "development", "hidden"),
            ("promotion", "promotion", "hidden"),
            ("promotion", "replay", "reserved"),
            ("audit", "audit", "hidden"),
        }
        if (split, selected_purpose, case_set) not in allowed_identity:
            raise ValueError(
                "evaluation split, purpose, and case_set do not form a frozen identity"
            )
        timestamp = _now()
        with self.connect() as connection, connection:
            connection.execute(
                """
                INSERT INTO evaluations(
                    experiment_id, organism_id, task_id, split, repetition,
                    purpose, case_set, status, score_json, artifact_digest, detail,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', NULL, NULL, NULL, ?, ?)
                ON CONFLICT(
                    experiment_id, organism_id, task_id, split, repetition,
                    purpose, case_set
                ) DO NOTHING
                """,
                (
                    experiment_id,
                    organism_id,
                    task_id,
                    split,
                    repetition,
                    selected_purpose,
                    case_set,
                    timestamp,
                    timestamp,
                ),
            )
            row = connection.execute(
                """
                SELECT id
                FROM evaluations
                WHERE experiment_id = ? AND organism_id = ? AND task_id = ?
                  AND split = ? AND repetition = ?
                  AND purpose = ? AND case_set = ?
                """,
                (
                    experiment_id,
                    organism_id,
                    task_id,
                    split,
                    repetition,
                    selected_purpose,
                    case_set,
                ),
            ).fetchone()
            if row is None:  # pragma: no cover - guarded by transaction
                raise RuntimeError("evaluation insert did not become visible")
            evaluation_id = int(row["id"])
            transition_count = int(
                connection.execute(
                    """
                    SELECT COUNT(*) FROM evaluation_transitions
                    WHERE evaluation_id = ?
                    """,
                    (evaluation_id,),
                ).fetchone()[0]
            )
            if transition_count == 0:
                connection.execute(
                    """
                    INSERT INTO evaluation_transitions(
                        evaluation_id, from_status, to_status, detail, created_at
                    ) VALUES (?, NULL, 'pending', 'evaluation created', ?)
                    """,
                    (evaluation_id, timestamp),
                )
            return evaluation_id

    def start_evaluation(self, evaluation_id: int) -> str:
        timestamp = _now()
        with self.connect() as connection, connection:
            row = self._evaluation_row(connection, evaluation_id)
            status = str(row["status"])
            if status == "running":
                return status
            if status not in {"pending", "interrupted", "budget_exhausted"}:
                raise ValueError(f"evaluation status is terminal: {status}")
            connection.execute(
                """
                UPDATE evaluations
                SET status = 'running', score_json = NULL,
                    artifact_digest = NULL, detail = NULL, updated_at = ?
                WHERE id = ?
                """,
                (timestamp, evaluation_id),
            )
            connection.execute(
                """
                INSERT INTO evaluation_transitions(
                    evaluation_id, from_status, to_status, detail, created_at
                ) VALUES (?, ?, 'running', 'evaluation started', ?)
                """,
                (evaluation_id, status, timestamp),
            )
            return "running"

    def claim_evaluation(self, evaluation_id: int) -> str:
        """Atomically claim resumable work without duplicating an active call."""

        timestamp = _now()
        with self.connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._evaluation_row(connection, evaluation_id)
            status = str(row["status"])
            if status in {"running", "valid"}:
                return status
            if status not in {"pending", "interrupted", "budget_exhausted"}:
                raise ValueError(f"evaluation status is terminal: {status}")
            connection.execute(
                """
                UPDATE evaluations
                SET status = 'running', score_json = NULL,
                    artifact_digest = NULL, detail = NULL, updated_at = ?
                WHERE id = ?
                """,
                (timestamp, evaluation_id),
            )
            connection.execute(
                """
                INSERT INTO evaluation_transitions(
                    evaluation_id, from_status, to_status, detail, created_at
                ) VALUES (?, ?, 'running', 'evaluation started', ?)
                """,
                (evaluation_id, status, timestamp),
            )
            return "claimed"

    def finish_evaluation(
        self,
        evaluation_id: int,
        *,
        status: str,
        score: ScoreVector | None,
        artifact_digest: str | None,
        detail: str,
        artifact_kind: str | None = None,
        artifact_size_bytes: int | None = None,
        artifact_relative_path: str | None = None,
    ) -> None:
        if status not in {"valid", "invalid", "interrupted", "budget_exhausted"}:
            raise ValueError(f"unknown terminal evaluation status: {status}")
        if not detail.strip():
            raise ValueError("evaluation detail must not be empty")
        if status == "valid" and score is None:
            raise ValueError("valid evaluation requires a score")
        if status == "valid" and artifact_digest is None:
            raise ValueError("valid evaluation requires a registered artifact")
        if status != "valid" and score is not None:
            raise ValueError("only valid evaluations may persist a score")
        if artifact_digest is not None and (
            len(artifact_digest) != 64
            or any(character not in "0123456789abcdef" for character in artifact_digest)
        ):
            raise ValueError("artifact_digest must be a lowercase SHA-256")
        score_json = None if score is None else score.model_dump_json()
        timestamp = _now()
        with self.connect() as connection, connection:
            metadata = (artifact_kind, artifact_size_bytes, artifact_relative_path)
            if any(value is not None for value in metadata):
                if (
                    artifact_digest is None
                    or artifact_kind is None
                    or artifact_size_bytes is None
                    or artifact_relative_path is None
                ):
                    raise ValueError("evaluation artifact metadata must be complete")
                relative_path = self._validated_artifact_metadata(
                    digest=artifact_digest,
                    kind=artifact_kind,
                    size_bytes=artifact_size_bytes,
                    relative_path=artifact_relative_path,
                )
                self._register_artifact_tx(
                    connection,
                    digest=artifact_digest,
                    kind=artifact_kind,
                    size_bytes=artifact_size_bytes,
                    relative_path=relative_path,
                    timestamp=timestamp,
                )
            if artifact_digest is not None:
                artifact = connection.execute(
                    "SELECT 1 FROM artifacts WHERE digest = ?",
                    (artifact_digest,),
                ).fetchone()
                if artifact is None:
                    raise ValueError("evaluation references an unregistered artifact")
            row = self._evaluation_row(connection, evaluation_id)
            current = str(row["status"])
            if current == status:
                if (
                    row["score_json"] != score_json
                    or row["artifact_digest"] != artifact_digest
                    or str(row["detail"]) != detail
                ):
                    raise ValueError("persisted evaluation differs on replay")
                return
            if current in {"valid", "invalid"}:
                raise ValueError("persisted evaluation differs on replay")
            if current != "running":
                raise ValueError(f"cannot finish evaluation from status {current}")
            connection.execute(
                """
                UPDATE evaluations
                SET status = ?, score_json = ?, artifact_digest = ?,
                    detail = ?, updated_at = ?
                WHERE id = ? AND status = 'running'
                """,
                (
                    status,
                    score_json,
                    artifact_digest,
                    detail,
                    timestamp,
                    evaluation_id,
                ),
            )
            connection.execute(
                """
                INSERT INTO evaluation_transitions(
                    evaluation_id, from_status, to_status, detail, created_at
                ) VALUES (?, 'running', ?, ?, ?)
                """,
                (evaluation_id, status, detail, timestamp),
            )

    def evaluation_records(
        self,
        *,
        experiment_id: int,
        organism_id: int,
        split: str,
        purpose: str,
        case_set: str,
    ) -> tuple[EvaluationRecord, ...]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, experiment_id, organism_id, task_id, split,
                       repetition, purpose, case_set, status, score_json,
                       artifact_digest, detail
                FROM evaluations
                WHERE experiment_id = ? AND organism_id = ?
                  AND split = ? AND purpose = ? AND case_set = ?
                ORDER BY task_id, repetition, id
                """,
                (
                    experiment_id,
                    organism_id,
                    split,
                    purpose,
                    case_set,
                ),
            ).fetchall()
        return tuple(
            EvaluationRecord(
                id=int(row["id"]),
                experiment_id=int(row["experiment_id"]),
                organism_id=int(row["organism_id"]),
                task_id=str(row["task_id"]),
                split=str(row["split"]),
                repetition=int(row["repetition"]),
                purpose=str(row["purpose"]),
                case_set=str(row["case_set"]),
                status=str(row["status"]),
                score=(
                    None
                    if row["score_json"] is None
                    else ScoreVector.model_validate_json(str(row["score_json"]))
                ),
                artifact_digest=(
                    None if row["artifact_digest"] is None else str(row["artifact_digest"])
                ),
                detail=None if row["detail"] is None else str(row["detail"]),
            )
            for row in rows
        )

    def audit_evaluation_identities(
        self,
        experiment_id: int,
    ) -> tuple[tuple[int, str, int], ...]:
        """Return the experiment-wide frozen terminal-audit identities."""

        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT organism_id, task_id, repetition
                FROM evaluations
                WHERE experiment_id = ?
                  AND split = 'audit' AND purpose = 'audit' AND case_set = 'hidden'
                ORDER BY organism_id, task_id, repetition
                """,
                (experiment_id,),
            ).fetchall()
        return tuple(
            (int(row["organism_id"]), str(row["task_id"]), int(row["repetition"])) for row in rows
        )

    def freeze_audit_evaluation_plan(
        self,
        *,
        experiment_id: int,
        baseline_id: int,
        candidate_id: int,
        task_ids: tuple[str, ...],
    ) -> None:
        """Atomically bind an experiment to one exact terminal-audit pair."""

        if baseline_id == candidate_id:
            raise ValueError("audit baseline and candidate must differ")
        if not task_ids or any(not task_id for task_id in task_ids):
            raise ValueError("audit task identities must not be empty")
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("audit task identities must be unique")
        expected = tuple(
            sorted(
                (organism_id, task_id, 0)
                for organism_id in (baseline_id, candidate_id)
                for task_id in task_ids
            )
        )
        timestamp = _now()
        with self.connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT organism_id, task_id, repetition
                FROM evaluations
                WHERE experiment_id = ?
                  AND split = 'audit' AND purpose = 'audit' AND case_set = 'hidden'
                ORDER BY organism_id, task_id, repetition
                """,
                (experiment_id,),
            ).fetchall()
            existing = tuple(
                (int(row["organism_id"]), str(row["task_id"]), int(row["repetition"]))
                for row in rows
            )
            if existing:
                if existing != expected:
                    raise ValueError("existing identities differ from the frozen audit pair")
                return
            for organism_id, task_id, repetition in expected:
                cursor = connection.execute(
                    """
                    INSERT INTO evaluations(
                        experiment_id, organism_id, task_id, split, repetition,
                        purpose, case_set, status, score_json, artifact_digest, detail,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, 'audit', ?, 'audit', 'hidden',
                              'pending', NULL, NULL, NULL, ?, ?)
                    """,
                    (
                        experiment_id,
                        organism_id,
                        task_id,
                        repetition,
                        timestamp,
                        timestamp,
                    ),
                )
                evaluation_id = self._last_id(cursor)
                connection.execute(
                    """
                    INSERT INTO evaluation_transitions(
                        evaluation_id, from_status, to_status, detail, created_at
                    ) VALUES (?, NULL, 'pending', 'evaluation created', ?)
                    """,
                    (evaluation_id, timestamp),
                )

    @contextmanager
    def audit_operation_lock(self, experiment_id: int) -> Iterator[None]:
        """Claim terminal-audit execution across processes without a DB transaction."""

        if type(experiment_id) is not int or experiment_id <= 0:
            raise ValueError("experiment_id must be a positive strict integer")
        lock_path = self.path.with_name(f".{self.path.name}.audit-{experiment_id}.lock")
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        acquired = False
        try:
            os.fchmod(descriptor, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise OperationInProgress("audit operation is already active") from None
            acquired = True
            yield
        finally:
            if acquired:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def count_rows(self, table: str) -> int:
        if table not in self.table_names():
            raise ValueError(f"unknown table: {table}")
        with self.connect() as connection:
            row = connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
            return int(row[0])

    def register_artifact(
        self,
        *,
        digest: str,
        kind: str,
        size_bytes: int,
        relative_path: str,
    ) -> None:
        path = self._validated_artifact_metadata(
            digest=digest,
            kind=kind,
            size_bytes=size_bytes,
            relative_path=relative_path,
        )
        timestamp = _now()
        with self.connect() as connection, connection:
            self._register_artifact_tx(
                connection,
                digest=digest,
                kind=kind,
                size_bytes=size_bytes,
                relative_path=path,
                timestamp=timestamp,
            )

    def create_organism(
        self,
        experiment_id: int,
        source_hash: str,
        parent_id: int | None,
        state: str,
    ) -> int:
        if state not in _ALLOWED_TRANSITIONS:
            raise ValueError(f"unknown organism state: {state}")
        timestamp = _now()
        with self.connect() as connection, connection:
            cursor = connection.execute(
                """
                INSERT INTO organisms(
                    experiment_id, source_hash, parent_id, state, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (experiment_id, source_hash, parent_id, state, timestamp),
            )
            organism_id = self._last_id(cursor)
            connection.execute(
                """
                INSERT INTO state_transitions(
                    organism_id, from_state, to_state, reason, created_at
                ) VALUES (?, NULL, ?, ?, ?)
                """,
                (organism_id, state, "created", timestamp),
            )
            return organism_id

    def transition_organism(self, organism_id: int, to_state: str, *, reason: str) -> None:
        if not reason.strip():
            raise ValueError("transition reason must not be empty")
        with self.connect() as connection, connection:
            row = connection.execute(
                "SELECT state FROM organisms WHERE id = ?", (organism_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"organism does not exist: {organism_id}")
            from_state = str(row["state"])
            if from_state == to_state:
                return
            if to_state not in _ALLOWED_TRANSITIONS.get(from_state, frozenset()):
                raise InvalidTransition(f"{from_state} -> {to_state} is not allowed")
            timestamp = _now()
            archive_member = 1 if to_state == "archived" else None
            updated = connection.execute(
                """
                UPDATE organisms
                SET state = ?,
                    archive_member = COALESCE(?, archive_member)
                WHERE id = ? AND state = ?
                """,
                (to_state, archive_member, organism_id, from_state),
            )
            if updated.rowcount != 1:
                raise RuntimeError("organism state changed concurrently")
            connection.execute(
                """
                INSERT INTO state_transitions(
                    organism_id, from_state, to_state, reason, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (organism_id, from_state, to_state, reason, timestamp),
            )

    def organism_state(self, organism_id: int) -> str:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT state FROM organisms WHERE id = ?", (organism_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"organism does not exist: {organism_id}")
            return str(row["state"])

    def set_parent_eligibility(self, organism_id: int, *, eligible: bool) -> None:
        with self.connect() as connection, connection:
            updated = connection.execute(
                """
                UPDATE organisms
                SET parent_eligible = ?
                WHERE id = ? AND archive_member = 1
                """,
                (int(eligible), organism_id),
            )
            if updated.rowcount != 1:
                raise ValueError("only archived organisms can change parent eligibility")

    def organism_flags(self, organism_id: int) -> OrganismFlags:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT archive_member, parent_eligible
                FROM organisms
                WHERE id = ?
                """,
                (organism_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"organism does not exist: {organism_id}")
            return OrganismFlags(
                archive_member=bool(row["archive_member"]),
                parent_eligible=bool(row["parent_eligible"]),
            )

    @staticmethod
    def _validated_artifact_metadata(
        *,
        digest: str,
        kind: str,
        size_bytes: int,
        relative_path: str,
    ) -> PurePosixPath:
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("artifact digest must be a lowercase SHA-256")
        if not kind.strip():
            raise ValueError("artifact kind must not be empty")
        if type(size_bytes) is not int or size_bytes < 0:
            raise ValueError("artifact size_bytes must be a non-negative strict integer")
        path = PurePosixPath(relative_path)
        if (
            not relative_path
            or path.is_absolute()
            or ".." in path.parts
            or str(path) != relative_path
        ):
            raise ValueError("artifact path must be a canonical relative POSIX path")
        return path

    @staticmethod
    def _register_artifact_tx(
        connection: sqlite3.Connection,
        *,
        digest: str,
        kind: str,
        size_bytes: int,
        relative_path: PurePosixPath,
        timestamp: str,
    ) -> None:
        connection.execute(
            """
            INSERT INTO artifacts(
                digest, kind, size_bytes, relative_path, created_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(digest) DO NOTHING
            """,
            (digest, kind, size_bytes, str(relative_path), timestamp),
        )
        row = connection.execute(
            """
            SELECT kind, size_bytes, relative_path
            FROM artifacts
            WHERE digest = ?
            """,
            (digest,),
        ).fetchone()
        if row is None:  # pragma: no cover - guarded by the transaction
            raise RuntimeError("artifact insert did not become visible")
        if (
            str(row["kind"]) != kind
            or int(row["size_bytes"]) != size_bytes
            or str(row["relative_path"]) != str(relative_path)
        ):
            raise ValueError("artifact digest is already registered with different metadata")

    @staticmethod
    def _has_table(connection: sqlite3.Connection, name: str) -> bool:
        return (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (name,),
            ).fetchone()
            is not None
        )

    @staticmethod
    def _require_manifest_hash(manifest_hash: str, manifest_json: str) -> None:
        actual_hash = hashlib.sha256(manifest_json.encode()).hexdigest()
        if manifest_hash != actual_hash:
            raise ValueError("manifest hash does not match persisted manifest JSON")

    @staticmethod
    def _mutation_record(row: sqlite3.Row) -> MutationRecord:
        return MutationRecord(
            id=int(row["id"]),
            experiment_id=int(row["experiment_id"]),
            organism_id=(None if row["organism_id"] is None else int(row["organism_id"])),
            parent_id=int(row["parent_id"]),
            hypothesis=str(row["hypothesis"]),
            proposal_json=str(row["proposal_json"]),
            validation_json=(
                None if row["validation_json"] is None else str(row["validation_json"])
            ),
            selection_json=str(row["selection_json"]),
            stage=str(row["stage"]),
            status=str(row["status"]),
            iteration=int(row["iteration"]),
            idempotency_key=str(row["idempotency_key"]),
        )

    @staticmethod
    def _mutation_row(
        connection: sqlite3.Connection,
        mutation_id: int,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM mutations WHERE id = ?",
            (mutation_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"mutation does not exist: {mutation_id}")
        return cast(sqlite3.Row, row)

    @staticmethod
    def _evaluation_row(
        connection: sqlite3.Connection,
        evaluation_id: int,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM evaluations WHERE id = ?",
            (evaluation_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"evaluation does not exist: {evaluation_id}")
        return cast(sqlite3.Row, row)

    @staticmethod
    def _required_organism_id(mutation: sqlite3.Row) -> int:
        if mutation["organism_id"] is None:
            raise ValueError("mutation does not have a registered organism")
        return int(mutation["organism_id"])

    @staticmethod
    def _insert_mutation_transition(
        connection: sqlite3.Connection,
        *,
        mutation_id: int,
        from_stage: str | None,
        to_stage: str,
        from_status: str | None,
        to_status: str,
        reason: str,
        timestamp: str,
    ) -> None:
        connection.execute(
            """
            INSERT INTO mutation_transitions(
                mutation_id, from_stage, to_stage, from_status, to_status,
                reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mutation_id,
                from_stage,
                to_stage,
                from_status,
                to_status,
                reason,
                timestamp,
            ),
        )

    @staticmethod
    def _last_id(cursor: sqlite3.Cursor) -> int:
        if cursor.lastrowid is None:
            raise RuntimeError("SQLite did not return a row id")
        return int(cursor.lastrowid)

    @staticmethod
    def _migration_sources() -> list[tuple[int, str]]:
        found: list[tuple[int, str]] = []
        root = resources.files("rsi.migrations")
        for entry in root.iterdir():
            match = _MIGRATION_NAME.fullmatch(entry.name)
            if match is None:
                continue
            found.append((int(match.group("version")), entry.read_text(encoding="utf-8")))
        found.sort(key=lambda item: item[0])
        versions = [version for version, _ in found]
        if not found or versions != list(range(1, len(found) + 1)):
            raise RuntimeError(f"migrations must be contiguous from 1; found {versions}")
        return found
