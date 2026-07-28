import hashlib
import json
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from rsi.database import Database, InvalidTransition, MigrationDrift
from rsi.models import MutationProposal, ScoreVector

EXPECTED_TABLES = {
    "artifacts",
    "causal_replays",
    "evaluations",
    "evaluation_transitions",
    "experiment_transitions",
    "experiments",
    "model_calls",
    "mutations",
    "organisms",
    "promotions",
    "schema_migrations",
    "state_transitions",
}


def create_experiment(db: Database, manifest_json: str = "{}") -> int:
    digest = hashlib.sha256(manifest_json.encode()).hexdigest()
    return db.create_experiment(digest, manifest_json)


def _validation_proposal(parent_id: int) -> MutationProposal:
    return MutationProposal(
        parent_id=parent_id,
        hypothesis="Clarify one runtime prompt.",
        expected_behavior="The prompt remains renderable.",
        risks=("Wording may change behavior.",),
        unified_diff=(
            "diff --git a/runtime.py b/runtime.py\n"
            "--- a/runtime.py\n"
            "+++ b/runtime.py\n"
            "@@ -1 +1 @@\n"
            "-VALUE = 1\n"
            "+VALUE = 2\n"
        ),
    )


def _validation_document(
    proposal: MutationProposal,
    **updates: object,
) -> str:
    document: dict[str, object] = {
        "changed_paths": ["runtime.py"],
        "diff_sha256": hashlib.sha256(proposal.unified_diff.encode()).hexdigest(),
        "knob": None,
        "policy_version": "dgm-v1-constrained-knob-v1",
        "semantic_probe_ok": True,
        "solve_image_digest": "sha256:" + "c" * 64,
    }
    document.update(updates)
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def test_migrations_create_expected_tables_and_are_idempotent(tmp_path: Path) -> None:
    # Catches partial schemas and migrations that cannot safely resume.
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    db.migrate()

    assert db.table_names() >= EXPECTED_TABLES
    assert db.applied_migrations() == [1, 2]


def test_migration_0002_adds_durable_plan_and_evidence_constraints(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()

    with db.connect() as connection:
        mutation_columns = {
            str(row["name"]) for row in connection.execute("PRAGMA table_info(mutations)")
        }
        evaluation_columns = {
            str(row["name"]) for row in connection.execute("PRAGMA table_info(evaluations)")
        }
        evaluation_foreign_keys = {
            (str(row["from"]), str(row["table"]), str(row["to"]))
            for row in connection.execute("PRAGMA foreign_key_list(evaluations)")
        }
        organism_foreign_keys = {
            (str(row["from"]), str(row["table"]), str(row["to"]))
            for row in connection.execute("PRAGMA foreign_key_list(organisms)")
        }

    assert "iteration" in mutation_columns
    assert {"purpose", "case_set"} <= evaluation_columns
    assert ("artifact_digest", "artifacts", "digest") in evaluation_foreign_keys
    assert ("source_artifact_digest", "artifacts", "digest") in organism_foreign_keys


def test_organism_state_machine_rejects_skipping_validation(tmp_path: Path) -> None:
    # Catches descendants reaching paid evaluation without mutation validation.
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment_id = create_experiment(db)
    organism_id = db.create_organism(
        experiment_id=experiment_id,
        source_hash="a" * 64,
        parent_id=None,
        state="proposed",
    )

    with pytest.raises(InvalidTransition):
        db.transition_organism(organism_id, "screened", reason="skip")

    db.transition_organism(organism_id, "validated", reason="contracts passed")
    db.transition_organism(organism_id, "validated", reason="replayed after crash")
    db.transition_organism(organism_id, "screened", reason="dev complete")
    assert db.organism_state(organism_id) == "screened"


def test_source_hash_is_unique_within_experiment(tmp_path: Path) -> None:
    # Catches duplicate descendants consuming evaluation budget.
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment_id = create_experiment(db)
    db.create_organism(experiment_id, "a" * 64, None, "proposed")

    with pytest.raises(sqlite3.IntegrityError):
        db.create_organism(experiment_id, "a" * 64, None, "proposed")


def test_manifest_hash_must_match_exact_persisted_json(tmp_path: Path) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()

    with pytest.raises(ValueError, match="manifest hash"):
        db.create_experiment("f" * 64, "{}")


def test_parent_must_belong_to_same_experiment(tmp_path: Path) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    first = create_experiment(db, '{"name":"first"}')
    second = create_experiment(db, '{"name":"second"}')
    parent = db.create_organism(first, "a" * 64, None, "proposed")

    with pytest.raises(sqlite3.IntegrityError):
        db.create_organism(second, "b" * 64, parent, "proposed")


def test_archive_membership_and_parent_eligibility_survive_rejected_promotion(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db)
    organism = db.create_organism(experiment, "a" * 64, None, "proposed")
    db.transition_organism(organism, "validated", reason="valid")
    db.transition_organism(organism, "screened", reason="screened")
    db.transition_organism(organism, "archived", reason="unique child")
    db.set_parent_eligibility(organism, eligible=True)
    db.transition_organism(organism, "promotion_pending", reason="promotion round")
    db.transition_organism(organism, "rejected", reason="tie")

    flags = db.organism_flags(organism)
    assert flags.archive_member is True
    assert flags.parent_eligible is True
    assert db.organism_state(organism) == "rejected"


def test_interruption_is_not_an_organism_lifecycle_state(tmp_path: Path) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db)

    with pytest.raises(ValueError, match="unknown"):
        db.create_organism(experiment, "a" * 64, None, "interrupted")


def test_migration_checksum_drift_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    monkeypatch.setattr(
        Database,
        "_migration_sources",
        staticmethod(lambda: [(1, "SELECT 1;")]),
    )

    with pytest.raises(MigrationDrift):
        db.migrate()


def test_evaluation_lifecycle_is_idempotent_and_rejects_changed_replay(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db)
    organism = db.create_organism(experiment, "a" * 64, None, "proposed")
    evaluation = db.create_or_get_evaluation(
        experiment_id=experiment,
        organism_id=organism,
        task_id="task-one",
        split="development",
        repetition=0,
    )

    assert db.start_evaluation(evaluation) == "running"
    score = ScoreVector(
        successful_runs=1,
        total_runs=1,
        invalid_runs=0,
        task_passes={"task-one": True},
        usd_cost=Decimal("0.1"),
        wall_seconds=1,
    )
    db.register_artifact(
        digest="b" * 64,
        kind="evaluation",
        size_bytes=10,
        relative_path="evaluations/" + "b" * 64 + ".json",
    )
    db.finish_evaluation(
        evaluation,
        status="valid",
        score=score,
        artifact_digest="b" * 64,
        detail="hidden cases passed",
    )
    db.finish_evaluation(
        evaluation,
        status="valid",
        score=score,
        artifact_digest="b" * 64,
        detail="hidden cases passed",
    )

    with pytest.raises(ValueError, match="differs"):
        db.finish_evaluation(
            evaluation,
            status="invalid",
            score=None,
            artifact_digest=None,
            detail="changed replay",
        )
    with db.connect() as connection:
        row = connection.execute(
            "SELECT status, score_json, artifact_digest FROM evaluations WHERE id = ?",
            (evaluation,),
        ).fetchone()
        transitions = connection.execute(
            "SELECT to_status FROM evaluation_transitions WHERE evaluation_id = ? ORDER BY id",
            (evaluation,),
        ).fetchall()
    assert row is not None and row["status"] == "valid"
    assert row["score_json"] == score.model_dump_json()
    assert row["artifact_digest"] == "b" * 64
    assert [item["to_status"] for item in transitions] == ["pending", "running", "valid"]


def test_finish_evaluation_rejects_an_unregistered_artifact_digest(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db)
    organism = db.create_organism(experiment, "a" * 64, None, "proposed")
    evaluation = db.create_or_get_evaluation(
        experiment_id=experiment,
        organism_id=organism,
        task_id="task-one",
        split="development",
        repetition=0,
    )
    db.start_evaluation(evaluation)
    score = ScoreVector(
        successful_runs=1,
        total_runs=1,
        invalid_runs=0,
        task_passes={"task-one": True},
        usd_cost=Decimal("0.1"),
        wall_seconds=1,
    )

    with pytest.raises(ValueError, match="registered artifact"):
        db.finish_evaluation(
            evaluation,
            status="valid",
            score=score,
            artifact_digest="b" * 64,
            detail="result exists only in memory",
        )


def test_evaluation_identity_distinguishes_hidden_promotion_and_reserved_replay(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db)
    organism = db.create_organism(experiment, "a" * 64, None, "proposed")

    promotion = db.create_or_get_evaluation(
        experiment_id=experiment,
        organism_id=organism,
        task_id="task-one",
        split="promotion",
        repetition=0,
        purpose="promotion",
        case_set="hidden",
    )
    replay = db.create_or_get_evaluation(
        experiment_id=experiment,
        organism_id=organism,
        task_id="task-one",
        split="promotion",
        repetition=0,
        purpose="replay",
        case_set="reserved",
    )

    assert promotion != replay


def test_evaluation_identity_cannot_cross_experiments(tmp_path: Path) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    first = create_experiment(db, '{"name":"first"}')
    second = create_experiment(db, '{"name":"second"}')
    organism = db.create_organism(first, "a" * 64, None, "proposed")

    with pytest.raises(sqlite3.IntegrityError):
        db.create_or_get_evaluation(
            experiment_id=second,
            organism_id=organism,
            task_id="task-one",
            split="development",
            repetition=0,
        )


def test_artifact_registration_is_idempotent_but_digest_metadata_is_immutable(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()

    db.register_artifact(
        digest="a" * 64,
        kind="organism-source",
        size_bytes=123,
        relative_path="sha256/aa/" + "a" * 64 + ".tar",
    )
    db.register_artifact(
        digest="a" * 64,
        kind="organism-source",
        size_bytes=123,
        relative_path="sha256/aa/" + "a" * 64 + ".tar",
    )

    with pytest.raises(ValueError, match="different metadata"):
        db.register_artifact(
            digest="a" * 64,
            kind="trajectory",
            size_bytes=123,
            relative_path="sha256/aa/" + "a" * 64 + ".tar",
        )
    with pytest.raises(ValueError, match="relative"):
        db.register_artifact(
            digest="b" * 64,
            kind="trajectory",
            size_bytes=1,
            relative_path="../escape",
        )
    assert db.count_rows("artifacts") == 1


def test_experiment_closes_only_after_every_frozen_iteration_is_terminal(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db, '{"iterations":1,"seed":7}')
    baseline = db.create_organism(experiment, "a" * 64, None, "archived")
    mutation = db.create_or_get_mutation(
        experiment_id=experiment,
        parent_id=baseline,
        iteration=0,
        idempotency_key=f"experiment:{experiment}:iteration:0",
        selection_json="{}",
    )

    with pytest.raises(ValueError, match="not terminal"):
        db.close_experiment(experiment, expected_iterations=1)

    db.mark_mutation_status(
        mutation.id,
        status="broken",
        reason="activation failed",
        terminal=True,
    )
    db.close_experiment(experiment, expected_iterations=1)
    db.close_experiment(experiment, expected_iterations=1)

    with db.connect() as connection:
        row = connection.execute(
            "SELECT status FROM experiments WHERE id = ?",
            (experiment,),
        ).fetchone()
    assert row is not None
    assert row["status"] == "closed"


def test_prepared_child_persists_canonical_validation_evidence(tmp_path: Path) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db, '{"iterations":1,"seed":7}')
    parent = db.create_organism(experiment, "a" * 64, None, "archived")
    mutation = db.create_or_get_mutation(
        experiment_id=experiment,
        parent_id=parent,
        iteration=0,
        idempotency_key=f"experiment:{experiment}:iteration:0",
        selection_json="{}",
    )
    proposal = _validation_proposal(parent)
    db.set_mutation_proposal(
        mutation.id,
        proposal_json=proposal.model_dump_json(),
        hypothesis=proposal.hypothesis,
    )
    validation_json = _validation_document(proposal)

    organism_id = db.register_prepared_child(
        mutation.id,
        source_hash="b" * 64,
        source_artifact_size_bytes=123,
        source_artifact_relative_path=f"sources/{'b' * 64}.tar",
        validation_json=validation_json,
    )

    assert organism_id is not None
    persisted = db.mutation_by_key(f"experiment:{experiment}:iteration:0")
    assert persisted is not None
    assert persisted.validation_json == validation_json


@pytest.mark.parametrize(
    "validation_json",
    [
        "{}",
        (
            '{"changed_paths":["runtime.py"],"diff_sha256":"'
            + "d" * 64
            + '","knob":null,"policy_version":"wrong",'
            '"semantic_probe_ok":true,"solve_image_digest":"sha256:' + "c" * 64 + '"}'
        ),
        (
            '{"changed_paths":["runtime.py"],"diff_sha256":"'
            + "d" * 64
            + '","knob":null,"policy_version":"dgm-v1-constrained-knob-v1",'
            '"semantic_probe_ok":false,"solve_image_digest":"sha256:' + "c" * 64 + '"}'
        ),
        (
            '{"changed_paths":["runtime.py"],"diff_sha256":"'
            + "d" * 64
            + '","knob":null,"policy_version":"dgm-v1-constrained-knob-v1",'
            '"semantic_probe_ok":true,"solve_image_digest":null}'
        ),
        (
            '{"changed_paths":["runtime.py"],"diff_sha256":"'
            + "d" * 64
            + '","knob":{"name":"OrganismConfig.max_output_chars",'
            '"new_value":3000,"old_value":10000},'
            '"policy_version":"dgm-v1-constrained-knob-v1",'
            '"semantic_probe_ok":true,"solve_image_digest":"sha256:' + "c" * 64 + '"}'
        ),
        (
            '{"changed_paths":["runtime.py","agent.py"],"diff_sha256":"'
            + "d" * 64
            + '","knob":null,"policy_version":"dgm-v1-constrained-knob-v1",'
            '"semantic_probe_ok":true,"solve_image_digest":"sha256:' + "c" * 64 + '"}'
        ),
        (
            '{"changed_paths":["runtime.py"],"diff_sha256":"'
            + "d" * 64
            + '","knob":null,"policy_version":"dgm-v1-constrained-knob-v1",'
            '"semantic_probe_ok":true,"solve_image_digest":"sha256:'
            + "c" * 64
            + '","unexpected":true}'
        ),
    ],
)
def test_prepared_child_rejects_incomplete_validation_evidence(
    tmp_path: Path,
    validation_json: str,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db, '{"iterations":1,"seed":7}')
    parent = db.create_organism(experiment, "a" * 64, None, "archived")
    mutation = db.create_or_get_mutation(
        experiment_id=experiment,
        parent_id=parent,
        iteration=0,
        idempotency_key=f"experiment:{experiment}:iteration:0",
        selection_json="{}",
    )
    proposal = _validation_proposal(parent)
    db.set_mutation_proposal(
        mutation.id,
        proposal_json=proposal.model_dump_json(),
        hypothesis=proposal.hypothesis,
    )

    with pytest.raises(ValueError, match="validation evidence"):
        db.register_prepared_child(
            mutation.id,
            source_hash="b" * 64,
            source_artifact_size_bytes=123,
            source_artifact_relative_path=f"sources/{'b' * 64}.tar",
            validation_json=validation_json,
        )


@pytest.mark.parametrize(
    "updates",
    [
        {"changed_paths": ["agent.py"]},
        {"diff_sha256": "d" * 64},
    ],
)
def test_prepared_child_binds_validation_evidence_to_persisted_proposal(
    tmp_path: Path,
    updates: dict[str, object],
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db, '{"iterations":1,"seed":7}')
    parent = db.create_organism(experiment, "a" * 64, None, "archived")
    mutation = db.create_or_get_mutation(
        experiment_id=experiment,
        parent_id=parent,
        iteration=0,
        idempotency_key=f"experiment:{experiment}:iteration:0",
        selection_json="{}",
    )
    proposal = _validation_proposal(parent)
    db.set_mutation_proposal(
        mutation.id,
        proposal_json=proposal.model_dump_json(),
        hypothesis=proposal.hypothesis,
    )

    with pytest.raises(ValueError, match="persisted proposal"):
        db.register_prepared_child(
            mutation.id,
            source_hash="b" * 64,
            source_artifact_size_bytes=123,
            source_artifact_relative_path=f"sources/{'b' * 64}.tar",
            validation_json=_validation_document(proposal, **updates),
        )


def test_prepared_child_requires_a_strict_true_semantic_result(tmp_path: Path) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db, '{"iterations":1,"seed":7}')
    parent = db.create_organism(experiment, "a" * 64, None, "archived")
    mutation = db.create_or_get_mutation(
        experiment_id=experiment,
        parent_id=parent,
        iteration=0,
        idempotency_key=f"experiment:{experiment}:iteration:0",
        selection_json="{}",
    )
    proposal = _validation_proposal(parent)
    db.set_mutation_proposal(
        mutation.id,
        proposal_json=proposal.model_dump_json(),
        hypothesis=proposal.hypothesis,
    )

    with pytest.raises(ValueError, match="exact schema"):
        db.register_prepared_child(
            mutation.id,
            source_hash="b" * 64,
            source_artifact_size_bytes=123,
            source_artifact_relative_path=f"sources/{'b' * 64}.tar",
            validation_json=_validation_document(proposal, semantic_probe_ok=1),
        )


def test_prepared_child_rejects_noncanonical_validation_evidence(tmp_path: Path) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db, '{"iterations":1,"seed":7}')
    parent = db.create_organism(experiment, "a" * 64, None, "archived")
    mutation = db.create_or_get_mutation(
        experiment_id=experiment,
        parent_id=parent,
        iteration=0,
        idempotency_key=f"experiment:{experiment}:iteration:0",
        selection_json="{}",
    )
    proposal = _validation_proposal(parent)
    db.set_mutation_proposal(
        mutation.id,
        proposal_json=proposal.model_dump_json(),
        hypothesis=proposal.hypothesis,
    )

    with pytest.raises(ValueError, match="canonical JSON"):
        db.register_prepared_child(
            mutation.id,
            source_hash="b" * 64,
            source_artifact_size_bytes=123,
            source_artifact_relative_path=f"sources/{'b' * 64}.tar",
            validation_json="{ }",
        )


def test_experiment_close_rejects_missing_iterations(tmp_path: Path) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db, '{"iterations":1,"seed":7}')

    with pytest.raises(ValueError, match="expected 1"):
        db.close_experiment(experiment, expected_iterations=1)


def test_experiment_close_rejects_noncontiguous_iteration_identities(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db, '{"iterations":2,"seed":7}')
    baseline = db.create_organism(experiment, "a" * 64, None, "archived")
    for iteration in (0, 2):
        mutation = db.create_or_get_mutation(
            experiment_id=experiment,
            parent_id=baseline,
            iteration=iteration,
            idempotency_key=f"experiment:{experiment}:iteration:{iteration}",
            selection_json="{}",
        )
        db.mark_mutation_status(
            mutation.id,
            status="broken",
            reason="terminal test mutation",
            terminal=True,
        )

    with pytest.raises(ValueError, match="contiguous"):
        db.close_experiment(experiment, expected_iterations=2)


def test_experiment_close_rejects_caller_count_that_differs_from_frozen_manifest(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "results.sqlite")
    db.migrate()
    experiment = create_experiment(db, '{"iterations":2,"seed":7}')
    baseline = db.create_organism(experiment, "a" * 64, None, "archived")
    mutation = db.create_or_get_mutation(
        experiment_id=experiment,
        parent_id=baseline,
        iteration=0,
        idempotency_key=f"experiment:{experiment}:iteration:0",
        selection_json="{}",
    )
    db.mark_mutation_status(
        mutation.id,
        status="broken",
        reason="terminal test mutation",
        terminal=True,
    )

    with pytest.raises(ValueError, match="frozen manifest"):
        db.close_experiment(experiment, expected_iterations=1)
