from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest

import rsi.source_repository as source_repository
from rsi.activation_probe import ActivationOutputError
from rsi.artifacts import FilesystemArtifactStore
from rsi.container_probe import run_activation_probe
from rsi.database import Database
from rsi.docker_executor import ActivationProbeSpec, DockerExecutionResult
from rsi.models import MutationProposal, ResourceLimits
from rsi.mutations import ActivationReport, MutationRejected, ValidatedMutation
from rsi.source_repository import OrganismSourceRepository

_SOLVE_IMAGE_DIGEST = "sha256:" + "a" * 64


class CompleteActivation:
    def probe(
        self,
        *,
        parent_root: Path,
        candidate_root: Path,
        mutation: ValidatedMutation,
    ) -> ActivationReport:
        assert parent_root != candidate_root
        assert mutation.changed_paths == ("runtime.py",)
        return ActivationReport(
            imports_ok=True,
            scripted_probe_ok=True,
            executable_lines={"runtime.py": frozenset({1})},
            covered_lines={"runtime.py": frozenset({1})},
            rendered_prompt_paths=frozenset({"runtime.py"}),
        )


class FailingActivation:
    def probe(
        self,
        *,
        parent_root: Path,
        candidate_root: Path,
        mutation: ValidatedMutation,
    ) -> ActivationReport:
        return ActivationReport(
            imports_ok=False,
            scripted_probe_ok=False,
            executable_lines={},
            covered_lines={},
            rendered_prompt_paths=frozenset(),
        )


class RecordingDockerExecutor:
    def __init__(self, result: DockerExecutionResult) -> None:
        self.result = result
        self.specs: list[ActivationProbeSpec] = []

    def execute_activation_probe(
        self,
        spec: ActivationProbeSpec,
    ) -> DockerExecutionResult:
        self.specs.append(spec)
        return self.result


class InProcessProbeExecutor:
    """Exercise the fixed probe boundary without requiring a Docker daemon."""

    def execute_activation_probe(
        self,
        spec: ActivationProbeSpec,
    ) -> DockerExecutionResult:
        stdout = io.StringIO()
        stderr = io.StringIO()
        returncode = run_activation_probe(
            organism_path=spec.organism_dir / "agent.py",
            prompt_paths=spec.prompt_paths,
            stdout=stdout,
            stderr=stderr,
        )
        return DockerExecutionResult(
            status="completed",
            returncode=returncode,
            stdout=stdout.getvalue(),
            stderr=stderr.getvalue(),
            wall_seconds=0.1,
            timed_out=False,
            output_limited=False,
        )


def _proposal(parent_id: int) -> MutationProposal:
    return MutationProposal(
        parent_id=parent_id,
        hypothesis="Add an explicit future import.",
        expected_behavior="Keep behavior while exercising the mutation path.",
        risks=("No expected behavior change.",),
        unified_diff=(
            "diff --git a/runtime.py b/runtime.py\n"
            "--- a/runtime.py\n"
            "+++ b/runtime.py\n"
            "@@ -1,3 +1,4 @@\n"
            ' """Compact, editable coding-agent control loop."""\n'
            "+# activation-probe-covered marker\n"
            " \n"
            " from __future__ import annotations\n"
        ),
    )


def _prompt_body_proposal(parent_id: int) -> MutationProposal:
    return MutationProposal(
        parent_id=parent_id,
        hypothesis="Clarify one non-executable prompt-body line.",
        expected_behavior="The fixed scripted activation still terminates.",
        risks=("Prompt wording may affect candidate behavior.",),
        unified_diff=(
            "diff --git a/runtime.py b/runtime.py\n"
            "--- a/runtime.py\n"
            "+++ b/runtime.py\n"
            "@@ -20,3 +20,3 @@\n"
            ' DEFAULT_SYSTEM_TEMPLATE = """\\\n'
            "-You are a coding agent working inside an isolated repository.\n"
            "+You are a careful coding agent in an isolated repository.\n"
            " Respond with exactly one JSON object containing exactly one string field:\n"
        ),
    )


def _executable_proposal(parent_id: int) -> MutationProposal:
    return MutationProposal(
        parent_id=parent_id,
        hypothesis="Change executable import syntax without changing behavior.",
        expected_behavior="The future import remains effective.",
        risks=("V1 cannot trust candidate-side line coverage.",),
        unified_diff=(
            "diff --git a/runtime.py b/runtime.py\n"
            "--- a/runtime.py\n"
            "+++ b/runtime.py\n"
            "@@ -1,4 +1,4 @@\n"
            ' """Compact, editable coding-agent control loop."""\n'
            " \n"
            "-from __future__ import annotations\n"
            "+from __future__ import annotations  # explicit v1 import\n"
            " \n"
        ),
    )


def _knob_proposal(parent_id: int, *, extra_change: bool = False) -> MutationProposal:
    hunk = (
        "@@ -51,7 +51,7 @@\n"
        " \n"
        " @dataclass(frozen=True, slots=True)\n"
        " class OrganismConfig:\n"
        "     max_consecutive_format_errors: int = 3\n"
        "-    max_output_chars: int = 10_000\n"
        "+    max_output_chars: int = 20_000\n"
    )
    if extra_change:
        hunk += (
            "-    system_template: str = DEFAULT_SYSTEM_TEMPLATE\n"
            '+    system_template: str = DEFAULT_SYSTEM_TEMPLATE + ""\n'
        )
    else:
        hunk += "     system_template: str = DEFAULT_SYSTEM_TEMPLATE\n"
    hunk += "     task_template: str = DEFAULT_TASK_TEMPLATE\n"
    return MutationProposal(
        parent_id=parent_id,
        hypothesis="Select a larger bounded command-output window.",
        expected_behavior="Long command output retains a larger exact head and tail.",
        risks=("Larger observations use more context.",),
        unified_diff=(
            f"diff --git a/runtime.py b/runtime.py\n--- a/runtime.py\n+++ b/runtime.py\n{hunk}"
        ),
    )


def test_baseline_and_valid_child_are_content_addressed_registered_and_recoverable(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "state" / "results.sqlite")
    database.migrate()
    store = FilesystemArtifactStore(tmp_path / "state" / "artifacts")
    repository = OrganismSourceRepository(
        store=store,
        database=database,
        scratch_root=tmp_path / "state" / "workspaces",
        activation=CompleteActivation(),
        solve_image_digest=_SOLVE_IMAGE_DIGEST,
    )

    baseline = repository.create_baseline()
    child = repository.prepare_child(
        parent_digest=baseline.digest,
        proposal=_proposal(7),
        expected_parent_id=7,
    )

    assert baseline.digest != child.digest
    assert child.changed_paths == ("runtime.py",)
    recovered = tmp_path / "recovered"
    repository.materialize(child.digest, recovered)
    assert "activation-probe-covered" in (recovered / "runtime.py").read_text(encoding="utf-8")
    assert (recovered / "ORIGIN.json").is_file()
    assert database.count_rows("artifacts") == 2
    assert not any(repository.scratch_root.iterdir())


def test_source_repository_requires_a_pinned_solve_image_digest(tmp_path: Path) -> None:
    database = Database(tmp_path / "state" / "results.sqlite")
    database.migrate()

    with pytest.raises(ValueError, match="solve image digest"):
        OrganismSourceRepository(
            store=FilesystemArtifactStore(tmp_path / "state" / "artifacts"),
            database=database,
            scratch_root=tmp_path / "state" / "workspaces",
            activation=CompleteActivation(),
        )


def test_failed_activation_is_not_archived_and_scratch_is_removed(tmp_path: Path) -> None:
    database = Database(tmp_path / "state" / "results.sqlite")
    database.migrate()
    repository = OrganismSourceRepository(
        store=FilesystemArtifactStore(tmp_path / "state" / "artifacts"),
        database=database,
        scratch_root=tmp_path / "state" / "workspaces",
        activation=FailingActivation(),
        solve_image_digest=_SOLVE_IMAGE_DIGEST,
    )
    baseline = repository.create_baseline()

    with pytest.raises(MutationRejected, match="candidate import probe failed"):
        repository.prepare_child(
            parent_digest=baseline.digest,
            proposal=_proposal(7),
            expected_parent_id=7,
        )

    assert database.count_rows("artifacts") == 1
    assert not any(repository.scratch_root.iterdir())


def test_parent_export_is_disposable_and_read_from_verified_snapshot(tmp_path: Path) -> None:
    database = Database(tmp_path / "state" / "results.sqlite")
    database.migrate()
    repository = OrganismSourceRepository(
        store=FilesystemArtifactStore(tmp_path / "state" / "artifacts"),
        database=database,
        scratch_root=tmp_path / "state" / "workspaces",
        activation=CompleteActivation(),
        solve_image_digest=_SOLVE_IMAGE_DIGEST,
    )
    baseline = repository.create_baseline()

    with repository.parent_export(baseline.digest) as exported:
        assert exported.is_dir()
        (exported / "runtime.py").write_text("untrusted live edit\n", encoding="utf-8")
        exported_path = exported

    assert not exported_path.exists()
    recovered = tmp_path / "recovered"
    repository.materialize(baseline.digest, recovered)
    assert "untrusted live edit" not in (recovered / "runtime.py").read_text(encoding="utf-8")


def test_docker_activation_probe_requires_clean_completed_execution(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "parent"
    candidate = tmp_path / "candidate"
    parent.mkdir()
    candidate.mkdir()
    (parent / "runtime.py").write_text('"""parent"""\n', encoding="utf-8")
    (candidate / "runtime.py").write_text(
        '"""parent"""\n# activation-probe-covered marker\n',
        encoding="utf-8",
    )
    executor = RecordingDockerExecutor(
        DockerExecutionResult(
            status="completed",
            returncode=0,
            stdout="{}\n",
            stderr="candidate warning\n",
            wall_seconds=0.1,
            timed_out=False,
            output_limited=False,
        )
    )
    probe = source_repository.DockerActivationProbe(
        executor=executor,
        solve_image="sha256:" + "a" * 64,
        limits=ResourceLimits(),
        prompt_paths=frozenset({"runtime.py"}),
        token_hex=lambda length: "b" * (length * 2),
    )
    validated = OrganismSourceRepository(
        store=FilesystemArtifactStore(tmp_path / "artifacts"),
        database=Database(tmp_path / "results.sqlite"),
        scratch_root=tmp_path / "scratch",
        activation=FailingActivation(),
        solve_image_digest=_SOLVE_IMAGE_DIGEST,
    ).validator.inspect(_proposal(7), expected_parent_id=7)

    with pytest.raises(ActivationOutputError, match="stderr"):
        probe.probe(
            parent_root=parent,
            candidate_root=candidate,
            mutation=validated,
        )


def test_docker_activation_probe_strictly_parses_clean_stdout(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    candidate = tmp_path / "candidate"
    parent.mkdir()
    candidate.mkdir()
    (parent / "runtime.py").write_text('"""parent"""\n', encoding="utf-8")
    (candidate / "runtime.py").write_text(
        '"""parent"""\n# activation-probe-covered marker\n',
        encoding="utf-8",
    )
    raw = (
        '{"covered_lines":{"runtime.py":[]},"executable_lines":{"runtime.py":[]},'
        '"imports_ok":true,"rendered_prompt_paths":["runtime.py"],"schema":1,'
        '"scripted_probe_ok":true}\n'
    )
    executor = RecordingDockerExecutor(
        DockerExecutionResult(
            status="completed",
            returncode=0,
            stdout=raw,
            stderr="",
            wall_seconds=0.1,
            timed_out=False,
            output_limited=False,
        )
    )
    probe = source_repository.DockerActivationProbe(
        executor=executor,
        solve_image="sha256:" + "a" * 64,
        limits=ResourceLimits(),
        prompt_paths=frozenset({"runtime.py"}),
        token_hex=lambda length: "b" * (length * 2),
    )
    database = Database(tmp_path / "results.sqlite")
    database.migrate()
    validated = OrganismSourceRepository(
        store=FilesystemArtifactStore(tmp_path / "artifacts"),
        database=database,
        scratch_root=tmp_path / "scratch",
        activation=FailingActivation(),
        solve_image_digest=_SOLVE_IMAGE_DIGEST,
    ).validator.inspect(_proposal(7), expected_parent_id=7)

    report = probe.probe(
        parent_root=parent,
        candidate_root=candidate,
        mutation=validated,
    )

    assert report.imports_ok is True
    assert report.rendered_prompt_paths == frozenset({"runtime.py"})
    spec = executor.specs[0]
    assert spec.solve_image == "sha256:" + "a" * 64
    assert spec.prompt_paths == ("runtime.py",)


def test_docker_composition_archives_statically_non_executable_prompt_body_edit(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "state" / "results.sqlite")
    database.migrate()
    repository = OrganismSourceRepository.for_docker(
        store=FilesystemArtifactStore(tmp_path / "state" / "artifacts"),
        database=database,
        scratch_root=tmp_path / "state" / "workspaces",
        executor=InProcessProbeExecutor(),  # type: ignore[arg-type]
        solve_image="sha256:" + "a" * 64,
        limits=ResourceLimits(),
    )
    baseline = repository.create_baseline()

    child = repository.prepare_child(
        parent_digest=baseline.digest,
        proposal=_prompt_body_proposal(7),
        expected_parent_id=7,
    )

    assert child.digest != baseline.digest
    assert database.count_rows("artifacts") == 2


def test_docker_composition_rejects_every_changed_executable_line(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "state" / "results.sqlite")
    database.migrate()
    repository = OrganismSourceRepository.for_docker(
        store=FilesystemArtifactStore(tmp_path / "state" / "artifacts"),
        database=database,
        scratch_root=tmp_path / "state" / "workspaces",
        executor=InProcessProbeExecutor(),  # type: ignore[arg-type]
        solve_image="sha256:" + "a" * 64,
        limits=ResourceLimits(),
    )
    baseline = repository.create_baseline()

    with pytest.raises(MutationRejected, match="changed executable lines are uncovered"):
        repository.prepare_child(
            parent_digest=baseline.digest,
            proposal=_executable_proposal(7),
            expected_parent_id=7,
        )

    assert database.count_rows("artifacts") == 1
    assert not any(repository.scratch_root.iterdir())


def test_docker_composition_accepts_only_the_trusted_runtime_knob_and_emits_evidence(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "state" / "results.sqlite")
    database.migrate()
    solve_image = "sha256:" + "a" * 64
    repository = OrganismSourceRepository.for_docker(
        store=FilesystemArtifactStore(tmp_path / "state" / "artifacts"),
        database=database,
        scratch_root=tmp_path / "state" / "workspaces",
        executor=InProcessProbeExecutor(),  # type: ignore[arg-type]
        solve_image=solve_image,
        limits=ResourceLimits(),
    )
    baseline = repository.create_baseline()
    proposal = _knob_proposal(7)

    child = repository.prepare_child(
        parent_digest=baseline.digest,
        proposal=proposal,
        expected_parent_id=7,
    )

    assert child.digest != baseline.digest
    assert json.loads(child.validation_json) == {
        "changed_paths": ["runtime.py"],
        "diff_sha256": hashlib.sha256(proposal.unified_diff.encode()).hexdigest(),
        "knob": {
            "name": "OrganismConfig.max_output_chars",
            "new_value": 20_000,
            "old_value": 10_000,
        },
        "policy_version": "dgm-v1-constrained-knob-v1",
        "semantic_probe_ok": True,
        "solve_image_digest": solve_image,
    }


def test_docker_composition_rejects_knob_plus_a_second_ast_change(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "state" / "results.sqlite")
    database.migrate()
    repository = OrganismSourceRepository.for_docker(
        store=FilesystemArtifactStore(tmp_path / "state" / "artifacts"),
        database=database,
        scratch_root=tmp_path / "state" / "workspaces",
        executor=InProcessProbeExecutor(),  # type: ignore[arg-type]
        solve_image="sha256:" + "a" * 64,
        limits=ResourceLimits(),
    )
    baseline = repository.create_baseline()

    with pytest.raises(MutationRejected, match="changed executable lines are uncovered"):
        repository.prepare_child(
            parent_digest=baseline.digest,
            proposal=_knob_proposal(7, extra_change=True),
            expected_parent_id=7,
        )
