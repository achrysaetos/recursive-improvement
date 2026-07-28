"""Trusted content-addressed organism preparation outside Git."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from secrets import token_hex
from typing import Protocol

from rsi.activation_probe import (
    ActivationOutputError,
    build_activation_report,
    executable_line_inventory,
)
from rsi.artifacts import FilesystemArtifactStore, StoredArtifact
from rsi.database import Database
from rsi.docker_executor import (
    ActivationProbeSpec,
    DockerExecutionError,
    DockerExecutionResult,
    LocalDockerExecutor,
)
from rsi.knob_mutation import (
    POLICY_VERSION,
    KnobMutationError,
    KnobValidationEvidence,
    RuntimeKnobMutation,
    ValidationEvidence,
    inspect_runtime_knob_mutation,
)
from rsi.models import MutationProposal, ResourceLimits
from rsi.mutations import (
    DEFAULT_ORGANISM_POLICY,
    ActivationReport,
    MutationRejected,
    MutationValidator,
    ValidatedMutation,
)
from rsi.organisms import BaselineOrganismExporter


class ActivationProbe(Protocol):
    def probe(
        self,
        *,
        parent_root: Path,
        candidate_root: Path,
        mutation: ValidatedMutation,
    ) -> ActivationReport:
        """Return isolated import, scripted-runtime, prompt, and coverage evidence."""


class ActivationDockerExecutor(Protocol):
    def execute_activation_probe(
        self,
        spec: ActivationProbeSpec,
    ) -> DockerExecutionResult: ...


class DockerActivationProbe:
    """Production activation adapter using the immutable solve image.

    Candidate code executes only in the solve container's disposable child
    interpreter. Candidate-produced per-line coverage remains untrusted. The
    trusted host approves only the structurally constrained runtime knob line.
    """

    def __init__(
        self,
        *,
        executor: ActivationDockerExecutor,
        solve_image: str,
        limits: ResourceLimits,
        prompt_paths: frozenset[str],
        token_hex: Callable[[int], str] = token_hex,
    ) -> None:
        self._executor = executor
        self._solve_image = solve_image
        self._limits = limits
        self._prompt_paths = prompt_paths
        self._token_hex = token_hex

    def probe(
        self,
        *,
        parent_root: Path,
        candidate_root: Path,
        mutation: ValidatedMutation,
    ) -> ActivationReport:
        parent_executable_lines = executable_line_inventory(parent_root)
        try:
            knob = inspect_runtime_knob_mutation(
                parent_root,
                candidate_root,
                changed_paths=mutation.changed_paths,
            )
        except KnobMutationError as error:
            raise ActivationOutputError(str(error)) from error
        trusted_covered = {} if knob is None else {"runtime.py": knob.covered_lines}
        spec = ActivationProbeSpec(
            run_id=f"activation-{self._token_hex(8)}",
            solve_image=self._solve_image,
            organism_dir=candidate_root,
            limits=self._limits,
            prompt_paths=tuple(sorted(set(mutation.changed_paths) & self._prompt_paths)),
            ownership_nonce=self._token_hex(16),
        )
        try:
            result = self._executor.execute_activation_probe(spec)
        except DockerExecutionError as error:
            raise ActivationOutputError("Docker activation execution failed") from error
        if result.status != "completed":
            raise ActivationOutputError(f"activation execution did not complete: {result.status}")
        if result.returncode != 0:
            raise ActivationOutputError(f"activation execution returned {result.returncode}")
        if result.stderr:
            raise ActivationOutputError("activation execution emitted stderr")
        return build_activation_report(
            mutation,
            result.stdout,
            parent_executable_lines=parent_executable_lines,
            trusted_covered_lines=trusted_covered,
        )


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    digest: str
    size_bytes: int
    changed_paths: tuple[str, ...] = ()
    validation_json: str = ""


class OrganismSourceRepository:
    """Prepare immutable baseline/child snapshots through validated fresh exports."""

    def __init__(
        self,
        *,
        store: FilesystemArtifactStore,
        database: Database,
        scratch_root: Path,
        activation: ActivationProbe,
        solve_image_digest: str | None = None,
        validator: MutationValidator | None = None,
        exporter: BaselineOrganismExporter | None = None,
    ) -> None:
        self.store = store
        self.database = database
        self.scratch_root = scratch_root.expanduser().resolve(strict=False)
        self.activation = activation
        if (
            solve_image_digest is None
            or re.fullmatch(r"sha256:[0-9a-f]{64}", solve_image_digest) is None
        ):
            raise ValueError("solve image digest must be a pinned sha256 digest")
        self.solve_image_digest = solve_image_digest
        self.validator = validator or MutationValidator(DEFAULT_ORGANISM_POLICY)
        self.exporter = exporter or BaselineOrganismExporter()
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self.scratch_root.chmod(0o700)

    @classmethod
    def for_docker(
        cls,
        *,
        store: FilesystemArtifactStore,
        database: Database,
        scratch_root: Path,
        executor: LocalDockerExecutor,
        solve_image: str,
        limits: ResourceLimits,
        validator: MutationValidator | None = None,
        exporter: BaselineOrganismExporter | None = None,
    ) -> OrganismSourceRepository:
        """Compose the production source path with Docker activation by default."""

        selected_validator = validator or MutationValidator(DEFAULT_ORGANISM_POLICY)
        return cls(
            store=store,
            database=database,
            scratch_root=scratch_root,
            activation=DockerActivationProbe(
                executor=executor,
                solve_image=solve_image,
                limits=limits,
                prompt_paths=selected_validator.policy.prompt_paths,
            ),
            solve_image_digest=solve_image,
            validator=selected_validator,
            exporter=exporter,
        )

    def create_baseline(self) -> SourceSnapshot:
        with tempfile.TemporaryDirectory(
            prefix="baseline-",
            dir=self.scratch_root,
        ) as temporary:
            source = Path(temporary)
            self.exporter.export(source)
            artifact = self.store.put_tree(source)
        self._register(artifact)
        return SourceSnapshot(
            digest=artifact.digest,
            size_bytes=artifact.size_bytes,
        )

    def prepare_child(
        self,
        *,
        parent_digest: str,
        proposal: MutationProposal,
        expected_parent_id: int,
    ) -> SourceSnapshot:
        validated = self.validator.inspect(
            proposal,
            expected_parent_id=expected_parent_id,
        )
        with tempfile.TemporaryDirectory(
            prefix=f"mutation-{expected_parent_id}-",
            dir=self.scratch_root,
        ) as temporary:
            workspace = Path(temporary)
            parent = workspace / "parent"
            candidate = workspace / "candidate"
            self.store.materialize_tree(parent_digest, parent)
            self.store.materialize_tree(parent_digest, candidate)
            self.validator.apply(validated, candidate)
            try:
                knob = inspect_runtime_knob_mutation(
                    parent,
                    candidate,
                    changed_paths=validated.changed_paths,
                )
            except KnobMutationError as error:
                raise MutationRejected("malformed_source_tree", str(error)) from error
            try:
                report = self.activation.probe(
                    parent_root=parent,
                    candidate_root=candidate,
                    mutation=validated,
                )
            except ActivationOutputError as error:
                raise MutationRejected(
                    "activation_probe_failed",
                    str(error),
                ) from error
            self.validator.require_activation(validated, report)
            validation_json = _validation_json(
                validated,
                knob=knob,
                solve_image_digest=self.solve_image_digest,
            )
            artifact = self.store.put_tree(candidate)
        self._register(artifact)
        return SourceSnapshot(
            digest=artifact.digest,
            size_bytes=artifact.size_bytes,
            changed_paths=validated.changed_paths,
            validation_json=validation_json,
        )

    @contextmanager
    def parent_export(self, digest: str) -> Iterator[Path]:
        """Yield one disposable export; live Codex edits are never archived."""

        with tempfile.TemporaryDirectory(
            prefix="meta-parent-",
            dir=self.scratch_root,
        ) as temporary:
            destination = Path(temporary) / "organism"
            self.store.materialize_tree(digest, destination)
            yield destination

    def materialize(self, digest: str, destination: Path) -> None:
        self.store.materialize_tree(digest, destination)

    def _register(self, artifact: StoredArtifact) -> None:
        relative = artifact.path.resolve(strict=True).relative_to(
            self.store.root.resolve(strict=True)
        )
        self.database.register_artifact(
            digest=artifact.digest,
            kind="organism-source",
            size_bytes=artifact.size_bytes,
            relative_path=relative.as_posix(),
        )


def _validation_json(
    mutation: ValidatedMutation,
    *,
    knob: RuntimeKnobMutation | None,
    solve_image_digest: str,
) -> str:
    knob_document = (
        None
        if knob is None
        else KnobValidationEvidence(
            name="OrganismConfig.max_output_chars",
            new_value=knob.new_value,
            old_value=knob.old_value,
        )
    )
    evidence = ValidationEvidence(
        changed_paths=tuple(sorted(mutation.changed_paths)),
        diff_sha256=mutation.diff_sha256,
        knob=knob_document,
        policy_version=POLICY_VERSION,
        semantic_probe_ok=True,
        solve_image_digest=solve_image_digest,
    )
    return evidence.canonical_json()
