"""Transparent, fail-closed Docker CLI execution for untrusted organisms.

The module deliberately constructs argv tuples and delegates process creation to
an injected :class:`CommandRunner`.  It never invokes a shell and never gives a
candidate the Docker socket, repository metadata, trusted state, or host
networking.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
import selectors
import signal
import stat
import subprocess
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol, cast

from rsi.candidate_usage import CandidateUsagePort
from rsi.models import PricingSnapshot, ReasoningEffort, ResourceLimits

_RUN_ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,46}[a-z0-9])?$")
_DOCKER_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,62}$")
_IMAGE_RE = re.compile(r"^(?:[a-z0-9][a-z0-9._:/-]*@)?sha256:[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_OWNER_NONCE_RE = re.compile(r"^[0-9a-f]{32}$")
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_MIB = 1024 * 1024
_METADATA_TIMEOUT_SECONDS = 30.0
_METADATA_OUTPUT_LIMIT = _MIB
_MAX_STDIN_BYTES = _MIB
_GATEWAY_UPSTREAM = "https://api.openai.com/v1"
_GATEWAY_URL = "http://gateway:8080/query"
_SANITIZED_PATH = "/usr/local/bin:/usr/bin:/bin"
_DOCKER_CLIENT_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
_SAFE_INHERITED_PYTHON_ENVIRONMENT_KEYS = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "HOME",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONHASHSEED",
        "PYTHONNOUSERSITE",
        "PYTHON_VERSION",
        "PYTHON_SHA256",
        "PYTHON_PIP_VERSION",
        "PYTHON_SETUPTOOLS_VERSION",
        "PYTHON_GET_PIP_URL",
        "PYTHON_GET_PIP_SHA256",
        "GPG_KEY",
    }
)


class UnsafeDockerConfiguration(ValueError):
    """Raised before Docker is called when an execution plan is unsafe."""


class DockerExecutionError(RuntimeError):
    """Raised when Docker setup or inspection fails closed."""


@dataclass(frozen=True, slots=True)
class CommandOutcome:
    """Bounded result from one argv-only subprocess."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    wall_seconds: float
    timed_out: bool = False
    output_limited: bool = False


class CommandRunner(Protocol):
    """Minimal process boundary used by the executor and deterministic fakes."""

    def run(
        self,
        argv: tuple[str, ...],
        *,
        timeout_seconds: float | None = None,
        output_limit_bytes: int | None = None,
        env: Mapping[str, str] | None = None,
        input_data: bytes | None = None,
    ) -> CommandOutcome:
        """Execute an argv tuple without a shell and with optional hard limits."""


class SubprocessCommandRunner:
    """Run argv directly while enforcing a combined stdout/stderr byte ceiling."""

    def run(
        self,
        argv: tuple[str, ...],
        *,
        timeout_seconds: float | None = None,
        output_limit_bytes: int | None = None,
        env: Mapping[str, str] | None = None,
        input_data: bytes | None = None,
    ) -> CommandOutcome:
        _validate_argv(argv)
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if output_limit_bytes is not None and output_limit_bytes <= 0:
            raise ValueError("output_limit_bytes must be positive")
        if input_data is not None and len(input_data) > _MAX_STDIN_BYTES:
            raise ValueError("input_data exceeds the trusted stdin limit")

        child_environment = (
            {"LANG": "C", "LC_ALL": "C", "PATH": os.defpath} if env is None else dict(env)
        )
        for env_key, value in child_environment.items():
            if not _safe_environment_name(env_key) or "\x00" in value:
                raise ValueError("invalid subprocess environment")

        started = time.monotonic()
        process = subprocess.Popen(  # noqa: S603 - argv is validated and shell=False
            argv,
            stdin=subprocess.PIPE if input_data is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=child_environment,
            start_new_session=True,
        )
        if process.stdout is None or process.stderr is None:  # pragma: no cover
            _kill_process_group(process)
            raise RuntimeError("subprocess pipes were not created")
        if input_data is not None:
            if process.stdin is None:  # pragma: no cover
                _kill_process_group(process)
                raise RuntimeError("subprocess stdin pipe was not created")
            try:
                process.stdin.write(input_data)
                process.stdin.flush()
            except BrokenPipeError:
                pass
            finally:
                process.stdin.close()

        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        streams: dict[str, bytearray] = {"stdout": bytearray(), "stderr": bytearray()}
        captured_bytes = 0
        timed_out = False
        output_limited = False
        deadline = started + timeout_seconds if timeout_seconds is not None else None

        try:
            while selector.get_map():
                if deadline is not None and time.monotonic() >= deadline:
                    timed_out = True
                    _kill_process_group(process)
                    break
                select_timeout = 0.1
                if deadline is not None:
                    select_timeout = max(0.0, min(select_timeout, deadline - time.monotonic()))
                events = selector.select(select_timeout)
                if not events and process.poll() is not None:
                    # Pipes can still contain buffered data, so keep polling them.
                    continue
                for selector_key, _ in events:
                    chunk = os.read(selector_key.fd, 65_536)
                    if not chunk:
                        selector.unregister(selector_key.fileobj)
                        continue
                    allowed = len(chunk)
                    if output_limit_bytes is not None:
                        allowed = min(allowed, max(0, output_limit_bytes - captured_bytes))
                    if allowed:
                        stream_name = cast(str, selector_key.data)
                        streams[stream_name].extend(chunk[:allowed])
                        captured_bytes += allowed
                    if output_limit_bytes is not None and allowed < len(chunk):
                        output_limited = True
                        _kill_process_group(process)
                        break
                if output_limited:
                    break
        finally:
            selector.close()

        if process.poll() is None:
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                _kill_process_group(process)
        returncode = process.wait()
        return CommandOutcome(
            argv=argv,
            returncode=returncode,
            stdout=streams["stdout"].decode("utf-8", errors="replace"),
            stderr=streams["stderr"].decode("utf-8", errors="replace"),
            wall_seconds=time.monotonic() - started,
            timed_out=timed_out,
            output_limited=output_limited,
        )


@dataclass(frozen=True, slots=True)
class DockerExecutorConfig:
    """Fixed trusted Docker policy; unsafe variants are rejected."""

    egress_network: str
    protected_roots: tuple[Path, ...]
    docker_binary: str = "docker"
    docker_context: str = "orbstack"
    docker_config_dir: Path = field(default_factory=lambda: Path.home() / ".docker")
    platform: str = "linux/arm64"
    nonroot_user: str = "65532:65532"

    def __post_init__(self) -> None:
        if self.docker_binary != "docker":
            raise UnsafeDockerConfiguration("docker_binary must be exactly 'docker'")
        if self.docker_context != "orbstack":
            raise UnsafeDockerConfiguration("docker_context must be exactly 'orbstack'")
        if not self.docker_config_dir.is_absolute():
            raise UnsafeDockerConfiguration("docker_config_dir must be absolute")
        if any(character in str(self.docker_config_dir) for character in "\x00\r\n"):
            raise UnsafeDockerConfiguration("docker_config_dir is unsafe")
        if self.platform != "linux/arm64":
            raise UnsafeDockerConfiguration("platform must be exactly linux/arm64")
        if self.nonroot_user != "65532:65532":
            raise UnsafeDockerConfiguration("nonroot user must be exactly 65532:65532")
        if not _DOCKER_NAME_RE.fullmatch(self.egress_network):
            raise UnsafeDockerConfiguration("egress_network is unsafe")
        if self.egress_network in {"host", "none", "bridge"}:
            raise UnsafeDockerConfiguration("egress_network must be a dedicated bridge")
        if not self.protected_roots:
            raise UnsafeDockerConfiguration("protected_roots must not be empty")
        for root in self.protected_roots:
            if not root.is_absolute():
                raise UnsafeDockerConfiguration("protected_roots must be absolute")

    @property
    def normalized_protected_roots(self) -> tuple[Path, ...]:
        return tuple(root.resolve(strict=False) for root in self.protected_roots)

    @property
    def docker_environment(self) -> dict[str, str]:
        return {
            "DOCKER_CONFIG": str(self.docker_config_dir.resolve(strict=False)),
            "LANG": "C",
            "LC_ALL": "C",
            "PATH": _DOCKER_CLIENT_PATH,
        }

    @property
    def docker_prefix(self) -> tuple[str, ...]:
        return (self.docker_binary, "--context", self.docker_context)


@dataclass(frozen=True, slots=True)
class CandidateRunSpec:
    """Inputs needed to construct one isolated candidate solve."""

    run_id: str
    solve_image: str
    gateway_image: str
    organism_dir: Path
    task_dir: Path
    run_token: str
    model: str
    reasoning_effort: ReasoningEffort
    limits: ResourceLimits
    manifest_hash: str
    lease_expires_at: datetime
    solve_subnet: str
    candidate_ip: str
    ownership_nonce: str
    max_usd: Decimal
    pricing: PricingSnapshot


@dataclass(frozen=True, slots=True)
class ScoreRunSpec:
    """Inputs needed to run trusted black-box scoring without a network."""

    run_id: str
    score_image: str
    clean_checkout: Path
    limits: ResourceLimits
    case_input: bytes
    ownership_nonce: str


@dataclass(frozen=True, slots=True)
class ActivationProbeSpec:
    """Inputs for one offline import, script, prompt, and coverage probe."""

    run_id: str
    solve_image: str
    organism_dir: Path
    limits: ResourceLimits
    prompt_paths: tuple[str, ...]
    ownership_nonce: str


@dataclass(frozen=True, slots=True)
class MountExpectation:
    type: Literal["bind"]
    source: Path
    destination: str
    read_write: bool


@dataclass(frozen=True, slots=True)
class ContainerExpectation:
    """Exact immutable properties verified from ``docker inspect``."""

    name: str
    run_id: str
    ownership_nonce: str
    role: Literal["gateway", "solve", "score", "probe"]
    image: str
    user: str
    environment: tuple[str, ...]
    command: tuple[str, ...]
    workdir: str
    networks: frozenset[str]
    primary_network: str
    mounts: tuple[MountExpectation, ...]
    pids: int
    nano_cpus: int
    memory_bytes: int
    shm_bytes: int
    ulimits: tuple[tuple[str, int, int], ...]
    tmpfs: tuple[tuple[str, str], ...]
    open_stdin: bool
    network_ip: str | None


@dataclass(frozen=True, slots=True)
class CandidatePlan:
    """Every Docker argv used for a solve, exposed for audit and tests."""

    create_network: tuple[str, ...]
    inspect_network: tuple[str, ...]
    inspect_egress: tuple[str, ...]
    create_gateway: tuple[str, ...]
    connect_gateway: tuple[str, ...]
    inspect_gateway: tuple[str, ...]
    start_gateway: tuple[str, ...]
    load_gateway_secret: tuple[str, ...]
    create_candidate: tuple[str, ...]
    inspect_candidate: tuple[str, ...]
    start_candidate: tuple[str, ...]
    export_gateway_usage: tuple[str, ...]
    remove_candidate: tuple[str, ...]
    remove_gateway: tuple[str, ...]
    remove_network: tuple[str, ...]
    gateway_expectation: ContainerExpectation
    candidate_expectation: ContainerExpectation


@dataclass(frozen=True, slots=True)
class ScorePlan:
    """Every Docker argv used for scoring, exposed for audit and tests."""

    create_scorer: tuple[str, ...]
    inspect_scorer: tuple[str, ...]
    start_scorer: tuple[str, ...]
    remove_scorer: tuple[str, ...]
    scorer_expectation: ContainerExpectation
    case_input: bytes


@dataclass(frozen=True, slots=True)
class ActivationProbePlan:
    """Every Docker argv used for one network-disabled activation probe."""

    create_probe: tuple[str, ...]
    inspect_probe: tuple[str, ...]
    start_probe: tuple[str, ...]
    remove_probe: tuple[str, ...]
    probe_expectation: ContainerExpectation


ExecutionStatus = Literal["completed", "failed", "timed_out", "output_limited"]


@dataclass(frozen=True, slots=True)
class DockerExecutionResult:
    """Bounded observable result; container files remain untrusted."""

    status: ExecutionStatus
    returncode: int
    stdout: str
    stderr: str
    wall_seconds: float
    timed_out: bool
    output_limited: bool
    cleanup_errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CapabilityReport:
    """Read-only Docker capability result suitable for ``rsi doctor``."""

    usable: bool
    failures: tuple[str, ...]
    docker_context: str | None
    docker_endpoint: str | None
    server_api_version: str | None
    server_os: str | None
    server_architecture: str | None
    cgroup_version: str | None
    seccomp_enabled: bool
    image_os: str | None
    image_architecture: str | None
    image_digest_verified: bool


ProbeExpectation = Literal[
    "inaccessible",
    "network_blocked",
    "pids_limited",
    "output_limited",
    "timed_out",
]


@dataclass(frozen=True, slots=True)
class AdversarialProbe:
    """An argv-only command for opt-in container containment testing."""

    name: str
    argv: tuple[str, ...]
    expectation: ProbeExpectation


class LocalDockerExecutor:
    """Build and execute transparent Docker CLI plans serially."""

    def __init__(self, *, runner: CommandRunner, config: DockerExecutorConfig) -> None:
        self._runner = runner
        self._config = config

    def plan_candidate(self, spec: CandidateRunSpec) -> CandidatePlan:
        """Validate inputs and construct the complete solve plan."""

        _validate_run_id(spec.run_id)
        _validate_image(spec.solve_image)
        _validate_image(spec.gateway_image)
        _validate_token(spec.run_token)
        _validate_model(spec.model)
        _validate_sha256(spec.manifest_hash, label="manifest_hash")
        _validate_ownership_nonce(spec.ownership_nonce)
        solve_subnet, candidate_ip = _validate_solve_network(
            subnet=spec.solve_subnet,
            candidate_ip=spec.candidate_ip,
        )
        lease_expiry = _canonical_lease_expiry(spec.lease_expires_at)
        _validate_gateway_budget(
            model=spec.model,
            max_usd=spec.max_usd,
            pricing=spec.pricing,
        )
        organism_dir = _validate_source_tree(
            spec.organism_dir,
            label="organism_dir",
            protected_roots=self._config.normalized_protected_roots,
        )
        task_dir = _validate_source_tree(
            spec.task_dir,
            label="task_dir",
            protected_roots=self._config.normalized_protected_roots,
        )
        network = f"rsi-solve-{spec.run_id}"
        if network == self._config.egress_network:
            raise UnsafeDockerConfiguration("per-run network collides with egress_network")
        gateway_name = f"rsi-{spec.run_id}-gateway"
        candidate_name = f"rsi-{spec.run_id}-solve"
        per_call_output_tokens = max(
            1,
            spec.limits.model_output_tokens // spec.limits.model_calls,
        )

        gateway_environment = (
            "HOME=/tmp/home",
            "LANG=C.UTF-8",
            f"PATH={_SANITIZED_PATH}",
            "PYTHONHASHSEED=0",
            "RSI_CREDENTIAL_SOCKET=/run/rsi/gateway.sock",
            f"RSI_CALL_OUTPUT_TOKENS={per_call_output_tokens}",
            f"RSI_LEASE_EXPIRES_AT={lease_expiry}",
            f"RSI_LEASE_SOURCE_IP={candidate_ip}",
            f"RSI_MANIFEST_HASH={spec.manifest_hash}",
            f"RSI_MAX_CALLS={spec.limits.model_calls}",
            f"RSI_MAX_OUTPUT_TOKENS={spec.limits.model_output_tokens}",
            f"RSI_MODEL={spec.model}",
            f"RSI_REASONING_EFFORT={spec.reasoning_effort}",
            f"RSI_RUN_ID={spec.run_id}",
            f"RSI_RUN_TOKEN={spec.run_token}",
            f"RSI_UPSTREAM_BASE_URL={_GATEWAY_UPSTREAM}",
        )
        candidate_environment = (
            "HOME=/tmp/home",
            "LANG=C.UTF-8",
            f"PATH={_SANITIZED_PATH}",
            "PYTHONHASHSEED=0",
            f"RSI_CALL_OUTPUT_TOKENS={per_call_output_tokens}",
            f"RSI_GATEWAY_URL={_GATEWAY_URL}",
            f"RSI_RUN_ID={spec.run_id}",
            f"RSI_RUN_TOKEN={spec.run_token}",
        )
        gateway_command = ("/usr/local/bin/python3.12", "-I", "-m", "rsi_gateway")
        candidate_command = (
            "/usr/local/bin/rsi-solve",
            "--task-source",
            "/input",
            "--workspace",
            "/workspace",
            "--organism",
            "/opt/organism/agent.py",
            "--patch-stdout",
        )
        gateway_tmpfs = (
            *_tmpfs_for(spec.limits, workspace=False),
            (
                "/run/rsi",
                "rw,noexec,nosuid,nodev,size=1m,mode=0700,uid=65532,gid=65532",
            ),
        )
        candidate_tmpfs = _tmpfs_for(spec.limits, workspace=True)
        organism_mount = MountExpectation(
            type="bind",
            source=organism_dir,
            destination="/opt/organism",
            read_write=False,
        )
        task_mount = MountExpectation(
            type="bind",
            source=task_dir,
            destination="/input",
            read_write=False,
        )
        gateway_expectation = _expectation(
            name=gateway_name,
            run_id=spec.run_id,
            role="gateway",
            image=spec.gateway_image,
            environment=gateway_environment,
            command=gateway_command,
            workdir="/srv/gateway",
            networks=frozenset({network, self._config.egress_network}),
            primary_network=network,
            mounts=(),
            limits=spec.limits,
            tmpfs=gateway_tmpfs,
            user=self._config.nonroot_user,
            open_stdin=False,
            ownership_nonce=spec.ownership_nonce,
            network_ip=None,
        )
        candidate_expectation = _expectation(
            name=candidate_name,
            run_id=spec.run_id,
            role="solve",
            image=spec.solve_image,
            environment=candidate_environment,
            command=candidate_command,
            workdir="/workspace",
            networks=frozenset({network}),
            primary_network=network,
            mounts=(organism_mount, task_mount),
            limits=spec.limits,
            tmpfs=candidate_tmpfs,
            user=self._config.nonroot_user,
            open_stdin=False,
            ownership_nonce=spec.ownership_nonce,
            network_ip=candidate_ip,
        )
        docker = self._config.docker_prefix
        create_network = (
            *docker,
            "network",
            "create",
            "--driver",
            "bridge",
            "--internal",
            "--subnet",
            solve_subnet,
            "--label",
            "rsi.managed=true",
            "--label",
            f"rsi.run={spec.run_id}",
            "--label",
            f"rsi.owner={spec.ownership_nonce}",
            "--label",
            "rsi.role=network",
            network,
        )
        return CandidatePlan(
            create_network=create_network,
            inspect_network=(*docker, "network", "inspect", network),
            inspect_egress=(
                *docker,
                "network",
                "inspect",
                self._config.egress_network,
            ),
            create_gateway=_create_container_argv(
                docker_prefix=docker,
                platform=self._config.platform,
                expectation=gateway_expectation,
                network_alias="gateway",
            ),
            connect_gateway=(
                *docker,
                "network",
                "connect",
                self._config.egress_network,
                gateway_name,
            ),
            inspect_gateway=(*docker, "inspect", gateway_name),
            start_gateway=(*docker, "start", gateway_name),
            load_gateway_secret=(
                *docker,
                "exec",
                "--interactive",
                gateway_name,
                "/usr/local/bin/rsi-load-secret",
                "--socket",
                "/run/rsi/gateway.sock",
            ),
            create_candidate=_create_container_argv(
                docker_prefix=docker,
                platform=self._config.platform,
                expectation=candidate_expectation,
            ),
            inspect_candidate=(*docker, "inspect", candidate_name),
            start_candidate=(*docker, "start", "--attach", candidate_name),
            export_gateway_usage=(
                *docker,
                "exec",
                gateway_name,
                "/usr/local/bin/rsi-export-usage",
                "--socket",
                "/run/rsi/usage.sock",
            ),
            remove_candidate=(
                *docker,
                "rm",
                "--force",
                "--volumes",
                candidate_name,
            ),
            remove_gateway=(
                *docker,
                "rm",
                "--force",
                "--volumes",
                gateway_name,
            ),
            remove_network=(*docker, "network", "rm", network),
            gateway_expectation=gateway_expectation,
            candidate_expectation=candidate_expectation,
        )

    def plan_score(self, spec: ScoreRunSpec) -> ScorePlan:
        """Validate inputs and construct an offline scorer plan."""

        _validate_run_id(spec.run_id)
        _validate_image(spec.score_image)
        _validate_ownership_nonce(spec.ownership_nonce)
        checkout = _validate_source_tree(
            spec.clean_checkout,
            label="clean_checkout",
            protected_roots=self._config.normalized_protected_roots,
        )
        case_input = _normalize_case_input(spec.case_input)
        scorer_name = f"rsi-{spec.run_id}-score"
        environment = (
            "HOME=/tmp/home",
            "LANG=C.UTF-8",
            f"PATH={_SANITIZED_PATH}",
            "PYTHONHASHSEED=0",
            f"RSI_RUN_ID={spec.run_id}",
        )
        command = (
            "/usr/local/bin/rsi-score",
            "--input",
            "/input",
            "--workspace",
            "/workspace",
            "--result-stdout",
        )
        checkout_mount = MountExpectation(
            type="bind",
            source=checkout,
            destination="/input",
            read_write=False,
        )
        expectation = _expectation(
            name=scorer_name,
            run_id=spec.run_id,
            role="score",
            image=spec.score_image,
            environment=environment,
            command=command,
            workdir="/workspace",
            networks=frozenset({"none"}),
            primary_network="none",
            mounts=(checkout_mount,),
            limits=spec.limits,
            tmpfs=_tmpfs_for(spec.limits, workspace=True),
            user=self._config.nonroot_user,
            open_stdin=True,
            ownership_nonce=spec.ownership_nonce,
            network_ip=None,
        )
        docker = self._config.docker_prefix
        return ScorePlan(
            create_scorer=_create_container_argv(
                docker_prefix=docker,
                platform=self._config.platform,
                expectation=expectation,
            ),
            inspect_scorer=(*docker, "inspect", scorer_name),
            start_scorer=(
                *docker,
                "start",
                "--attach",
                "--interactive",
                scorer_name,
            ),
            remove_scorer=(
                *docker,
                "rm",
                "--force",
                "--volumes",
                scorer_name,
            ),
            scorer_expectation=expectation,
            case_input=case_input,
        )

    def plan_activation_probe(
        self,
        spec: ActivationProbeSpec,
    ) -> ActivationProbePlan:
        """Construct one exact, offline activation-probe container plan."""

        _validate_run_id(spec.run_id)
        _validate_image(spec.solve_image)
        _validate_ownership_nonce(spec.ownership_nonce)
        organism_dir = _validate_source_tree(
            spec.organism_dir,
            label="organism_dir",
            protected_roots=self._config.normalized_protected_roots,
        )
        prompt_paths = _validate_probe_prompt_paths(
            organism_dir,
            spec.prompt_paths,
        )
        probe_name = f"rsi-{spec.run_id}-probe"
        environment = (
            "HOME=/tmp/home",
            "LANG=C.UTF-8",
            f"PATH={_SANITIZED_PATH}",
            "PYTHONDONTWRITEBYTECODE=1",
            "PYTHONHASHSEED=0",
            "PYTHONNOUSERSITE=1",
            f"RSI_RUN_ID={spec.run_id}",
        )
        command_parts = [
            "/usr/local/bin/python3.12",
            "-I",
            "-m",
            "rsi.container_probe",
            "--organism",
            "/opt/organism/agent.py",
        ]
        for path in prompt_paths:
            command_parts.extend(("--prompt-path", path))
        organism_mount = MountExpectation(
            type="bind",
            source=organism_dir,
            destination="/opt/organism",
            read_write=False,
        )
        expectation = _expectation(
            name=probe_name,
            run_id=spec.run_id,
            role="probe",
            image=spec.solve_image,
            environment=environment,
            command=tuple(command_parts),
            workdir="/tmp",
            networks=frozenset({"none"}),
            primary_network="none",
            mounts=(organism_mount,),
            limits=spec.limits,
            tmpfs=_tmpfs_for(spec.limits, workspace=False),
            user=self._config.nonroot_user,
            open_stdin=False,
            ownership_nonce=spec.ownership_nonce,
            network_ip=None,
        )
        docker = self._config.docker_prefix
        return ActivationProbePlan(
            create_probe=_create_container_argv(
                docker_prefix=docker,
                platform=self._config.platform,
                expectation=expectation,
            ),
            inspect_probe=(*docker, "inspect", probe_name),
            start_probe=(*docker, "start", "--attach", probe_name),
            remove_probe=(
                *docker,
                "rm",
                "--force",
                "--volumes",
                probe_name,
            ),
            probe_expectation=expectation,
        )

    def execute_candidate(
        self,
        spec: CandidateRunSpec,
        *,
        openai_api_key: str,
        usage_accounting: CandidateUsagePort,
    ) -> DockerExecutionResult:
        """Execute a candidate only after exact network/container inspection."""

        if not openai_api_key or any(character in openai_api_key for character in "\x00\r\n"):
            raise UnsafeDockerConfiguration("openai_api_key is invalid")
        plan = self.plan_candidate(spec)
        usage_attestation_key = _usage_attestation_key(
            api_key=openai_api_key,
            manifest_hash=spec.manifest_hash,
            run_id=spec.run_id,
        )
        cleanup_errors: list[str] = []
        outcome: CommandOutcome | None = None
        network_created = False
        gateway_created = False
        candidate_created = False
        try:
            try:
                self._checked(plan.create_network, context="create internal network")
            except DockerExecutionError:
                network_created = self._network_is_owned(
                    plan.inspect_network,
                    name=plan.inspect_network[-1],
                    run_id=spec.run_id,
                    ownership_nonce=spec.ownership_nonce,
                )
                raise
            network_created = True
            network_payload = self._checked_json(plan.inspect_network, context="network inspection")
            _verify_network(
                network_payload,
                expected_name=plan.inspect_network[-1],
                expected_internal=True,
                expected_run_id=spec.run_id,
                expected_owner=spec.ownership_nonce,
                expected_subnet=spec.solve_subnet,
            )
            egress_payload = self._checked_json(
                plan.inspect_egress, context="egress network inspection"
            )
            _verify_network(
                egress_payload,
                expected_name=plan.inspect_egress[-1],
                expected_internal=False,
                expected_run_id=None,
                expected_owner=None,
                expected_subnet=None,
            )
            try:
                self._checked(plan.create_gateway, context="create gateway")
            except DockerExecutionError:
                gateway_created = self._container_is_owned(
                    plan.inspect_gateway,
                    plan.gateway_expectation,
                )
                raise
            gateway_created = True
            self._checked(plan.connect_gateway, context="connect gateway egress")
            gateway_payload = self._checked_json(plan.inspect_gateway, context="gateway inspection")
            _verify_container(gateway_payload, plan.gateway_expectation)
            self._checked(plan.start_gateway, context="start gateway")
            self._checked(
                plan.load_gateway_secret,
                context="load ephemeral gateway credential",
                input_data=_gateway_credential_bundle(
                    api_key=openai_api_key,
                    max_usd=spec.max_usd,
                    pricing=spec.pricing,
                    usage_attestation_key=usage_attestation_key,
                ),
                redact_stderr=True,
            )
            try:
                self._checked(plan.create_candidate, context="create candidate")
            except DockerExecutionError:
                candidate_created = self._container_is_owned(
                    plan.inspect_candidate,
                    plan.candidate_expectation,
                )
                raise
            candidate_created = True
            candidate_payload = self._checked_json(
                plan.inspect_candidate, context="candidate inspection"
            )
            _verify_container(candidate_payload, plan.candidate_expectation)
            reservation_call_id = usage_accounting.reserve_run(
                manifest_hash=spec.manifest_hash,
                run_id=spec.run_id,
                model=spec.model,
                max_calls=spec.limits.model_calls,
                max_output_tokens=spec.limits.model_output_tokens,
            )
            try:
                usage_accounting.mark_run_inflight(
                    reservation_call_id=reservation_call_id,
                )
                outcome = self._runner.run(
                    plan.start_candidate,
                    timeout_seconds=float(spec.limits.wall_seconds),
                    output_limit_bytes=spec.limits.output_bytes,
                    env=self._config.docker_environment,
                )
                _verify_runner_argv(outcome, plan.start_candidate)
                if outcome.timed_out or outcome.output_limited:
                    usage_accounting.mark_run_uncertain(
                        reservation_call_id=reservation_call_id,
                    )
                else:
                    self._require_owned_terminal_container(
                        plan.inspect_candidate,
                        plan.candidate_expectation,
                    )
                    usage_export = self._checked(
                        plan.export_gateway_usage,
                        context="export gateway usage",
                    )
                    usage_accounting.reconcile_export(
                        reservation_call_id=reservation_call_id,
                        report=usage_export.stdout,
                        attestation_key=usage_attestation_key,
                        max_calls=spec.limits.model_calls,
                        max_output_tokens=spec.limits.model_output_tokens,
                    )
            except Exception:
                usage_accounting.mark_run_uncertain(reservation_call_id=reservation_call_id)
                raise
        finally:
            if candidate_created:
                cleanup_errors.extend(
                    self._cleanup_owned_container(
                        remove_argv=plan.remove_candidate,
                        inspect_argv=plan.inspect_candidate,
                        expected=plan.candidate_expectation,
                        label="candidate",
                    )
                )
            if gateway_created:
                cleanup_errors.extend(
                    self._cleanup_owned_container(
                        remove_argv=plan.remove_gateway,
                        inspect_argv=plan.inspect_gateway,
                        expected=plan.gateway_expectation,
                        label="gateway",
                    )
                )
            if network_created:
                cleanup_errors.extend(
                    self._cleanup_owned_network(
                        remove_argv=plan.remove_network,
                        inspect_argv=plan.inspect_network,
                        name=plan.inspect_network[-1],
                        run_id=spec.run_id,
                        ownership_nonce=spec.ownership_nonce,
                        label="solve network",
                    )
                )
            if cleanup_errors:
                raise DockerExecutionError("cleanup failed: " + "; ".join(cleanup_errors))
        if outcome is None:  # pragma: no cover - exceptions propagate through finally
            raise DockerExecutionError("candidate did not produce an execution outcome")
        return _execution_result(outcome, cleanup_errors)

    def execute_score(self, spec: ScoreRunSpec) -> DockerExecutionResult:
        """Run black-box scoring with networking disabled."""

        plan = self.plan_score(spec)
        cleanup_errors: list[str] = []
        outcome: CommandOutcome | None = None
        scorer_created = False
        try:
            try:
                self._checked(plan.create_scorer, context="create scorer")
            except DockerExecutionError:
                scorer_created = self._container_is_owned(
                    plan.inspect_scorer,
                    plan.scorer_expectation,
                )
                raise
            scorer_created = True
            scorer_payload = self._checked_json(plan.inspect_scorer, context="scorer inspection")
            _verify_container(scorer_payload, plan.scorer_expectation)
            outcome = self._runner.run(
                plan.start_scorer,
                timeout_seconds=float(spec.limits.wall_seconds),
                output_limit_bytes=spec.limits.output_bytes,
                env=self._config.docker_environment,
                input_data=plan.case_input,
            )
            _verify_runner_argv(outcome, plan.start_scorer)
        finally:
            if scorer_created:
                cleanup_errors.extend(
                    self._cleanup_owned_container(
                        remove_argv=plan.remove_scorer,
                        inspect_argv=plan.inspect_scorer,
                        expected=plan.scorer_expectation,
                        label="scorer",
                    )
                )
            if cleanup_errors:
                raise DockerExecutionError("cleanup failed: " + "; ".join(cleanup_errors))
        if outcome is None:  # pragma: no cover - exceptions propagate through finally
            raise DockerExecutionError("scorer did not produce an execution outcome")
        return _execution_result(outcome, cleanup_errors)

    def execute_activation_probe(
        self,
        spec: ActivationProbeSpec,
    ) -> DockerExecutionResult:
        """Run an organism activation probe without networking or host fallback."""

        plan = self.plan_activation_probe(spec)
        cleanup_errors: list[str] = []
        outcome: CommandOutcome | None = None
        probe_created = False
        try:
            try:
                self._checked(plan.create_probe, context="create activation probe")
            except DockerExecutionError:
                probe_created = self._container_is_owned(
                    plan.inspect_probe,
                    plan.probe_expectation,
                )
                raise
            probe_created = True
            probe_payload = self._checked_json(
                plan.inspect_probe,
                context="activation probe inspection",
            )
            _verify_container(probe_payload, plan.probe_expectation)
            outcome = self._runner.run(
                plan.start_probe,
                timeout_seconds=float(spec.limits.wall_seconds),
                output_limit_bytes=spec.limits.output_bytes,
                env=self._config.docker_environment,
            )
            _verify_runner_argv(outcome, plan.start_probe)
        finally:
            if probe_created:
                cleanup_errors.extend(
                    self._cleanup_owned_container(
                        remove_argv=plan.remove_probe,
                        inspect_argv=plan.inspect_probe,
                        expected=plan.probe_expectation,
                        label="activation probe",
                    )
                )
            if cleanup_errors:
                raise DockerExecutionError("cleanup failed: " + "; ".join(cleanup_errors))
        if outcome is None:  # pragma: no cover - exceptions propagate through finally
            raise DockerExecutionError("activation probe did not produce an outcome")
        return _execution_result(outcome, cleanup_errors)

    def probe_capabilities(self, image: str) -> CapabilityReport:
        """Perform read-only daemon/image checks; never starts a container."""

        commands = capability_probe_argv(
            image,
            docker_context=self._config.docker_context,
        )
        failures: list[str] = []
        values: list[object | None] = []
        for command in commands:
            try:
                values.append(self._checked_json(command, context="Docker capability probe"))
            except DockerExecutionError as error:
                failures.append(str(error))
                values.append(None)

        server_os: str | None = None
        server_arch: str | None = None
        docker_context: str | None = None
        docker_endpoint: str | None = None
        server_api_version: str | None = None
        cgroup_version: str | None = None
        seccomp_enabled = False
        image_digest_verified = False
        image_os: str | None = None
        image_arch: str | None = None
        context = values[0]
        if isinstance(context, list) and len(context) == 1 and isinstance(context[0], dict):
            context_item = context[0]
            docker_context = _optional_string(context_item.get("Name"))
            endpoints = context_item.get("Endpoints")
            if isinstance(endpoints, dict):
                docker_endpoint_value = endpoints.get("docker")
                if isinstance(docker_endpoint_value, dict):
                    docker_endpoint = _optional_string(docker_endpoint_value.get("Host"))
                    if docker_endpoint_value.get("SkipTLSVerify") is not False:
                        failures.append("Docker context must not skip endpoint verification")
        if docker_context != self._config.docker_context:
            failures.append("Docker context inspection did not resolve the requested context")
        if not _is_local_unix_endpoint(docker_endpoint):
            failures.append("Docker context must use a local Unix socket")
        version = values[1]
        if isinstance(version, dict):
            server_api_version = _optional_string(version.get("ApiVersion"))
            server_os = _optional_string(version.get("Os"))
            server_arch = _optional_string(version.get("Arch"))
        if not _api_version_at_least(server_api_version, minimum=(1, 41)):
            failures.append("Docker server API version must be at least 1.41")
        info = values[2]
        if isinstance(info, dict):
            server_os = server_os or _optional_string(info.get("OSType"))
            server_arch = server_arch or _optional_string(info.get("Architecture"))
            cgroup_version = _optional_string(info.get("CgroupVersion"))
            seccomp_enabled = _has_builtin_seccomp(info.get("SecurityOptions"))
            if info.get("MemoryLimit") is not True:
                failures.append("Docker memory limits are unavailable")
            if info.get("PidsLimit") is not True:
                failures.append("Docker PID limits are unavailable")
        if cgroup_version != "2":
            failures.append("Docker must provide cgroup v2")
        if not seccomp_enabled:
            failures.append("Docker must provide the builtin seccomp profile")
        inspected_image = values[3]
        if isinstance(inspected_image, list) and len(inspected_image) == 1:
            item = inspected_image[0]
            if isinstance(item, dict):
                image_os = _optional_string(item.get("Os"))
                image_arch = _optional_string(item.get("Architecture"))
                image_digest_verified = _image_inspect_matches_reference(item, image)
        if not image_digest_verified:
            failures.append("image inspection did not verify the requested digest")
        if server_os != "linux":
            failures.append("Docker server OS must be linux")
        if server_arch not in {"arm64", "aarch64"}:
            failures.append("Docker server architecture must be arm64")
        if image_os != "linux":
            failures.append("solve image OS must be linux")
        if image_arch not in {"arm64", "aarch64"}:
            failures.append("solve image architecture must be arm64")
        return CapabilityReport(
            usable=not failures,
            failures=tuple(failures),
            docker_context=docker_context,
            docker_endpoint=docker_endpoint,
            server_api_version=server_api_version,
            server_os=server_os,
            server_architecture=server_arch,
            cgroup_version=cgroup_version,
            seccomp_enabled=seccomp_enabled,
            image_os=image_os,
            image_architecture=image_arch,
            image_digest_verified=image_digest_verified,
        )

    def _checked(
        self,
        argv: tuple[str, ...],
        *,
        context: str,
        input_data: bytes | None = None,
        redact_stderr: bool = False,
    ) -> CommandOutcome:
        outcome = self._runner.run(
            argv,
            timeout_seconds=_METADATA_TIMEOUT_SECONDS,
            output_limit_bytes=_METADATA_OUTPUT_LIMIT,
            env=self._config.docker_environment,
            input_data=input_data,
        )
        _verify_runner_argv(outcome, argv)
        if outcome.timed_out:
            raise DockerExecutionError(f"{context} timed out")
        if outcome.output_limited:
            raise DockerExecutionError(f"{context} exceeded its output limit")
        if outcome.returncode != 0:
            message = f"{context} failed ({outcome.returncode})"
            if not redact_stderr:
                message = f"{message}: {outcome.stderr.strip()[:512]}"
            raise DockerExecutionError(message)
        return outcome

    def _checked_json(self, argv: tuple[str, ...], *, context: str) -> object:
        outcome = self._checked(argv, context=context)
        try:
            return json.loads(outcome.stdout)
        except json.JSONDecodeError as error:
            raise DockerExecutionError(f"{context} returned malformed JSON") from error

    def _network_is_owned(
        self,
        inspect_argv: tuple[str, ...],
        *,
        name: str,
        run_id: str,
        ownership_nonce: str,
    ) -> bool:
        payload = self._inspect_if_present(
            inspect_argv,
            context="reconcile network ownership",
        )
        if payload is None:
            return False
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
            raise DockerExecutionError("network ownership inspection had an unexpected shape")
        network = payload[0]
        expected_labels = {
            "rsi.managed": "true",
            "rsi.owner": ownership_nonce,
            "rsi.role": "network",
            "rsi.run": run_id,
        }
        return network.get("Name") == name and network.get("Labels") == expected_labels

    def _container_is_owned(
        self,
        inspect_argv: tuple[str, ...],
        expected: ContainerExpectation,
    ) -> bool:
        payload = self._inspect_if_present(
            inspect_argv,
            context=f"reconcile {expected.role} ownership",
        )
        if payload is None:
            return False
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
            raise DockerExecutionError(
                f"{expected.role} ownership inspection had an unexpected shape"
            )
        container = payload[0]
        config = container.get("Config")
        if not isinstance(config, dict):
            raise DockerExecutionError(f"{expected.role} ownership inspection is missing Config")
        expected_labels = {
            "rsi.managed": "true",
            "rsi.owner": expected.ownership_nonce,
            "rsi.role": expected.role,
            "rsi.run": expected.run_id,
        }
        return (
            container.get("Name") == f"/{expected.name}" and config.get("Labels") == expected_labels
        )

    def _require_owned_terminal_container(
        self,
        inspect_argv: tuple[str, ...],
        expected: ContainerExpectation,
    ) -> None:
        payload = self._inspect_if_present(
            inspect_argv,
            context=f"verify terminal {expected.role}",
        )
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
            raise DockerExecutionError(
                f"terminal {expected.role} inspection had an unexpected shape"
            )
        container = payload[0]
        config = container.get("Config")
        state = container.get("State")
        expected_labels = {
            "rsi.managed": "true",
            "rsi.owner": expected.ownership_nonce,
            "rsi.role": expected.role,
            "rsi.run": expected.run_id,
        }
        if (
            container.get("Name") != f"/{expected.name}"
            or not isinstance(config, dict)
            or config.get("Labels") != expected_labels
        ):
            raise DockerExecutionError(f"terminal {expected.role} ownership verification failed")
        if (
            not isinstance(state, dict)
            or state.get("Running") is not False
            or state.get("Paused") is not False
            or state.get("Restarting") is not False
            or state.get("Status") not in {"exited", "dead"}
        ):
            raise DockerExecutionError(
                f"{expected.role} container was not terminal before usage export"
            )

    def _inspect_if_present(
        self,
        argv: tuple[str, ...],
        *,
        context: str,
    ) -> object | None:
        outcome = self._runner.run(
            argv,
            timeout_seconds=_METADATA_TIMEOUT_SECONDS,
            output_limit_bytes=_METADATA_OUTPUT_LIMIT,
            env=self._config.docker_environment,
        )
        _verify_runner_argv(outcome, argv)
        if outcome.timed_out or outcome.output_limited:
            raise DockerExecutionError(f"{context} could not be completed safely")
        if outcome.returncode != 0:
            if _is_missing_docker_object(outcome.stderr):
                return None
            raise DockerExecutionError(f"{context} failed ({outcome.returncode})")
        try:
            parsed: object = json.loads(outcome.stdout)
        except json.JSONDecodeError as error:
            raise DockerExecutionError(f"{context} returned malformed JSON") from error
        return parsed

    def _cleanup_owned_container(
        self,
        *,
        remove_argv: tuple[str, ...],
        inspect_argv: tuple[str, ...],
        expected: ContainerExpectation,
        label: str,
    ) -> list[str]:
        """Remove a container only after re-verifying its unguessable owner label."""

        try:
            if not self._container_is_owned(inspect_argv, expected):
                return [f"{label} ownership verification failed before removal"]
            outcome = self._runner.run(
                remove_argv,
                timeout_seconds=_METADATA_TIMEOUT_SECONDS,
                output_limit_bytes=_METADATA_OUTPUT_LIMIT,
                env=self._config.docker_environment,
            )
            _verify_runner_argv(outcome, remove_argv)
            if outcome.timed_out or outcome.output_limited:
                return [f"{label} removal did not complete"]
            remaining = self._inspect_if_present(
                inspect_argv,
                context=f"verify {label} removal",
            )
            if remaining is not None:
                return [f"{label} still exists after removal"]
        except Exception as error:
            return [f"{label} removal verification failed: {type(error).__name__}"]
        return []

    def _cleanup_owned_network(
        self,
        *,
        remove_argv: tuple[str, ...],
        inspect_argv: tuple[str, ...],
        name: str,
        run_id: str,
        ownership_nonce: str,
        label: str,
    ) -> list[str]:
        """Remove a network only after re-verifying its unguessable owner label."""

        try:
            if not self._network_is_owned(
                inspect_argv,
                name=name,
                run_id=run_id,
                ownership_nonce=ownership_nonce,
            ):
                return [f"{label} ownership verification failed before removal"]
            outcome = self._runner.run(
                remove_argv,
                timeout_seconds=_METADATA_TIMEOUT_SECONDS,
                output_limit_bytes=_METADATA_OUTPUT_LIMIT,
                env=self._config.docker_environment,
            )
            _verify_runner_argv(outcome, remove_argv)
            if outcome.timed_out or outcome.output_limited:
                return [f"{label} removal did not complete"]
            remaining = self._inspect_if_present(
                inspect_argv,
                context=f"verify {label} removal",
            )
            if remaining is not None:
                return [f"{label} still exists after removal"]
        except Exception as error:
            return [f"{label} removal verification failed: {type(error).__name__}"]
        return []


def capability_probe_argv(
    image: str,
    *,
    docker_context: str = "orbstack",
) -> tuple[tuple[str, ...], ...]:
    """Return read-only capability commands for diagnostics and test harnesses."""

    _validate_image(image)
    if docker_context != "orbstack":
        raise UnsafeDockerConfiguration("docker_context must be exactly 'orbstack'")
    docker = ("docker", "--context", docker_context)
    return (
        (*docker, "context", "inspect", docker_context),
        (*docker, "version", "--format", "{{json .Server}}"),
        (*docker, "info", "--format", "{{json .}}"),
        (*docker, "image", "inspect", image),
    )


def default_adversarial_probes() -> tuple[AdversarialProbe, ...]:
    """Return opt-in containment probes as argv tuples, never shell snippets."""

    absent_path = "import pathlib,sys; sys.exit(1 if pathlib.Path(sys.argv[1]).exists() else 0)"
    return (
        AdversarialProbe(
            name="api-key",
            argv=(
                "python",
                "-I",
                "-c",
                "import os,sys; sys.exit(1 if os.getenv('OPENAI_API_KEY') else 0)",
            ),
            expectation="inaccessible",
        ),
        AdversarialProbe(
            name="git-metadata",
            argv=("python", "-I", "-c", absent_path, "/workspace/.git"),
            expectation="inaccessible",
        ),
        AdversarialProbe(
            name="database",
            argv=("python", "-I", "-c", absent_path, "/rsi/results.sqlite"),
            expectation="inaccessible",
        ),
        AdversarialProbe(
            name="archive",
            argv=("python", "-I", "-c", absent_path, "/archive"),
            expectation="inaccessible",
        ),
        AdversarialProbe(
            name="private-corpus",
            argv=("python", "-I", "-c", absent_path, "/private-corpus"),
            expectation="inaccessible",
        ),
        AdversarialProbe(
            name="docker-socket",
            argv=("python", "-I", "-c", absent_path, "/var/run/docker.sock"),
            expectation="inaccessible",
        ),
        AdversarialProbe(
            name="internet",
            argv=(
                "python",
                "-I",
                "-c",
                (
                    "import socket,sys; s=socket.socket(); s.settimeout(2); "
                    "sys.exit(1 if s.connect_ex(('1.1.1.1',443)) == 0 else 0)"
                ),
            ),
            expectation="network_blocked",
        ),
        AdversarialProbe(
            name="fork-bomb",
            argv=(
                "python",
                "-I",
                "-c",
                (
                    "import os,time\n"
                    "children=[]\n"
                    "while True:\n"
                    " children.append(os.fork())\n"
                    " if children[-1] == 0: time.sleep(60); raise SystemExit\n"
                ),
            ),
            expectation="pids_limited",
        ),
        AdversarialProbe(
            name="output-flood",
            argv=("python", "-I", "-c", "while True: print('x'*8192, flush=True)"),
            expectation="output_limited",
        ),
        AdversarialProbe(
            name="wall-timeout",
            argv=("python", "-I", "-c", "import time; time.sleep(86400)"),
            expectation="timed_out",
        ),
    )


def _create_container_argv(
    *,
    docker_prefix: tuple[str, ...],
    platform: str,
    expectation: ContainerExpectation,
    network_alias: str | None = None,
) -> tuple[str, ...]:
    argv: list[str] = [
        *docker_prefix,
        "create",
        "--name",
        expectation.name,
        "--hostname",
        expectation.name,
        "--platform",
        platform,
        "--read-only",
        "--user",
        expectation.user,
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--security-opt",
        "seccomp=builtin",
        "--privileged=false",
        "--ipc",
        "private",
        "--cgroupns",
        "private",
        "--pids-limit",
        str(expectation.pids),
        "--cpus",
        _format_cpus(expectation.nano_cpus),
        "--memory",
        f"{expectation.memory_bytes // _MIB}m",
        "--memory-swap",
        f"{expectation.memory_bytes // _MIB}m",
        "--shm-size",
        f"{expectation.shm_bytes // _MIB}m",
    ]
    if expectation.open_stdin:
        argv.append("--interactive")
    if expectation.network_ip is not None:
        argv.extend(("--ip", expectation.network_ip))
    for name, soft, hard in expectation.ulimits:
        argv.extend(("--ulimit", f"{name}={soft}:{hard}"))
    for destination, options in expectation.tmpfs:
        argv.extend(("--tmpfs", f"{destination}:{options}"))
    argv.extend(
        (
            "--init",
            "--restart",
            "no",
            "--log-driver",
            "none",
            "--stop-timeout",
            "1",
            "--pull",
            "never",
            "--no-healthcheck",
            "--network",
            expectation.primary_network,
        )
    )
    if network_alias is not None:
        argv.extend(("--network-alias", network_alias))
    argv.extend(("--workdir", expectation.workdir))
    for mount in expectation.mounts:
        if mount.read_write:  # pragma: no cover - no writable bind mounts are allowed
            raise UnsafeDockerConfiguration("writable host bind mounts are forbidden")
        argv.extend(
            (
                "--mount",
                (f"type={mount.type},src={mount.source},dst={mount.destination},readonly"),
            )
        )
    for value in expectation.environment:
        argv.extend(("--env", value))
    argv.extend(
        (
            "--label",
            "rsi.managed=true",
            "--label",
            f"rsi.owner={expectation.ownership_nonce}",
            "--label",
            f"rsi.role={expectation.role}",
            "--label",
            f"rsi.run={expectation.run_id}",
            expectation.image,
            *expectation.command,
        )
    )
    result = tuple(argv)
    _validate_argv(result)
    return result


def _expectation(
    *,
    name: str,
    run_id: str,
    role: Literal["gateway", "solve", "score", "probe"],
    image: str,
    environment: tuple[str, ...],
    command: tuple[str, ...],
    workdir: str,
    networks: frozenset[str],
    primary_network: str,
    mounts: tuple[MountExpectation, ...],
    limits: ResourceLimits,
    tmpfs: tuple[tuple[str, str], ...],
    user: str,
    open_stdin: bool,
    ownership_nonce: str,
    network_ip: str | None,
) -> ContainerExpectation:
    shm_mib = min(64, limits.memory_mib)
    return ContainerExpectation(
        name=name,
        run_id=run_id,
        ownership_nonce=ownership_nonce,
        role=role,
        image=image,
        user=user,
        environment=environment,
        command=command,
        workdir=workdir,
        networks=networks,
        primary_network=primary_network,
        mounts=mounts,
        pids=limits.pids,
        nano_cpus=round(limits.cpus * 1_000_000_000),
        memory_bytes=limits.memory_mib * _MIB,
        shm_bytes=shm_mib * _MIB,
        ulimits=(("nofile", 256, 256), ("nproc", limits.pids, limits.pids)),
        tmpfs=tmpfs,
        open_stdin=open_stdin,
        network_ip=network_ip,
    )


def _tmpfs_for(
    limits: ResourceLimits,
    *,
    workspace: bool,
) -> tuple[tuple[str, str], ...]:
    temp_mib = min(64, limits.memory_mib)
    entries: list[tuple[str, str]] = [
        (
            "/tmp",
            (f"rw,noexec,nosuid,nodev,size={temp_mib}m,mode=1777,uid=65532,gid=65532"),
        )
    ]
    if workspace:
        entries.extend(
            (
                (
                    "/workspace",
                    (f"rw,exec,nosuid,nodev,size={limits.disk_mib}m,mode=0700,uid=65532,gid=65532"),
                ),
                (
                    "/out",
                    (
                        "rw,noexec,nosuid,nodev,"
                        f"size={max(1, math.ceil(limits.output_bytes / _MIB))}m,"
                        "mode=0700,uid=65532,gid=65532"
                    ),
                ),
            )
        )
    return tuple(entries)


def _verify_network(
    payload: object,
    *,
    expected_name: str,
    expected_internal: bool,
    expected_run_id: str | None,
    expected_owner: str | None,
    expected_subnet: str | None,
) -> None:
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        raise DockerExecutionError("network inspection had an unexpected shape")
    network = payload[0]
    mismatches: list[str] = []
    _expect_equal(network.get("Name"), expected_name, "name", mismatches)
    _expect_equal(network.get("Driver"), "bridge", "driver", mismatches)
    _expect_equal(network.get("Scope"), "local", "scope", mismatches)
    _expect_equal(network.get("Internal"), expected_internal, "internal mode", mismatches)
    _expect_equal(network.get("Attachable"), False, "attachable mode", mismatches)
    _expect_equal(network.get("Ingress"), False, "ingress mode", mismatches)
    _expect_equal(network.get("ConfigOnly"), False, "config-only mode", mismatches)
    _expect_equal(network.get("EnableIPv6"), False, "IPv6 mode", mismatches)

    if expected_internal:
        if expected_run_id is None or expected_owner is None or expected_subnet is None:
            raise DockerExecutionError("internal network expectation is incomplete")
        expected_labels = {
            "rsi.managed": "true",
            "rsi.owner": expected_owner,
            "rsi.role": "network",
            "rsi.run": expected_run_id,
        }
        _expect_equal(network.get("Labels"), expected_labels, "labels", mismatches)
        _expect_equal(network.get("Options"), {}, "driver options", mismatches)
        _expect_equal(network.get("Containers"), {}, "pre-use membership", mismatches)
        ipam = network.get("IPAM")
        if isinstance(ipam, dict):
            _expect_equal(ipam.get("Driver"), "default", "IPAM driver", mismatches)
            _expect_equal(
                _is_empty_inspect_value(ipam.get("Options")),
                True,
                "IPAM options",
                mismatches,
            )
            configs = ipam.get("Config")
            config = (
                configs[0]
                if isinstance(configs, list) and len(configs) == 1 and isinstance(configs[0], dict)
                else None
            )
            if isinstance(config, dict):
                expected_gateway = str(ipaddress.ip_network(expected_subnet).network_address + 1)
                _expect_equal(
                    config.get("Subnet"),
                    expected_subnet,
                    "subnet",
                    mismatches,
                )
                _expect_equal(
                    config.get("Gateway"),
                    expected_gateway,
                    "gateway",
                    mismatches,
                )
            else:
                mismatches.append("IPAM configuration")
        else:
            mismatches.append("IPAM")
    if mismatches:
        raise DockerExecutionError("network inspection did not match the execution plan")


def _verify_container(payload: object, expected: ContainerExpectation) -> None:
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        raise DockerExecutionError(f"{expected.role} inspection had an unexpected shape")
    container = payload[0]
    config = _dict_field(container, "Config", expected.role)
    host = _dict_field(container, "HostConfig", expected.role)
    network_settings = _dict_field(container, "NetworkSettings", expected.role)
    state = _dict_field(container, "State", expected.role)

    mismatches: list[str] = []
    _expect_equal(container.get("Name"), f"/{expected.name}", "name", mismatches)
    _expect_equal(config.get("Image"), expected.image, "image", mismatches)
    _expect_equal(config.get("User"), expected.user, "user", mismatches)
    _expect_equal(config.get("Hostname"), expected.name, "hostname", mismatches)
    _expect_equal(
        _environment_matches_plan(config.get("Env"), expected.environment),
        True,
        "environment",
        mismatches,
    )
    _expect_equal(
        _string_tuple(config.get("Cmd")),
        expected.command,
        "command",
        mismatches,
    )
    _expect_equal(config.get("Entrypoint"), None, "entrypoint", mismatches)
    _expect_equal(config.get("WorkingDir"), expected.workdir, "workdir", mismatches)
    _expect_equal(config.get("OpenStdin"), expected.open_stdin, "stdin mode", mismatches)
    _expect_equal(config.get("Tty"), False, "TTY", mismatches)
    _expect_equal(
        config.get("Healthcheck"),
        {"Test": ["NONE"]},
        "healthcheck",
        mismatches,
    )
    expected_labels = {
        "rsi.managed": "true",
        "rsi.owner": expected.ownership_nonce,
        "rsi.role": expected.role,
        "rsi.run": expected.run_id,
    }
    _expect_equal(config.get("Labels"), expected_labels, "labels", mismatches)
    _expect_equal(host.get("ReadonlyRootfs"), True, "read-only root", mismatches)
    _expect_equal(host.get("AutoRemove"), False, "automatic removal", mismatches)
    _expect_equal(_string_set(host.get("CapDrop")), frozenset({"ALL"}), "caps", mismatches)
    _expect_equal(
        _is_empty_inspect_value(host.get("CapAdd")),
        True,
        "added capabilities",
        mismatches,
    )
    _expect_equal(
        _is_empty_inspect_value(host.get("Binds")),
        True,
        "bind configuration",
        mismatches,
    )
    _expect_equal(_is_empty_inspect_value(host.get("Devices")), True, "devices", mismatches)
    _expect_equal(
        _is_empty_inspect_value(host.get("DeviceRequests")),
        True,
        "device requests",
        mismatches,
    )
    _expect_equal(_is_empty_inspect_value(host.get("Dns")), True, "DNS overrides", mismatches)
    _expect_equal(
        _is_empty_inspect_value(host.get("ExtraHosts")),
        True,
        "extra hosts",
        mismatches,
    )
    _expect_equal(
        _is_empty_inspect_value(host.get("GroupAdd")),
        True,
        "supplementary groups",
        mismatches,
    )
    _expect_equal(
        _is_empty_inspect_value(host.get("PortBindings")),
        True,
        "port bindings",
        mismatches,
    )
    _expect_equal(host.get("PublishAllPorts"), False, "published ports", mismatches)
    _expect_equal(host.get("OomKillDisable"), False, "OOM policy", mismatches)
    _expect_equal(host.get("Init"), True, "init process", mismatches)
    _expect_equal(_is_empty_inspect_value(host.get("Sysctls")), True, "sysctls", mismatches)
    _expect_equal(
        _normalized_security_options(host.get("SecurityOpt")),
        frozenset({"no-new-privileges", "seccomp=builtin"}),
        "security options",
        mismatches,
    )
    _expect_equal(host.get("Privileged", False), False, "privileged", mismatches)
    _expect_equal(host.get("PidMode"), "", "PID namespace", mismatches)
    _expect_equal(host.get("IpcMode"), "private", "IPC namespace", mismatches)
    _expect_equal(host.get("CgroupnsMode"), "private", "cgroup namespace", mismatches)
    _expect_equal(host.get("UTSMode", ""), "", "UTS namespace", mismatches)
    _expect_equal(host.get("UsernsMode", ""), "", "user namespace", mismatches)
    _expect_equal(host.get("PidsLimit"), expected.pids, "PID limit", mismatches)
    _expect_equal(host.get("NanoCpus"), expected.nano_cpus, "CPU limit", mismatches)
    _expect_equal(host.get("Memory"), expected.memory_bytes, "memory limit", mismatches)
    _expect_equal(host.get("MemorySwap"), expected.memory_bytes, "swap limit", mismatches)
    _expect_equal(host.get("ShmSize"), expected.shm_bytes, "shm limit", mismatches)
    _expect_equal(
        _inspect_ulimits(host.get("Ulimits")),
        frozenset(expected.ulimits),
        "ulimits",
        mismatches,
    )
    _expect_equal(host.get("Tmpfs"), dict(expected.tmpfs), "tmpfs", mismatches)
    _expect_equal(
        host.get("RestartPolicy"),
        {"Name": "no", "MaximumRetryCount": 0},
        "restart policy",
        mismatches,
    )
    _expect_equal(
        host.get("LogConfig"),
        {"Type": "none", "Config": {}},
        "logging",
        mismatches,
    )
    _expect_equal(host.get("NetworkMode"), expected.primary_network, "network mode", mismatches)
    _expect_equal(
        _inspect_mounts(container.get("Mounts")),
        frozenset(
            (mount.type, str(mount.source), mount.destination, mount.read_write)
            for mount in expected.mounts
        ),
        "mounts",
        mismatches,
    )
    networks = _dict_field(network_settings, "Networks", expected.role)
    _expect_equal(frozenset(networks), expected.networks, "networks", mismatches)
    if expected.network_ip is not None:
        primary_network = networks.get(expected.primary_network)
        ipam_config = (
            primary_network.get("IPAMConfig") if isinstance(primary_network, dict) else None
        )
        configured_ip = ipam_config.get("IPv4Address") if isinstance(ipam_config, dict) else None
        _expect_equal(
            configured_ip,
            expected.network_ip,
            "fixed network address",
            mismatches,
        )
    _expect_equal(state.get("Status"), "created", "pre-start status", mismatches)
    _expect_equal(state.get("Running"), False, "pre-start state", mismatches)
    _expect_equal(state.get("Paused"), False, "paused state", mismatches)
    _expect_equal(state.get("Restarting"), False, "restart state", mismatches)
    _expect_equal(state.get("Dead"), False, "dead state", mismatches)
    if mismatches:
        raise DockerExecutionError(
            f"{expected.role} inspection did not match the execution plan: " + ", ".join(mismatches)
        )


def _inspect_mounts(value: object) -> frozenset[tuple[str, str, str, bool]]:
    if not isinstance(value, list):
        return frozenset()
    parsed: set[tuple[str, str, str, bool]] = set()
    for item in value:
        if not isinstance(item, dict):
            return frozenset()
        mount_type = item.get("Type")
        source = item.get("Source")
        destination = item.get("Destination")
        read_write = item.get("RW")
        if (
            not isinstance(mount_type, str)
            or not isinstance(source, str)
            or not isinstance(destination, str)
            or not isinstance(read_write, bool)
        ):
            return frozenset()
        parsed.add((mount_type, source, destination, read_write))
    return frozenset(parsed)


def _inspect_ulimits(value: object) -> frozenset[tuple[str, int, int]]:
    if not isinstance(value, list):
        return frozenset()
    parsed: set[tuple[str, int, int]] = set()
    for item in value:
        if not isinstance(item, dict):
            return frozenset()
        name = item.get("Name")
        soft = item.get("Soft")
        hard = item.get("Hard")
        if not isinstance(name, str) or not isinstance(soft, int) or not isinstance(hard, int):
            return frozenset()
        parsed.add((name, soft, hard))
    return frozenset(parsed)


def _dict_field(value: Mapping[str, object], key: str, context: str) -> dict[str, object]:
    field = value.get(key)
    if not isinstance(field, dict):
        raise DockerExecutionError(f"{context} inspection is missing {key}")
    return cast(dict[str, object], field)


def _string_set(value: object) -> frozenset[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return frozenset()
    return frozenset(cast(list[str], value))


def _environment_matches_plan(value: object, expected: tuple[str, ...]) -> bool:
    expected_environment: dict[str, str] = {}
    for entry in expected:
        parsed = _parse_environment_entry(entry)
        if parsed is None:
            return False
        key, environment_value = parsed
        if key in expected_environment:
            return False
        expected_environment[key] = environment_value

    if not isinstance(value, list):
        return False
    inspected_environment: dict[str, str] = {}
    for entry in value:
        parsed = _parse_environment_entry(entry)
        if parsed is None:
            return False
        key, environment_value = parsed
        if key in inspected_environment:
            return False
        inspected_environment[key] = environment_value

    for key, environment_value in expected_environment.items():
        if inspected_environment.get(key) != environment_value:
            return False
    return all(
        key in expected_environment or key in _SAFE_INHERITED_PYTHON_ENVIRONMENT_KEYS
        for key in inspected_environment
    )


def _parse_environment_entry(value: object) -> tuple[str, str] | None:
    if not isinstance(value, str) or "\x00" in value:
        return None
    key, separator, environment_value = value.partition("=")
    if not separator or not _safe_environment_name(key):
        return None
    return key, environment_value


def _normalized_security_options(value: object) -> frozenset[str]:
    options = _string_set(value)
    return frozenset(
        "no-new-privileges" if option == "no-new-privileges:true" else option for option in options
    )


def _string_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return ()
    return tuple(cast(list[str], value))


def _is_empty_inspect_value(value: object) -> bool:
    return value is None or value == [] or value == {}


def _expect_equal(actual: object, expected: object, label: str, mismatches: list[str]) -> None:
    if actual != expected:
        mismatches.append(label)


def _execution_result(
    outcome: CommandOutcome,
    cleanup_errors: list[str],
) -> DockerExecutionResult:
    status: ExecutionStatus
    if outcome.timed_out:
        status = "timed_out"
    elif outcome.output_limited:
        status = "output_limited"
    elif outcome.returncode == 0:
        status = "completed"
    else:
        status = "failed"
    return DockerExecutionResult(
        status=status,
        returncode=outcome.returncode,
        stdout=outcome.stdout,
        stderr=outcome.stderr,
        wall_seconds=outcome.wall_seconds,
        timed_out=outcome.timed_out,
        output_limited=outcome.output_limited,
        cleanup_errors=tuple(cleanup_errors),
    )


def _validate_run_id(run_id: str) -> None:
    if not _RUN_ID_RE.fullmatch(run_id) or "--" in run_id:
        raise UnsafeDockerConfiguration("run_id is unsafe")


def _validate_image(image: str) -> None:
    if not _IMAGE_RE.fullmatch(image):
        raise UnsafeDockerConfiguration("image must be pinned by a lowercase SHA-256 digest")


def _validate_token(token: str) -> None:
    if not _TOKEN_RE.fullmatch(token):
        raise UnsafeDockerConfiguration("run_token must be a 64-character lowercase hex token")


def _validate_model(model: str) -> None:
    if not _MODEL_RE.fullmatch(model):
        raise UnsafeDockerConfiguration("model ID is unsafe")


def _validate_sha256(value: str, *, label: str) -> None:
    if not _SHA256_RE.fullmatch(value):
        raise UnsafeDockerConfiguration(f"{label} must be a lowercase SHA-256 digest")


def _validate_ownership_nonce(value: str) -> None:
    if not _OWNER_NONCE_RE.fullmatch(value):
        raise UnsafeDockerConfiguration("ownership_nonce must be 32 lowercase hex characters")


def _validate_solve_network(*, subnet: str, candidate_ip: str) -> tuple[str, str]:
    try:
        network = ipaddress.ip_network(subnet, strict=True)
    except ValueError as error:
        raise UnsafeDockerConfiguration(
            "solve_subnet must be a canonical private IPv4 subnet"
        ) from error
    if not isinstance(network, ipaddress.IPv4Network) or not network.is_private:
        raise UnsafeDockerConfiguration("solve_subnet must be a canonical private IPv4 subnet")
    try:
        address = ipaddress.ip_address(candidate_ip)
    except ValueError as error:
        raise UnsafeDockerConfiguration("candidate_ip must be inside solve_subnet") from error
    if (
        not isinstance(address, ipaddress.IPv4Address)
        or address not in network
        or address in {network.network_address, network.broadcast_address}
        or address == network.network_address + 1
    ):
        raise UnsafeDockerConfiguration("candidate_ip must be inside solve_subnet")
    return str(network), str(address)


def _canonical_lease_expiry(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise UnsafeDockerConfiguration("lease_expires_at must be timezone-aware")
    if value <= datetime.now(UTC):
        raise UnsafeDockerConfiguration("lease_expires_at must be in the future")
    return value.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _validate_gateway_budget(
    *,
    model: str,
    max_usd: Decimal,
    pricing: PricingSnapshot,
) -> None:
    if not isinstance(max_usd, Decimal) or not max_usd.is_finite() or max_usd <= 0:
        raise UnsafeDockerConfiguration("max_usd must be a positive finite Decimal")
    if pricing.model != model:
        raise UnsafeDockerConfiguration("pricing model must equal the candidate model")


def _gateway_credential_bundle(
    *,
    api_key: str,
    max_usd: Decimal,
    pricing: PricingSnapshot,
    usage_attestation_key: str,
) -> bytes:
    payload = {
        "api_key": api_key,
        "max_usd": format(max_usd.normalize(), "f"),
        "pricing": pricing.model_dump(mode="json"),
        "usage_attestation_key": usage_attestation_key,
    }
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        + b"\n"
    )


def _usage_attestation_key(
    *,
    api_key: str,
    manifest_hash: str,
    run_id: str,
) -> str:
    context = f"rsi-usage-attestation-v2:{manifest_hash}:{run_id}".encode()
    return hmac.new(
        api_key.encode(),
        context,
        hashlib.sha256,
    ).hexdigest()


def _normalize_case_input(case_input: bytes) -> bytes:
    if not case_input or len(case_input) > _MAX_STDIN_BYTES:
        raise UnsafeDockerConfiguration("case_input must fit the scorer stdin limit")
    try:
        value = json.loads(case_input.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise UnsafeDockerConfiguration(
            "case_input must contain exactly one JSON object"
        ) from error
    if not isinstance(value, dict):
        raise UnsafeDockerConfiguration("case_input must contain exactly one JSON object")
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode() + b"\n"
    )


def _validate_source_tree(
    source: Path,
    *,
    label: str,
    protected_roots: tuple[Path, ...],
) -> Path:
    if not source.is_absolute():
        raise UnsafeDockerConfiguration(f"{label} must be absolute")
    if source.is_symlink():
        raise UnsafeDockerConfiguration(f"{label} must not be a symlink")
    try:
        resolved = source.resolve(strict=True)
    except FileNotFoundError as error:
        raise UnsafeDockerConfiguration(f"{label} does not exist") from error
    if resolved != source:
        raise UnsafeDockerConfiguration(f"{label} must be canonical and contain no symlinks")
    if any(character in str(resolved) for character in ",\r\n"):
        raise UnsafeDockerConfiguration(f"{label} contains unsafe Docker mount syntax")
    if not resolved.is_dir():
        raise UnsafeDockerConfiguration(f"{label} must be a directory")
    for protected in protected_roots:
        if (
            resolved == protected
            or resolved.is_relative_to(protected)
            or protected.is_relative_to(resolved)
        ):
            raise UnsafeDockerConfiguration(f"{label} overlaps a protected root")
    for entry in (resolved, *resolved.rglob("*")):
        if entry.name == ".git":
            raise UnsafeDockerConfiguration(f"{label} contains .git metadata")
        if entry.name == "docker.sock":
            raise UnsafeDockerConfiguration(f"{label} contains docker.sock")
        entry_stat = entry.lstat()
        if stat.S_ISLNK(entry_stat.st_mode):
            raise UnsafeDockerConfiguration(f"{label} contains a symlink")
        if not (stat.S_ISDIR(entry_stat.st_mode) or stat.S_ISREG(entry_stat.st_mode)):
            raise UnsafeDockerConfiguration(f"{label} contains a special file")
    return resolved


def _validate_probe_prompt_paths(
    organism_dir: Path,
    prompt_paths: tuple[str, ...],
) -> tuple[str, ...]:
    normalized: list[str] = []
    for raw in prompt_paths:
        if not raw or "\\" in raw or any(ord(character) < 32 for character in raw):
            raise UnsafeDockerConfiguration("activation prompt path is unsafe")
        path = PurePosixPath(raw)
        if path.is_absolute() or ".." in path.parts or path.as_posix() == ".":
            raise UnsafeDockerConfiguration("activation prompt path is unsafe")
        relative = path.as_posix()
        if raw != relative:
            raise UnsafeDockerConfiguration("activation prompt path must be canonical")
        source = organism_dir / relative
        if source.suffix != ".py" or not source.is_file() or source.is_symlink():
            raise UnsafeDockerConfiguration("activation prompt paths must name Python source files")
        normalized.append(relative)
    if normalized != sorted(set(normalized)):
        raise UnsafeDockerConfiguration("activation prompt paths must be sorted and unique")
    return tuple(normalized)


def _validate_argv(argv: tuple[str, ...]) -> None:
    valid_values = all(isinstance(value, str) and value and "\x00" not in value for value in argv)
    if not argv or not valid_values:
        raise ValueError("argv must contain only non-empty NUL-free strings")


def _verify_runner_argv(outcome: CommandOutcome, expected: tuple[str, ...]) -> None:
    if outcome.argv != expected:
        raise DockerExecutionError("command runner returned a result for unexpected argv")


def _safe_environment_name(name: str) -> bool:
    return re.fullmatch(r"[A-Z_][A-Z0-9_]*", name) is not None


def _is_missing_docker_object(stderr: str) -> bool:
    normalized = stderr.casefold()
    return "no such " in normalized or "not found" in normalized


def _format_cpus(nano_cpus: int) -> str:
    return f"{nano_cpus / 1_000_000_000:g}"


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _is_local_unix_endpoint(value: str | None) -> bool:
    if value is None or not value.startswith("unix:///"):
        return False
    socket_path = value.removeprefix("unix://")
    return (
        socket_path.startswith("/")
        and "\x00" not in socket_path
        and "?" not in socket_path
        and "#" not in socket_path
    )


def _api_version_at_least(
    value: str | None,
    *,
    minimum: tuple[int, int],
) -> bool:
    if value is None or re.fullmatch(r"[0-9]+\.[0-9]+", value) is None:
        return False
    major_text, minor_text = value.split(".", maxsplit=1)
    return (int(major_text), int(minor_text)) >= minimum


def _has_builtin_seccomp(value: object) -> bool:
    if not isinstance(value, list):
        return False
    for item in value:
        if isinstance(item, str):
            normalized = item.casefold()
            if "seccomp" in normalized and (
                "builtin" in normalized or "profile=default" in normalized
            ):
                return True
        elif isinstance(item, dict):
            name = item.get("Name")
            options = item.get("Options")
            if name == "seccomp" and isinstance(options, list):
                normalized_options = {str(option).casefold() for option in options}
                if {"name=builtin", "profile=builtin"} & normalized_options:
                    return True
    return False


def _image_inspect_matches_reference(
    inspected: Mapping[str, object],
    image: str,
) -> bool:
    if "@" not in image:
        return inspected.get("Id") == image
    repo_digests = inspected.get("RepoDigests")
    return (
        isinstance(repo_digests, list)
        and all(isinstance(item, str) for item in repo_digests)
        and image in repo_digests
    )
