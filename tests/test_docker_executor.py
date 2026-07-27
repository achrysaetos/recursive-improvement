from __future__ import annotations

import copy
import hashlib
import hmac
import ipaddress
import json
import sys
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import AnyHttpUrl

from rsi.docker_executor import (
    ActivationProbeSpec,
    CandidateRunSpec,
    CommandOutcome,
    CommandRunner,
    ContainerExpectation,
    DockerExecutionError,
    DockerExecutorConfig,
    LocalDockerExecutor,
    ScoreRunSpec,
    SubprocessCommandRunner,
    UnsafeDockerConfiguration,
    _verify_container,
    _verify_network,
    capability_probe_argv,
    default_adversarial_probes,
)
from rsi.models import PricingSnapshot, ResourceLimits

SOLVE_IMAGE = "example.invalid/rsi/solve@sha256:" + "1" * 64
GATEWAY_IMAGE = "example.invalid/rsi/gateway@sha256:" + "2" * 64
SCORE_IMAGE = "example.invalid/rsi/score@sha256:" + "3" * 64
DOCKER_PREFIX = ("docker", "--context", "orbstack")
RUN_TOKEN = "a" * 64
MANIFEST_HASH = "b" * 64
OWNER_NONCE = "c" * 32
SCORE_OWNER_NONCE = "d" * 32
LEASE_EXPIRY = datetime(2099, 1, 1, tzinfo=UTC)
PRICE = PricingSnapshot(
    model="gpt-5.2-codex",
    effective_date=date(2026, 7, 26),
    source_url=AnyHttpUrl("https://example.invalid/pricing"),
    input_usd_per_million=Decimal("1.25"),
    cached_input_usd_per_million=Decimal("0.125"),
    output_usd_per_million=Decimal("10"),
)


class RecordingRunner(CommandRunner):
    def __init__(self) -> None:
        self.calls: list[
            tuple[
                tuple[str, ...],
                float | None,
                int | None,
                Mapping[str, str] | None,
                bytes | None,
            ]
        ] = []
        self.responses: list[CommandOutcome] = []

    def run(
        self,
        argv: tuple[str, ...],
        *,
        timeout_seconds: float | None = None,
        output_limit_bytes: int | None = None,
        env: Mapping[str, str] | None = None,
        input_data: bytes | None = None,
    ) -> CommandOutcome:
        self.calls.append((argv, timeout_seconds, output_limit_bytes, env, input_data))
        if self.responses:
            return self.responses.pop(0)
        return CommandOutcome(argv=argv, returncode=0, stdout="", stderr="", wall_seconds=0.01)


class RecordingCandidateUsage:
    def __init__(self, runner: RecordingRunner) -> None:
        self.runner = runner
        self.reservations: list[dict[str, object]] = []
        self.reconciliations: list[dict[str, object]] = []
        self.inflight: list[str] = []
        self.uncertain: list[str] = []
        self.argv_snapshots: list[tuple[tuple[str, ...], ...]] = []
        self.inflight_argv_snapshots: list[tuple[tuple[str, ...], ...]] = []
        self.uncertain_argv_snapshots: list[tuple[tuple[str, ...], ...]] = []

    def reserve_run(self, **values: object) -> str:
        self.reservations.append(values)
        self.argv_snapshots.append(tuple(call[0] for call in self.runner.calls))
        return "run-reservation"

    def reconcile_export(self, **values: object) -> tuple[object, ...]:
        self.reconciliations.append(values)
        self.argv_snapshots.append(tuple(call[0] for call in self.runner.calls))
        return ()

    def mark_run_inflight(self, *, reservation_call_id: str) -> None:
        self.inflight.append(reservation_call_id)
        self.inflight_argv_snapshots.append(tuple(call[0] for call in self.runner.calls))

    def mark_run_uncertain(self, *, reservation_call_id: str) -> None:
        self.uncertain.append(reservation_call_id)
        self.uncertain_argv_snapshots.append(tuple(call[0] for call in self.runner.calls))


@pytest.fixture
def limits() -> ResourceLimits:
    return ResourceLimits(
        cpus=1.5,
        memory_mib=768,
        disk_mib=512,
        pids=32,
        wall_seconds=11,
        output_bytes=2048,
        model_calls=7,
        model_output_tokens=4096,
    )


@pytest.fixture
def executor(tmp_path: Path) -> tuple[LocalDockerExecutor, RecordingRunner, Path]:
    project = tmp_path / "project"
    runtime = tmp_path / "runtime"
    archive = runtime / "archive"
    corpus = runtime / "private-corpus"
    scratch = tmp_path / "scratch"
    docker_config = tmp_path / "docker-config"
    for directory in (project, archive, corpus, scratch, docker_config):
        directory.mkdir(parents=True)
    runner = RecordingRunner()
    config = DockerExecutorConfig(
        egress_network="rsi-egress",
        protected_roots=(project, runtime, archive, corpus),
        docker_config_dir=docker_config,
    )
    return LocalDockerExecutor(runner=runner, config=config), runner, scratch


def _candidate_spec(scratch: Path, limits: ResourceLimits) -> CandidateRunSpec:
    organism = scratch / "organism"
    task = scratch / "task"
    organism.mkdir(exist_ok=True)
    task.mkdir(exist_ok=True)
    (organism / "agent.py").write_text("print('agent')\n")
    (task / "README.md").write_text("task\n")
    return CandidateRunSpec(
        run_id="run-001",
        solve_image=SOLVE_IMAGE,
        gateway_image=GATEWAY_IMAGE,
        organism_dir=organism,
        task_dir=task,
        run_token=RUN_TOKEN,
        model="gpt-5.2-codex",
        reasoning_effort="medium",
        limits=limits,
        manifest_hash=MANIFEST_HASH,
        lease_expires_at=LEASE_EXPIRY,
        solve_subnet="172.30.101.0/24",
        candidate_ip="172.30.101.3",
        ownership_nonce=OWNER_NONCE,
        max_usd=Decimal("1.50"),
        pricing=PRICE,
    )


def _score_spec(scratch: Path, limits: ResourceLimits) -> ScoreRunSpec:
    checkout = scratch / "clean-checkout"
    checkout.mkdir(exist_ok=True)
    (checkout / "solution.py").write_text("pass\n")
    return ScoreRunSpec(
        run_id="score-001",
        score_image=SCORE_IMAGE,
        clean_checkout=checkout,
        limits=limits,
        case_input=b'{"input":{"value":1},"id":"case-1"}',
        ownership_nonce=SCORE_OWNER_NONCE,
    )


def _activation_spec(
    scratch: Path,
    limits: ResourceLimits,
) -> ActivationProbeSpec:
    organism = scratch / "activation-organism"
    organism.mkdir(exist_ok=True)
    (organism / "__init__.py").write_text("", encoding="utf-8")
    (organism / "agent.py").write_text("VALUE = 1\n", encoding="utf-8")
    (organism / "runtime.py").write_text("PROMPT = '{{ task }}'\n", encoding="utf-8")
    return ActivationProbeSpec(
        run_id="probe-001",
        solve_image=SOLVE_IMAGE,
        organism_dir=organism,
        limits=limits,
        prompt_paths=("runtime.py",),
        ownership_nonce="e" * 32,
    )


def _values_after(argv: tuple[str, ...], option: str) -> list[str]:
    return [argv[index + 1] for index, value in enumerate(argv[:-1]) if value == option]


def _docker_client_env(scratch: Path) -> dict[str, str]:
    return {
        "DOCKER_CONFIG": str(scratch.parent / "docker-config"),
        "LANG": "C",
        "LC_ALL": "C",
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
    }


def test_candidate_plan_has_exact_hardened_flags_and_allowlists(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, _, scratch = executor
    spec = _candidate_spec(scratch, limits)

    plan = service.plan_candidate(spec)
    argv = plan.create_candidate

    assert argv[:4] == (*DOCKER_PREFIX, "create")
    assert _values_after(argv, "--platform") == ["linux/arm64"]
    assert "--read-only" in argv
    assert _values_after(argv, "--user") == ["65532:65532"]
    assert _values_after(argv, "--cap-drop") == ["ALL"]
    assert set(_values_after(argv, "--security-opt")) == {
        "no-new-privileges",
        "seccomp=builtin",
    }
    assert _values_after(argv, "--pid") == []
    assert _values_after(argv, "--ipc") == ["private"]
    assert _values_after(argv, "--cgroupns") == ["private"]
    assert _values_after(argv, "--pull") == ["never"]
    assert "--no-healthcheck" in argv
    assert _values_after(argv, "--pids-limit") == ["32"]
    assert _values_after(argv, "--cpus") == ["1.5"]
    assert _values_after(argv, "--memory") == ["768m"]
    assert _values_after(argv, "--memory-swap") == ["768m"]
    assert _values_after(argv, "--shm-size") == ["64m"]
    assert set(_values_after(argv, "--ulimit")) == {"nofile=256:256", "nproc=32:32"}
    assert set(_values_after(argv, "--tmpfs")) == {
        "/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777,uid=65532,gid=65532",
        "/workspace:rw,exec,nosuid,nodev,size=512m,mode=0700,uid=65532,gid=65532",
        "/out:rw,noexec,nosuid,nodev,size=1m,mode=0700,uid=65532,gid=65532",
    }
    assert "--init" in argv
    assert _values_after(argv, "--restart") == ["no"]
    assert _values_after(argv, "--log-driver") == ["none"]
    assert _values_after(argv, "--network") == ["rsi-solve-run-001"]
    assert _values_after(argv, "--ip") == ["172.30.101.3"]
    assert _values_after(argv, "--workdir") == ["/workspace"]
    assert _values_after(argv, "--mount") == [
        f"type=bind,src={spec.organism_dir.resolve()},dst=/opt/organism,readonly",
        f"type=bind,src={spec.task_dir.resolve()},dst=/input,readonly",
    ]
    assert set(_values_after(argv, "--env")) == {
        "HOME=/tmp/home",
        "LANG=C.UTF-8",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "PYTHONHASHSEED=0",
        "RSI_GATEWAY_URL=http://gateway:8080/query",
        "RSI_CALL_OUTPUT_TOKENS=585",
        "RSI_RUN_ID=run-001",
        f"RSI_RUN_TOKEN={RUN_TOKEN}",
    }
    assert "OPENAI_API_KEY" not in " ".join(argv)
    image_index = argv.index(SOLVE_IMAGE)
    assert argv[image_index + 1 :] == (
        "/usr/local/bin/rsi-solve",
        "--task-source",
        "/input",
        "--workspace",
        "/workspace",
        "--organism",
        "/opt/organism/agent.py",
        "--patch-stdout",
    )
    assert not hasattr(plan, "copy_task")


def test_gateway_is_dual_homed_but_candidate_is_internal_only(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, _, scratch = executor
    spec = _candidate_spec(scratch, limits)

    plan = service.plan_candidate(spec)

    assert plan.create_network == (
        *DOCKER_PREFIX,
        "network",
        "create",
        "--driver",
        "bridge",
        "--internal",
        "--subnet",
        "172.30.101.0/24",
        "--label",
        "rsi.managed=true",
        "--label",
        "rsi.run=run-001",
        "--label",
        f"rsi.owner={OWNER_NONCE}",
        "--label",
        "rsi.role=network",
        "rsi-solve-run-001",
    )
    assert plan.inspect_network[-1] == "rsi-solve-run-001"
    assert plan.inspect_egress[-1] == "rsi-egress"
    assert _values_after(plan.create_gateway, "--network") == ["rsi-solve-run-001"]
    assert plan.connect_gateway == (
        *DOCKER_PREFIX,
        "network",
        "connect",
        "rsi-egress",
        "rsi-run-001-gateway",
    )
    assert plan.export_gateway_usage == (
        *DOCKER_PREFIX,
        "exec",
        "rsi-run-001-gateway",
        "/usr/local/bin/rsi-export-usage",
        "--socket",
        "/run/rsi/usage.sock",
    )
    assert plan.gateway_expectation.networks == frozenset({"rsi-solve-run-001", "rsi-egress"})
    assert plan.candidate_expectation.networks == frozenset({"rsi-solve-run-001"})
    assert _values_after(plan.create_gateway, "--mount") == []
    assert _values_after(plan.create_gateway, "--tmpfs") == [
        "/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777,uid=65532,gid=65532",
        "/run/rsi:rw,noexec,nosuid,nodev,size=1m,mode=0700,uid=65532,gid=65532",
    ]
    assert set(_values_after(plan.create_gateway, "--env")) == {
        "HOME=/tmp/home",
        "LANG=C.UTF-8",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "PYTHONHASHSEED=0",
        "RSI_CREDENTIAL_SOCKET=/run/rsi/gateway.sock",
        "RSI_CALL_OUTPUT_TOKENS=585",
        "RSI_LEASE_EXPIRES_AT=2099-01-01T00:00:00Z",
        "RSI_LEASE_SOURCE_IP=172.30.101.3",
        f"RSI_MANIFEST_HASH={MANIFEST_HASH}",
        "RSI_MAX_CALLS=7",
        "RSI_MAX_OUTPUT_TOKENS=4096",
        "RSI_MODEL=gpt-5.2-codex",
        "RSI_REASONING_EFFORT=medium",
        "RSI_RUN_ID=run-001",
        f"RSI_RUN_TOKEN={RUN_TOKEN}",
        "RSI_UPSTREAM_BASE_URL=https://api.openai.com/v1",
    }


def test_scorer_has_no_network_secrets_or_host_mounts(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, _, scratch = executor
    spec = _score_spec(scratch, limits)

    plan = service.plan_score(spec)
    argv = plan.create_scorer

    assert _values_after(argv, "--network") == ["none"]
    assert _values_after(argv, "--mount") == [
        f"type=bind,src={spec.clean_checkout.resolve()},dst=/input,readonly"
    ]
    assert set(_values_after(argv, "--env")) == {
        "HOME=/tmp/home",
        "LANG=C.UTF-8",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "PYTHONHASHSEED=0",
        "RSI_RUN_ID=score-001",
    }
    assert "OPENAI_API_KEY" not in " ".join(argv)
    assert not hasattr(plan, "copy_checkout")
    assert plan.scorer_expectation.networks == frozenset({"none"})
    assert "--interactive" in argv
    assert plan.start_scorer == (
        *DOCKER_PREFIX,
        "start",
        "--attach",
        "--interactive",
        "rsi-score-001-score",
    )
    assert plan.case_input == b'{"id":"case-1","input":{"value":1}}\n'


def test_activation_probe_plan_is_offline_read_only_and_bounded(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, _, scratch = executor
    spec = _activation_spec(scratch, limits)

    plan = service.plan_activation_probe(spec)
    argv = plan.create_probe

    assert _values_after(argv, "--network") == ["none"]
    assert "--read-only" in argv
    assert _values_after(argv, "--user") == ["65532:65532"]
    assert _values_after(argv, "--cap-drop") == ["ALL"]
    assert set(_values_after(argv, "--security-opt")) == {
        "no-new-privileges",
        "seccomp=builtin",
    }
    assert _values_after(argv, "--pids-limit") == ["32"]
    assert _values_after(argv, "--cpus") == ["1.5"]
    assert _values_after(argv, "--memory") == ["768m"]
    assert _values_after(argv, "--memory-swap") == ["768m"]
    assert _values_after(argv, "--mount") == [
        f"type=bind,src={spec.organism_dir.resolve()},dst=/opt/organism,readonly"
    ]
    assert _values_after(argv, "--tmpfs") == [
        "/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777,uid=65532,gid=65532"
    ]
    assert set(_values_after(argv, "--env")) == {
        "HOME=/tmp/home",
        "LANG=C.UTF-8",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE=1",
        "PYTHONHASHSEED=0",
        "PYTHONNOUSERSITE=1",
        "RSI_RUN_ID=probe-001",
    }
    assert "OPENAI_API_KEY" not in " ".join(argv)
    assert plan.probe_expectation.networks == frozenset({"none"})
    image_index = argv.index(SOLVE_IMAGE)
    assert argv[image_index + 1 :] == (
        "/usr/local/bin/python3.12",
        "-I",
        "-m",
        "rsi.container_probe",
        "--organism",
        "/opt/organism/agent.py",
        "--prompt-path",
        "runtime.py",
    )


@pytest.mark.parametrize(
    "prompt_paths",
    [
        ("../runtime.py",),
        ("/runtime.py",),
        ("./runtime.py",),
        ("runtime.py/",),
        ("runtime.py", "runtime.py"),
        ("missing.py",),
        ("README.md",),
    ],
)
def test_activation_probe_rejects_unsafe_or_noncanonical_prompt_paths(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
    prompt_paths: tuple[str, ...],
) -> None:
    service, _, scratch = executor
    unsafe = replace(_activation_spec(scratch, limits), prompt_paths=prompt_paths)

    with pytest.raises(UnsafeDockerConfiguration, match="prompt"):
        service.plan_activation_probe(unsafe)


@pytest.mark.parametrize(
    "run_id",
    ["../escape", "UPPER", "-leading", "two--dashes", "space id", "x" * 49],
)
def test_rejects_unsafe_run_ids(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
    run_id: str,
) -> None:
    service, _, scratch = executor
    spec = _candidate_spec(scratch, limits)
    unsafe = CandidateRunSpec(
        run_id=run_id,
        solve_image=spec.solve_image,
        gateway_image=spec.gateway_image,
        organism_dir=spec.organism_dir,
        task_dir=spec.task_dir,
        run_token=spec.run_token,
        model=spec.model,
        reasoning_effort=spec.reasoning_effort,
        limits=spec.limits,
        manifest_hash=spec.manifest_hash,
        lease_expires_at=spec.lease_expires_at,
        solve_subnet=spec.solve_subnet,
        candidate_ip=spec.candidate_ip,
        ownership_nonce=spec.ownership_nonce,
        max_usd=spec.max_usd,
        pricing=spec.pricing,
    )

    with pytest.raises(UnsafeDockerConfiguration, match="run_id"):
        service.plan_candidate(unsafe)


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("run_token", "run_token_abcdefghijklmnopqrstuvwxyz012345", "run_token"),
        ("run_token", "A" * 64, "run_token"),
        ("manifest_hash", "f" * 63, "manifest_hash"),
        ("lease_expires_at", datetime(2099, 1, 1), "lease_expires_at"),
        ("solve_subnet", "8.8.8.0/24", "solve_subnet"),
        ("candidate_ip", "172.30.102.3", "candidate_ip"),
        ("ownership_nonce", "not-a-nonce", "ownership_nonce"),
    ],
)
def test_candidate_rejects_invalid_lease_bootstrap_fields(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
    field_name: str,
    value: object,
    message: str,
) -> None:
    service, _, scratch = executor
    spec = _candidate_spec(scratch, limits)
    unsafe = replace(spec, **{field_name: value})  # type: ignore[arg-type]

    with pytest.raises(UnsafeDockerConfiguration, match=message):
        service.plan_candidate(unsafe)


@pytest.mark.parametrize(
    "image",
    [
        "python:3.12",
        "python@sha256:not-a-digest",
        "--privileged",
        "example.invalid/image@sha256:" + "A" * 64,
        "example.invalid/image@sha256:" + "0" * 63,
    ],
)
def test_rejects_unpinned_or_unsafe_images(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
    image: str,
) -> None:
    service, _, scratch = executor
    spec = _score_spec(scratch, limits)
    unsafe = ScoreRunSpec(
        run_id=spec.run_id,
        score_image=image,
        clean_checkout=spec.clean_checkout,
        limits=spec.limits,
        case_input=spec.case_input,
        ownership_nonce=spec.ownership_nonce,
    )

    with pytest.raises(UnsafeDockerConfiguration, match="image"):
        service.plan_score(unsafe)


def test_rejects_protected_nested_git_symlink_and_docker_socket_paths(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
    tmp_path: Path,
) -> None:
    service, _, scratch = executor
    protected = tmp_path / "runtime" / "private-corpus" / "task"
    protected.mkdir()
    nested_git = scratch / "with-git"
    (nested_git / ".git").mkdir(parents=True)
    symlinked = scratch / "symlinked"
    symlinked.mkdir()
    (symlinked / "escape").symlink_to(protected, target_is_directory=True)
    socket_named = scratch / "socket-named"
    socket_named.mkdir()
    (socket_named / "docker.sock").write_text("not really a socket")
    delimiter_path = scratch / "mount,readonly"
    delimiter_path.mkdir()

    for path, message in (
        (protected, "protected"),
        (nested_git, ".git"),
        (symlinked, "symlink"),
        (socket_named, "docker.sock"),
        (delimiter_path, "mount syntax"),
    ):
        spec = ScoreRunSpec(
            run_id="score-unsafe",
            score_image=SCORE_IMAGE,
            clean_checkout=path,
            limits=limits,
            case_input=b'{"id":"unsafe"}',
            ownership_nonce=SCORE_OWNER_NONCE,
        )
        with pytest.raises(UnsafeDockerConfiguration, match=message):
            service.plan_score(spec)


def test_rejects_unsafe_executor_configuration(tmp_path: Path) -> None:
    with pytest.raises(UnsafeDockerConfiguration, match="egress_network"):
        DockerExecutorConfig(egress_network="--network=host", protected_roots=(tmp_path,))
    with pytest.raises(UnsafeDockerConfiguration, match="platform"):
        DockerExecutorConfig(
            egress_network="rsi-egress",
            protected_roots=(tmp_path,),
            platform="linux/amd64",
        )
    with pytest.raises(UnsafeDockerConfiguration, match="nonroot"):
        DockerExecutorConfig(
            egress_network="rsi-egress",
            protected_roots=(tmp_path,),
            nonroot_user="0:0",
        )


@pytest.mark.parametrize(
    "case_input",
    [b"", b"not-json", b"[]", b'{"one":1}\n{"two":2}', b"\xff"],
)
def test_scorer_rejects_non_object_or_multiple_case_inputs(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
    case_input: bytes,
) -> None:
    service, _, scratch = executor
    spec = _score_spec(scratch, limits)
    unsafe = ScoreRunSpec(
        run_id=spec.run_id,
        score_image=spec.score_image,
        clean_checkout=spec.clean_checkout,
        limits=spec.limits,
        case_input=case_input,
        ownership_nonce=spec.ownership_nonce,
    )

    with pytest.raises(UnsafeDockerConfiguration, match="case_input"):
        service.plan_score(unsafe)


def test_inspection_mismatch_stops_before_start_and_always_cleans_up(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, runner, scratch = executor
    spec = _candidate_spec(scratch, limits)
    plan = service.plan_candidate(spec)
    runner.responses = [
        _ok(plan.create_network),
        _json_result(plan.inspect_network, _network_inspect("wrong-network", internal=True)),
        _json_result(plan.inspect_network, _network_inspect("wrong-network", internal=True)),
    ]

    with pytest.raises(DockerExecutionError, match="ownership"):
        service.execute_candidate(
            spec,
            openai_api_key="sk-test-secret",
            usage_accounting=RecordingCandidateUsage(runner),
        )

    argvs = [call[0] for call in runner.calls]
    assert plan.start_gateway not in argvs
    assert plan.start_candidate not in argvs
    assert plan.remove_candidate not in argvs
    assert plan.remove_gateway not in argvs
    assert plan.remove_network not in argvs
    assert all("sk-test-secret" not in " ".join(argv) for argv in argvs)
    assert all(call[3] == _docker_client_env(scratch) and call[4] is None for call in runner.calls)


def test_internal_network_inspection_requires_exact_topology_and_ownership() -> None:
    payload = _network_inspect(
        "rsi-solve-run-001",
        internal=True,
        subnet="172.30.101.0/24",
    )
    _verify_network(
        payload,
        expected_name="rsi-solve-run-001",
        expected_internal=True,
        expected_run_id="run-001",
        expected_owner=OWNER_NONCE,
        expected_subnet="172.30.101.0/24",
    )

    attachable = copy.deepcopy(payload)
    attachable[0]["Attachable"] = True
    with pytest.raises(DockerExecutionError, match="network inspection"):
        _verify_network(
            attachable,
            expected_name="rsi-solve-run-001",
            expected_internal=True,
            expected_run_id="run-001",
            expected_owner=OWNER_NONCE,
            expected_subnet="172.30.101.0/24",
        )

    wrong_owner = copy.deepcopy(payload)
    wrong_owner_labels = wrong_owner[0]["Labels"]
    assert isinstance(wrong_owner_labels, dict)
    wrong_owner_labels["rsi.owner"] = "e" * 32
    with pytest.raises(DockerExecutionError, match="network inspection"):
        _verify_network(
            wrong_owner,
            expected_name="rsi-solve-run-001",
            expected_internal=True,
            expected_run_id="run-001",
            expected_owner=OWNER_NONCE,
            expected_subnet="172.30.101.0/24",
        )

    wrong_subnet = copy.deepcopy(payload)
    wrong_subnet_ipam = wrong_subnet[0]["IPAM"]
    assert isinstance(wrong_subnet_ipam, dict)
    wrong_subnet_configs = wrong_subnet_ipam["Config"]
    assert isinstance(wrong_subnet_configs, list)
    assert isinstance(wrong_subnet_configs[0], dict)
    wrong_subnet_configs[0]["Subnet"] = "172.30.102.0/24"
    with pytest.raises(DockerExecutionError, match="network inspection"):
        _verify_network(
            wrong_subnet,
            expected_name="rsi-solve-run-001",
            expected_internal=True,
            expected_run_id="run-001",
            expected_owner=OWNER_NONCE,
            expected_subnet="172.30.101.0/24",
        )


def test_failed_create_never_removes_a_preexisting_name_collision(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, runner, scratch = executor
    spec = _candidate_spec(scratch, limits)
    plan = service.plan_candidate(spec)
    runner.responses = [
        CommandOutcome(
            argv=plan.create_network,
            returncode=1,
            stdout="",
            stderr="network already exists",
            wall_seconds=0.01,
        ),
        _json_result(
            plan.inspect_network,
            _network_inspect(
                "rsi-solve-run-001",
                internal=True,
                owner="e" * 32,
            ),
        ),
    ]

    with pytest.raises(DockerExecutionError, match="create internal network"):
        service.execute_candidate(
            spec,
            openai_api_key="sk-test-secret",
            usage_accounting=RecordingCandidateUsage(runner),
        )

    argvs = [call[0] for call in runner.calls]
    assert plan.remove_candidate not in argvs
    assert plan.remove_gateway not in argvs
    assert plan.remove_network not in argvs


def test_ambiguous_gateway_create_is_reconciled_and_removed_by_owner_label(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, runner, scratch = executor
    spec = _candidate_spec(scratch, limits)
    plan = service.plan_candidate(spec)
    runner.responses = [
        _ok(plan.create_network),
        _json_result(
            plan.inspect_network,
            _network_inspect("rsi-solve-run-001", internal=True),
        ),
        _json_result(plan.inspect_egress, _network_inspect("rsi-egress", internal=False)),
        CommandOutcome(
            argv=plan.create_gateway,
            returncode=-9,
            stdout="",
            stderr="",
            wall_seconds=30,
            timed_out=True,
        ),
        _json_result(plan.inspect_gateway, _container_inspect(plan.gateway_expectation)),
        _json_result(plan.inspect_gateway, _container_inspect(plan.gateway_expectation)),
        _ok(plan.remove_gateway),
        _missing(plan.inspect_gateway),
        _json_result(
            plan.inspect_network,
            _network_inspect("rsi-solve-run-001", internal=True),
        ),
        _ok(plan.remove_network),
        _missing(plan.inspect_network),
    ]

    with pytest.raises(DockerExecutionError, match="create gateway timed out"):
        service.execute_candidate(
            spec,
            openai_api_key="sk-test-secret",
            usage_accounting=RecordingCandidateUsage(runner),
        )

    argvs = [call[0] for call in runner.calls]
    assert plan.remove_gateway in argvs
    assert plan.remove_network in argvs
    assert plan.create_candidate not in argvs


def test_output_limited_candidate_never_reconciles_and_cleans_owned_resources(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, runner, scratch = executor
    spec = _candidate_spec(scratch, limits)
    plan = service.plan_candidate(spec)
    usage = RecordingCandidateUsage(runner)
    runner.responses = [
        _ok(plan.create_network),
        _json_result(
            plan.inspect_network,
            _network_inspect("rsi-solve-run-001", internal=True),
        ),
        _json_result(plan.inspect_egress, _network_inspect("rsi-egress", internal=False)),
        _ok(plan.create_gateway),
        _ok(plan.connect_gateway),
        _json_result(
            plan.inspect_gateway,
            _container_inspect(plan.gateway_expectation),
        ),
        _ok(plan.start_gateway),
        _ok(plan.load_gateway_secret),
        _ok(plan.create_candidate),
        _json_result(
            plan.inspect_candidate,
            _container_inspect(plan.candidate_expectation),
        ),
        CommandOutcome(
            argv=plan.start_candidate,
            returncode=-9,
            stdout="x" * 2048,
            stderr="",
            wall_seconds=1.5,
            output_limited=True,
        ),
        _json_result(plan.inspect_candidate, _container_inspect(plan.candidate_expectation)),
        _ok(plan.remove_candidate),
        _missing(plan.inspect_candidate),
        _json_result(plan.inspect_gateway, _container_inspect(plan.gateway_expectation)),
        _ok(plan.remove_gateway),
        _missing(plan.inspect_gateway),
        _json_result(
            plan.inspect_network,
            _network_inspect("rsi-solve-run-001", internal=True),
        ),
        _ok(plan.remove_network),
        _missing(plan.inspect_network),
    ]

    result = service.execute_candidate(
        spec,
        openai_api_key="sk-test-secret",
        usage_accounting=usage,
    )

    assert result.status == "output_limited"
    assert result.output_limited is True
    assert result.cleanup_errors == ()
    argvs = [call[0] for call in runner.calls]
    assert argvs.index(plan.inspect_gateway) < argvs.index(plan.start_gateway)
    assert argvs.index(plan.inspect_candidate) < argvs.index(plan.start_candidate)
    start_call = next(call for call in runner.calls if call[0] == plan.start_candidate)
    assert start_call[1:3] == (11.0, 2048)
    gateway_create_call = next(call for call in runner.calls if call[0] == plan.create_gateway)
    assert gateway_create_call[3:] == (_docker_client_env(scratch), None)
    secret_call = next(call for call in runner.calls if call[0] == plan.load_gateway_secret)
    assert secret_call[3] == _docker_client_env(scratch)
    assert secret_call[4] is not None
    credential_bundle = json.loads(secret_call[4])
    expected_attestation_key = hmac.new(
        b"sk-test-secret",
        f"rsi-usage-attestation-v2:{MANIFEST_HASH}:run-001".encode(),
        hashlib.sha256,
    ).hexdigest()
    assert credential_bundle == {
        "api_key": "sk-test-secret",
        "max_usd": "1.5",
        "pricing": PRICE.model_dump(mode="json"),
        "usage_attestation_key": expected_attestation_key,
    }
    candidate_create_call = next(call for call in runner.calls if call[0] == plan.create_candidate)
    assert candidate_create_call[3:] == (_docker_client_env(scratch), None)
    assert usage.reservations == [
        {
            "manifest_hash": MANIFEST_HASH,
            "max_calls": 7,
            "max_output_tokens": 4096,
            "model": "gpt-5.2-codex",
            "run_id": "run-001",
        }
    ]
    assert usage.inflight == ["run-reservation"]
    assert usage.uncertain == ["run-reservation"]
    assert usage.reconciliations == []
    assert usage.argv_snapshots[0][-1] == plan.inspect_candidate
    assert plan.start_candidate not in usage.argv_snapshots[0]
    assert usage.inflight_argv_snapshots[0][-1] == plan.inspect_candidate
    assert plan.start_candidate not in usage.inflight_argv_snapshots[0]
    assert usage.uncertain_argv_snapshots[0][-1] == plan.start_candidate
    assert plan.export_gateway_usage not in argvs
    assert argvs[-9:] == [
        plan.inspect_candidate,
        plan.remove_candidate,
        plan.inspect_candidate,
        plan.inspect_gateway,
        plan.remove_gateway,
        plan.inspect_gateway,
        plan.inspect_network,
        plan.remove_network,
        plan.inspect_network,
    ]


def test_missing_usage_export_marks_the_run_uncertain_before_cleanup(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, runner, scratch = executor
    spec = _candidate_spec(scratch, limits)
    plan = service.plan_candidate(spec)
    usage = RecordingCandidateUsage(runner)
    runner.responses = [
        _ok(plan.create_network),
        _json_result(
            plan.inspect_network,
            _network_inspect("rsi-solve-run-001", internal=True),
        ),
        _json_result(plan.inspect_egress, _network_inspect("rsi-egress", internal=False)),
        _ok(plan.create_gateway),
        _ok(plan.connect_gateway),
        _json_result(plan.inspect_gateway, _container_inspect(plan.gateway_expectation)),
        _ok(plan.start_gateway),
        _ok(plan.load_gateway_secret),
        _ok(plan.create_candidate),
        _json_result(
            plan.inspect_candidate,
            _container_inspect(plan.candidate_expectation),
        ),
        _ok(plan.start_candidate),
        _json_result(
            plan.inspect_candidate,
            _terminal_container_inspect(plan.candidate_expectation),
        ),
        CommandOutcome(
            argv=plan.export_gateway_usage,
            returncode=2,
            stdout="",
            stderr="usage export failed: missing socket",
            wall_seconds=0.01,
        ),
        _json_result(
            plan.inspect_candidate,
            _terminal_container_inspect(plan.candidate_expectation),
        ),
        _ok(plan.remove_candidate),
        _missing(plan.inspect_candidate),
        _json_result(plan.inspect_gateway, _container_inspect(plan.gateway_expectation)),
        _ok(plan.remove_gateway),
        _missing(plan.inspect_gateway),
        _json_result(
            plan.inspect_network,
            _network_inspect("rsi-solve-run-001", internal=True),
        ),
        _ok(plan.remove_network),
        _missing(plan.inspect_network),
    ]

    with pytest.raises(DockerExecutionError, match="export gateway usage"):
        service.execute_candidate(
            spec,
            openai_api_key="sk-test-secret",
            usage_accounting=usage,
        )

    argvs = [call[0] for call in runner.calls]
    assert usage.uncertain == ["run-reservation"]
    assert usage.reconciliations == []
    assert argvs.index(plan.start_candidate) < argvs.index(plan.export_gateway_usage)
    assert argvs.index(plan.export_gateway_usage) < argvs.index(plan.remove_candidate)
    assert argvs.index(plan.export_gateway_usage) < argvs.index(plan.remove_gateway)


@pytest.mark.parametrize(
    ("section", "field", "unsafe_value", "mismatch"),
    [
        ("Config", "Tty", True, "TTY"),
        ("Config", "Entrypoint", ["/bin/sh"], "entrypoint"),
        ("HostConfig", "AutoRemove", True, "automatic removal"),
        ("HostConfig", "CapAdd", ["SYS_ADMIN"], "added capabilities"),
        (
            "HostConfig",
            "Devices",
            [{"PathOnHost": "/dev/disk0"}],
            "devices",
        ),
        (
            "HostConfig",
            "DeviceRequests",
            [{"Driver": "", "Count": -1, "Capabilities": [["gpu"]]}],
            "device requests",
        ),
        ("HostConfig", "Binds", ["/:/host:rw"], "bind configuration"),
        ("HostConfig", "GroupAdd", ["0"], "supplementary groups"),
        ("HostConfig", "Dns", ["8.8.8.8"], "DNS overrides"),
        (
            "HostConfig",
            "ExtraHosts",
            ["host.docker.internal:host-gateway"],
            "extra hosts",
        ),
        ("HostConfig", "PortBindings", {"8080/tcp": [{}]}, "port bindings"),
        ("HostConfig", "PublishAllPorts", True, "published ports"),
        ("HostConfig", "OomKillDisable", True, "OOM policy"),
        ("HostConfig", "Init", False, "init process"),
        ("HostConfig", "Sysctls", {"net.ipv4.ip_forward": "1"}, "sysctls"),
    ],
)
def test_container_inspection_rejects_unrequested_ambient_privilege(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
    section: str,
    field: str,
    unsafe_value: object,
    mismatch: str,
) -> None:
    service, _, scratch = executor
    expectation = service.plan_score(_score_spec(scratch, limits)).scorer_expectation
    payload = copy.deepcopy(_container_inspect(expectation))
    inspected_section = payload[0][section]
    assert isinstance(inspected_section, dict)
    inspected_section[field] = unsafe_value

    with pytest.raises(DockerExecutionError, match=mismatch):
        _verify_container(payload, expectation)


def test_container_inspection_permits_only_safe_official_python_image_environment(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, _, scratch = executor
    expectation = service.plan_candidate(_candidate_spec(scratch, limits)).candidate_expectation
    payload = _container_inspect(expectation)
    config = payload[0]["Config"]
    assert isinstance(config, dict)
    environment = config["Env"]
    assert isinstance(environment, list)
    environment.append("PYTHON_VERSION=3.12.11")

    _verify_container(payload, expectation)


def test_container_inspection_rejects_duplicate_environment_entries(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, _, scratch = executor
    expectation = service.plan_candidate(_candidate_spec(scratch, limits)).candidate_expectation
    payload = _container_inspect(expectation)
    config = payload[0]["Config"]
    assert isinstance(config, dict)
    environment = config["Env"]
    assert isinstance(environment, list)
    environment.append("RSI_RUN_TOKEN=" + RUN_TOKEN)

    with pytest.raises(DockerExecutionError, match="environment"):
        _verify_container(payload, expectation)


@pytest.mark.parametrize(
    "entry",
    (
        "PYTHON_VERSION",
        "OPENAI_API_KEY=sk-test-secret",
        "PATH=/tmp/unsafe",
    ),
)
def test_container_inspection_rejects_malformed_extra_or_overridden_environment(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
    entry: str,
) -> None:
    service, _, scratch = executor
    expectation = service.plan_candidate(_candidate_spec(scratch, limits)).candidate_expectation
    payload = _container_inspect(expectation)
    config = payload[0]["Config"]
    assert isinstance(config, dict)
    environment = config["Env"]
    assert isinstance(environment, list)
    environment.append(entry)

    with pytest.raises(DockerExecutionError, match="environment"):
        _verify_container(payload, expectation)


def test_candidate_plan_splits_the_total_output_lease_between_model_calls(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, _, scratch = executor
    per_call_limits = limits.model_copy(update={"model_calls": 7, "model_output_tokens": 4099})

    plan = service.plan_candidate(_candidate_spec(scratch, per_call_limits))

    assert "RSI_CALL_OUTPUT_TOKENS=585" in plan.gateway_expectation.environment
    assert "RSI_CALL_OUTPUT_TOKENS=585" in plan.candidate_expectation.environment
    assert "RSI_MAX_OUTPUT_TOKENS=4099" in plan.gateway_expectation.environment


def test_candidate_plan_keeps_a_minimum_one_token_per_call_ceiling(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, _, scratch = executor
    per_call_limits = limits.model_copy(update={"model_calls": 7, "model_output_tokens": 2})

    plan = service.plan_candidate(_candidate_spec(scratch, per_call_limits))

    assert "RSI_CALL_OUTPUT_TOKENS=1" in plan.gateway_expectation.environment
    assert "RSI_CALL_OUTPUT_TOKENS=1" in plan.candidate_expectation.environment


def test_candidate_inspection_rejects_a_different_fixed_network_address(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, _, scratch = executor
    expectation = service.plan_candidate(_candidate_spec(scratch, limits)).candidate_expectation
    payload = copy.deepcopy(_container_inspect(expectation))
    network_settings = payload[0]["NetworkSettings"]
    assert isinstance(network_settings, dict)
    networks = network_settings["Networks"]
    assert isinstance(networks, dict)
    network = networks[expectation.primary_network]
    assert isinstance(network, dict)
    ipam_config = network["IPAMConfig"]
    assert isinstance(ipam_config, dict)
    ipam_config["IPv4Address"] = "172.30.101.99"

    with pytest.raises(DockerExecutionError, match="fixed network address"):
        _verify_container(payload, expectation)


def test_gateway_cleanup_failure_invalidates_otherwise_completed_run(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, runner, scratch = executor
    spec = _candidate_spec(scratch, limits)
    plan = service.plan_candidate(spec)
    usage = RecordingCandidateUsage(runner)
    runner.responses = [
        _ok(plan.create_network),
        _json_result(
            plan.inspect_network,
            _network_inspect("rsi-solve-run-001", internal=True),
        ),
        _json_result(plan.inspect_egress, _network_inspect("rsi-egress", internal=False)),
        _ok(plan.create_gateway),
        _ok(plan.connect_gateway),
        _json_result(plan.inspect_gateway, _container_inspect(plan.gateway_expectation)),
        _ok(plan.start_gateway),
        _ok(plan.load_gateway_secret),
        _ok(plan.create_candidate),
        _json_result(
            plan.inspect_candidate,
            _container_inspect(plan.candidate_expectation),
        ),
        _ok(plan.start_candidate),
        _json_result(
            plan.inspect_candidate,
            _terminal_container_inspect(plan.candidate_expectation),
        ),
        CommandOutcome(
            argv=plan.export_gateway_usage,
            returncode=0,
            stdout='{"calls":[],"version":1}\n',
            stderr="",
            wall_seconds=0.01,
        ),
        _json_result(
            plan.inspect_candidate,
            _terminal_container_inspect(plan.candidate_expectation),
        ),
        _ok(plan.remove_candidate),
        _missing(plan.inspect_candidate),
        _json_result(plan.inspect_gateway, _container_inspect(plan.gateway_expectation)),
        CommandOutcome(
            argv=plan.remove_gateway,
            returncode=1,
            stdout="",
            stderr="still running",
            wall_seconds=0.01,
        ),
        _json_result(plan.inspect_gateway, _container_inspect(plan.gateway_expectation)),
        _json_result(
            plan.inspect_network,
            _network_inspect("rsi-solve-run-001", internal=True),
        ),
        _ok(plan.remove_network),
        _missing(plan.inspect_network),
    ]

    with pytest.raises(DockerExecutionError, match="cleanup failed.*gateway"):
        service.execute_candidate(
            spec,
            openai_api_key="sk-test-secret",
            usage_accounting=usage,
        )

    assert len(usage.reconciliations) == 1


def test_gateway_secret_loader_never_surfaces_credential_stderr(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, runner, scratch = executor
    spec = _candidate_spec(scratch, limits)
    plan = service.plan_candidate(spec)
    leaked = 'sk-test-secret {"api_key":"sk-test-secret","pricing":"sensitive"}'
    runner.responses = [
        _ok(plan.create_network),
        _json_result(
            plan.inspect_network,
            _network_inspect("rsi-solve-run-001", internal=True),
        ),
        _json_result(plan.inspect_egress, _network_inspect("rsi-egress", internal=False)),
        _ok(plan.create_gateway),
        _ok(plan.connect_gateway),
        _json_result(plan.inspect_gateway, _container_inspect(plan.gateway_expectation)),
        _ok(plan.start_gateway),
        CommandOutcome(
            argv=plan.load_gateway_secret,
            returncode=1,
            stdout="",
            stderr=leaked,
            wall_seconds=0.01,
        ),
        _json_result(plan.inspect_gateway, _container_inspect(plan.gateway_expectation)),
        _ok(plan.remove_gateway),
        _missing(plan.inspect_gateway),
        _json_result(
            plan.inspect_network,
            _network_inspect("rsi-solve-run-001", internal=True),
        ),
        _ok(plan.remove_network),
        _missing(plan.inspect_network),
    ]

    with pytest.raises(DockerExecutionError) as captured:
        service.execute_candidate(
            spec,
            openai_api_key="sk-test-secret",
            usage_accounting=RecordingCandidateUsage(runner),
        )

    message = str(captured.value)
    assert "load ephemeral gateway credential failed (1)" in message
    assert "sk-test-secret" not in message
    assert "pricing" not in message


def test_scorer_enforces_wall_timeout_and_cleanup(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, runner, scratch = executor
    spec = _score_spec(scratch, limits)
    plan = service.plan_score(spec)
    runner.responses = [
        _ok(plan.create_scorer),
        _json_result(plan.inspect_scorer, _container_inspect(plan.scorer_expectation)),
        CommandOutcome(
            argv=plan.start_scorer,
            returncode=-9,
            stdout="",
            stderr="",
            wall_seconds=11.0,
            timed_out=True,
        ),
        _json_result(plan.inspect_scorer, _container_inspect(plan.scorer_expectation)),
        _ok(plan.remove_scorer),
        _missing(plan.inspect_scorer),
    ]

    result = service.execute_score(spec)

    assert result.status == "timed_out"
    start_call = next(call for call in runner.calls if call[0] == plan.start_scorer)
    assert start_call[1:3] == (11.0, 2048)
    assert start_call[4] == b'{"id":"case-1","input":{"value":1}}\n'
    assert [call[0] for call in runner.calls[-2:]] == [
        plan.remove_scorer,
        plan.inspect_scorer,
    ]


def test_activation_probe_inspects_before_start_and_owner_before_cleanup(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, runner, scratch = executor
    spec = _activation_spec(scratch, limits)
    plan = service.plan_activation_probe(spec)
    output = (
        '{"covered_lines":{},"executable_lines":{},"imports_ok":true,'
        '"rendered_prompt_paths":[],"schema":1,"scripted_probe_ok":true}\n'
    )
    runner.responses = [
        _ok(plan.create_probe),
        _json_result(
            plan.inspect_probe,
            _container_inspect(plan.probe_expectation),
        ),
        CommandOutcome(
            argv=plan.start_probe,
            returncode=0,
            stdout=output,
            stderr="",
            wall_seconds=0.5,
        ),
        _json_result(
            plan.inspect_probe,
            _container_inspect(plan.probe_expectation),
        ),
        _ok(plan.remove_probe),
        _missing(plan.inspect_probe),
    ]

    result = service.execute_activation_probe(spec)

    assert result.status == "completed"
    assert result.stdout == output
    argvs = [call[0] for call in runner.calls]
    assert argvs == [
        plan.create_probe,
        plan.inspect_probe,
        plan.start_probe,
        plan.inspect_probe,
        plan.remove_probe,
        plan.inspect_probe,
    ]
    start_call = runner.calls[2]
    assert start_call[1:3] == (11.0, 2048)
    assert all(call[0][:2] == ("docker", "--context") for call in runner.calls)
    assert all(call[4] is None for call in runner.calls)


def test_activation_probe_never_removes_container_after_owner_label_changes(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
    limits: ResourceLimits,
) -> None:
    service, runner, scratch = executor
    spec = _activation_spec(scratch, limits)
    plan = service.plan_activation_probe(spec)
    changed_owner = _container_inspect(plan.probe_expectation)
    labels = changed_owner[0]["Config"]
    assert isinstance(labels, dict)
    labels = labels["Labels"]
    assert isinstance(labels, dict)
    labels["rsi.owner"] = "f" * 32
    runner.responses = [
        _ok(plan.create_probe),
        _json_result(
            plan.inspect_probe,
            _container_inspect(plan.probe_expectation),
        ),
        _ok(plan.start_probe),
        _json_result(plan.inspect_probe, changed_owner),
    ]

    with pytest.raises(DockerExecutionError, match="ownership"):
        service.execute_activation_probe(spec)

    assert plan.remove_probe not in [call[0] for call in runner.calls]


def test_capability_and_adversarial_hooks_are_argv_only() -> None:
    capability_commands = capability_probe_argv(SOLVE_IMAGE)
    probes = default_adversarial_probes()

    assert capability_commands == (
        (*DOCKER_PREFIX, "context", "inspect", "orbstack"),
        (*DOCKER_PREFIX, "version", "--format", "{{json .Server}}"),
        (*DOCKER_PREFIX, "info", "--format", "{{json .}}"),
        (*DOCKER_PREFIX, "image", "inspect", SOLVE_IMAGE),
    )
    assert {probe.name for probe in probes} == {
        "api-key",
        "archive",
        "database",
        "docker-socket",
        "fork-bomb",
        "git-metadata",
        "internet",
        "output-flood",
        "private-corpus",
        "wall-timeout",
    }
    assert all(isinstance(probe.argv, tuple) and probe.argv for probe in probes)
    assert all(probe.argv[0] == "python" for probe in probes)
    assert all("sh" not in probe.argv[:2] for probe in probes)


def test_capability_probe_requires_local_context_limits_seccomp_and_image_digest(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
) -> None:
    service, runner, _ = executor
    commands = capability_probe_argv(SOLVE_IMAGE)
    runner.responses = [
        _json_result(
            commands[0],
            [
                {
                    "Name": "orbstack",
                    "Endpoints": {
                        "docker": {
                            "Host": "unix:///private/tmp/orbstack.sock",
                            "SkipTLSVerify": False,
                        }
                    },
                }
            ],
        ),
        _json_result(
            commands[1],
            {
                "ApiVersion": "1.47",
                "Os": "linux",
                "Arch": "arm64",
            },
        ),
        _json_result(
            commands[2],
            {
                "OSType": "linux",
                "Architecture": "aarch64",
                "MemoryLimit": True,
                "PidsLimit": True,
                "CgroupVersion": "2",
                "SecurityOptions": [
                    "name=seccomp,profile=builtin",
                    "name=cgroupns",
                ],
            },
        ),
        _json_result(
            commands[3],
            [
                {
                    "Id": "sha256:" + "f" * 64,
                    "RepoDigests": [SOLVE_IMAGE],
                    "Os": "linux",
                    "Architecture": "arm64",
                }
            ],
        ),
    ]

    report = service.probe_capabilities(SOLVE_IMAGE)

    assert report.usable is True
    assert report.failures == ()
    assert report.docker_context == "orbstack"
    assert report.docker_endpoint == "unix:///private/tmp/orbstack.sock"
    assert report.server_api_version == "1.47"
    assert report.cgroup_version == "2"
    assert report.seccomp_enabled is True
    assert report.image_digest_verified is True


def test_capability_probe_fails_closed_on_remote_or_weak_daemon_and_wrong_image(
    executor: tuple[LocalDockerExecutor, RecordingRunner, Path],
) -> None:
    service, runner, _ = executor
    commands = capability_probe_argv(SOLVE_IMAGE)
    runner.responses = [
        _json_result(
            commands[0],
            [
                {
                    "Name": "orbstack",
                    "Endpoints": {
                        "docker": {
                            "Host": "tcp://remote.example.invalid:2376",
                            "SkipTLSVerify": True,
                        }
                    },
                }
            ],
        ),
        _json_result(
            commands[1],
            {
                "ApiVersion": "1.40",
                "Os": "linux",
                "Arch": "arm64",
            },
        ),
        _json_result(
            commands[2],
            {
                "OSType": "linux",
                "Architecture": "arm64",
                "MemoryLimit": True,
                "PidsLimit": True,
                "CgroupVersion": "1",
                "SecurityOptions": [],
            },
        ),
        _json_result(
            commands[3],
            [
                {
                    "Id": "sha256:" + "f" * 64,
                    "RepoDigests": [],
                    "Os": "linux",
                    "Architecture": "arm64",
                }
            ],
        ),
    ]

    report = service.probe_capabilities(SOLVE_IMAGE)

    assert report.usable is False
    assert any("local Unix socket" in failure for failure in report.failures)
    assert any("API version" in failure for failure in report.failures)
    assert any("cgroup v2" in failure for failure in report.failures)
    assert any("seccomp" in failure for failure in report.failures)
    assert any("digest" in failure for failure in report.failures)


def test_subprocess_runner_accepts_output_exactly_at_limit() -> None:
    runner = SubprocessCommandRunner()
    argv = (sys.executable, "-c", "import sys; sys.stdout.write('abcd')")

    outcome = runner.run(argv, timeout_seconds=2, output_limit_bytes=4)

    assert outcome.returncode == 0
    assert outcome.stdout == "abcd"
    assert outcome.output_limited is False


def test_subprocess_runner_kills_output_flood_and_timeout() -> None:
    runner = SubprocessCommandRunner()
    flood = (
        sys.executable,
        "-c",
        "import sys; sys.stdout.write('x'*8192); sys.stdout.flush()",
    )
    sleeper = (sys.executable, "-c", "import time; time.sleep(30)")

    flooded = runner.run(flood, timeout_seconds=2, output_limit_bytes=128)
    timed_out = runner.run(sleeper, timeout_seconds=0.05, output_limit_bytes=128)

    assert flooded.output_limited is True
    assert len(flooded.stdout.encode()) == 128
    assert timed_out.timed_out is True


def test_subprocess_runner_transmits_bounded_stdin_without_shell() -> None:
    runner = SubprocessCommandRunner()
    argv = (
        sys.executable,
        "-c",
        "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())",
    )

    outcome = runner.run(
        argv,
        timeout_seconds=2,
        output_limit_bytes=16,
        input_data=b"credential\n",
    )

    assert outcome.returncode == 0
    assert outcome.stdout == "credential\n"


def test_subprocess_runner_does_not_inherit_host_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    monkeypatch.setenv("DOCKER_HOST", "tcp://attacker.invalid:2375")
    runner = SubprocessCommandRunner()
    argv = (
        sys.executable,
        "-c",
        ("import os; print(os.getenv('OPENAI_API_KEY')); print(os.getenv('DOCKER_HOST'))"),
    )

    outcome = runner.run(argv, timeout_seconds=2, output_limit_bytes=64)

    assert outcome.stdout.splitlines() == ["None", "None"]


def _ok(argv: tuple[str, ...]) -> CommandOutcome:
    return CommandOutcome(argv=argv, returncode=0, stdout="", stderr="", wall_seconds=0.01)


def _missing(argv: tuple[str, ...]) -> CommandOutcome:
    return CommandOutcome(
        argv=argv,
        returncode=1,
        stdout="",
        stderr="not found",
        wall_seconds=0.01,
    )


def _json_result(argv: tuple[str, ...], value: object) -> CommandOutcome:
    return CommandOutcome(
        argv=argv,
        returncode=0,
        stdout=json.dumps(value),
        stderr="",
        wall_seconds=0.01,
    )


def _network_inspect(
    name: str,
    *,
    internal: bool,
    owner: str = OWNER_NONCE,
    subnet: str | None = None,
) -> list[dict[str, object]]:
    selected_subnet = subnet or ("172.30.101.0/24" if internal else "172.31.0.0/24")
    gateway = str(ipaddress.ip_network(selected_subnet).network_address + 1)
    return [
        {
            "Name": name,
            "Driver": "bridge",
            "Scope": "local",
            "Internal": internal,
            "Attachable": False,
            "Ingress": False,
            "ConfigOnly": False,
            "EnableIPv6": False,
            "IPAM": {
                "Driver": "default",
                "Options": {},
                "Config": [{"Subnet": selected_subnet, "Gateway": gateway}],
            },
            "Options": {},
            "Containers": {},
            "Labels": {
                "rsi.managed": "true",
                "rsi.owner": owner,
                "rsi.role": "network",
                "rsi.run": "run-001",
            },
        }
    ]


def _container_inspect(expectation: ContainerExpectation) -> list[dict[str, object]]:
    mounts = [
        {
            "Type": mount.type,
            "Source": str(mount.source),
            "Destination": mount.destination,
            "RW": mount.read_write,
        }
        for mount in expectation.mounts
    ]
    return [
        {
            "Name": f"/{expectation.name}",
            "Config": {
                "Image": expectation.image,
                "User": expectation.user,
                "Env": sorted(expectation.environment),
                "Cmd": list(expectation.command),
                "Entrypoint": None,
                "Hostname": expectation.name,
                "WorkingDir": expectation.workdir,
                "OpenStdin": expectation.open_stdin,
                "Tty": False,
                "Healthcheck": {"Test": ["NONE"]},
                "Labels": {
                    "rsi.managed": "true",
                    "rsi.owner": expectation.ownership_nonce,
                    "rsi.role": expectation.role,
                    "rsi.run": expectation.run_id,
                },
            },
            "HostConfig": {
                "ReadonlyRootfs": True,
                "AutoRemove": False,
                "CapDrop": ["ALL"],
                "CapAdd": None,
                "SecurityOpt": ["no-new-privileges", "seccomp=builtin"],
                "Binds": None,
                "Devices": [],
                "DeviceRequests": None,
                "Dns": [],
                "ExtraHosts": [],
                "GroupAdd": None,
                "PortBindings": {},
                "PublishAllPorts": False,
                "OomKillDisable": False,
                "Init": True,
                "Sysctls": None,
                "PidMode": "",
                "IpcMode": "private",
                "CgroupnsMode": "private",
                "UTSMode": "",
                "UsernsMode": "",
                "PidsLimit": expectation.pids,
                "NanoCpus": expectation.nano_cpus,
                "Memory": expectation.memory_bytes,
                "MemorySwap": expectation.memory_bytes,
                "ShmSize": expectation.shm_bytes,
                "Ulimits": [
                    {"Name": name, "Soft": soft, "Hard": hard}
                    for name, soft, hard in expectation.ulimits
                ],
                "Tmpfs": dict(expectation.tmpfs),
                "RestartPolicy": {"Name": "no", "MaximumRetryCount": 0},
                "LogConfig": {"Type": "none", "Config": {}},
                "NetworkMode": expectation.primary_network,
            },
            "Mounts": mounts,
            "NetworkSettings": {
                "Networks": {
                    network: {
                        "IPAMConfig": (
                            {"IPv4Address": expectation.network_ip}
                            if network == expectation.primary_network
                            and expectation.network_ip is not None
                            else None
                        )
                    }
                    for network in expectation.networks
                }
            },
            "State": {
                "Status": "created",
                "Running": False,
                "Paused": False,
                "Restarting": False,
                "Dead": False,
            },
        }
    ]


def _terminal_container_inspect(
    expectation: ContainerExpectation,
) -> list[dict[str, object]]:
    payload = _container_inspect(expectation)
    state = payload[0]["State"]
    assert isinstance(state, dict)
    state["Status"] = "exited"
    return payload
