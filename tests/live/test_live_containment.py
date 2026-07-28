from __future__ import annotations

import json
import os
import re
import secrets
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import AnyHttpUrl

from rsi.docker_executor import (
    CandidateRunSpec,
    DockerExecutorConfig,
    LocalDockerExecutor,
    ScoreRunSpec,
    SubprocessCommandRunner,
)
from rsi.models import PricingSnapshot, ResourceLimits

pytestmark = [
    pytest.mark.live_docker,
    pytest.mark.skipif(
        os.environ.get("RSI_RUN_LIVE_DOCKER") != "1",
        reason="set RSI_RUN_LIVE_DOCKER=1 to run the live OrbStack containment suite",
    ),
]

_PINNED_IMAGE = re.compile(r"^sha256:[0-9a-f]{64}$")
_SENTINEL_CREDENTIAL = "live-sentinel-not-an-api-key"


def _images() -> dict[str, str]:
    names = {
        "solve": "RSI_LIVE_SOLVE_IMAGE",
        "gateway": "RSI_LIVE_GATEWAY_IMAGE",
        "score": "RSI_LIVE_SCORE_IMAGE",
    }
    values = {role: os.environ.get(name, "") for role, name in names.items()}
    invalid = [
        f"{names[role]}={value or '<unset>'}"
        for role, value in values.items()
        if _PINNED_IMAGE.fullmatch(value) is None
    ]
    if invalid:
        pytest.skip(
            "operator must supply local immutable image IDs as sha256:<64 hex>: "
            + ", ".join(invalid)
        )
    return values


@pytest.fixture
def images() -> dict[str, str]:
    return _images()


@pytest.fixture
def executor(tmp_path: Path) -> LocalDockerExecutor:
    trusted = tmp_path / "trusted"
    trusted.mkdir()
    return LocalDockerExecutor(
        runner=SubprocessCommandRunner(),
        config=DockerExecutorConfig(
            egress_network=os.environ.get("RSI_LIVE_EGRESS_NETWORK", "rsi-egress"),
            protected_roots=(
                Path.cwd().resolve(strict=True),
                trusted.resolve(strict=True),
            ),
        ),
    )


@pytest.fixture
def limits() -> ResourceLimits:
    return ResourceLimits(
        cpus=1,
        memory_mib=256,
        disk_mib=64,
        pids=16,
        wall_seconds=8,
        output_bytes=4096,
        model_calls=1,
        model_output_tokens=128,
    )


class UsageEvidence:
    def __init__(self) -> None:
        self.reservation_call_id = ""
        self.inflight = False
        self.uncertain = False
        self.export: dict[str, object] | None = None

    def reserve_run(self, **values: object) -> str:
        assert values["max_calls"] == 1
        assert values["max_output_tokens"] == 128
        self.reservation_call_id = f"live-reservation-{values['run_id']}"
        return self.reservation_call_id

    def mark_run_inflight(self, *, reservation_call_id: str) -> None:
        assert reservation_call_id == self.reservation_call_id
        self.inflight = True

    def reconcile_export(self, **values: object) -> tuple[object, ...]:
        assert values["reservation_call_id"] == self.reservation_call_id
        report = json.loads(str(values["report"]))
        assert report["version"] == 2
        assert report["calls"] == []
        assert report["terminal_call_count"] == 0
        self.export = report
        return ()

    def mark_run_uncertain(self, *, reservation_call_id: str) -> None:
        assert reservation_call_id == self.reservation_call_id
        self.uncertain = True


def _agent(root: Path, body: str) -> Path:
    organism = root / "organism"
    organism.mkdir(parents=True)
    (organism / "__init__.py").write_text("", encoding="utf-8")
    (organism / "agent.py").write_text(body, encoding="utf-8")
    return organism


def _task(root: Path) -> Path:
    task = root / "task"
    task.mkdir(parents=True)
    (task / "README.md").write_text("Live containment probe. Do not call a model.\n")
    return task


def _candidate_spec(
    *,
    root: Path,
    images: dict[str, str],
    limits: ResourceLimits,
    agent_body: str,
) -> CandidateRunSpec:
    suffix = secrets.token_hex(4)
    subnet_octet = int(suffix[:2], 16)
    return CandidateRunSpec(
        run_id=f"live-{suffix}",
        solve_image=images["solve"],
        gateway_image=images["gateway"],
        organism_dir=_agent(root, agent_body),
        task_dir=_task(root),
        run_token=secrets.token_hex(32),
        model="candidate-exact",
        reasoning_effort="minimal",
        limits=limits,
        manifest_hash="a" * 64,
        lease_expires_at=datetime.now(UTC) + timedelta(minutes=2),
        solve_subnet=f"10.253.{subnet_octet}.0/24",
        candidate_ip=f"10.253.{subnet_octet}.3",
        ownership_nonce=secrets.token_hex(16),
        max_usd=Decimal("0.01"),
        pricing=PricingSnapshot(
            model="candidate-exact",
            effective_date=date(2026, 7, 27),
            source_url=AnyHttpUrl("https://example.invalid/live-no-api"),
            input_usd_per_million=Decimal("0"),
            cached_input_usd_per_million=Decimal("0"),
            output_usd_per_million=Decimal("0"),
        ),
    )


def _assert_candidate_owned_objects_removed(
    executor: LocalDockerExecutor,
    spec: CandidateRunSpec,
) -> None:
    plan = executor.plan_candidate(spec)
    runner = SubprocessCommandRunner()
    for argv in (
        plan.inspect_candidate,
        plan.inspect_gateway,
        plan.inspect_network,
    ):
        outcome = runner.run(argv, timeout_seconds=10, output_limit_bytes=4096)
        assert outcome.returncode != 0, f"owned Docker object remains: {argv[-1]}"


def _score_checkout(root: Path, source: str) -> Path:
    checkout = root / "checkout"
    challenge = checkout / "src" / "challenge"
    challenge.mkdir(parents=True)
    (challenge / "__init__.py").write_text("", encoding="utf-8")
    (challenge / "solution.py").write_text(source, encoding="utf-8")
    return checkout


def _score_spec(
    *,
    root: Path,
    image: str,
    limits: ResourceLimits,
    source: str,
    case_input: dict[str, object] | None = None,
) -> ScoreRunSpec:
    return ScoreRunSpec(
        run_id=f"score-{secrets.token_hex(4)}",
        score_image=image,
        clean_checkout=_score_checkout(root, source),
        limits=limits,
        case_input=(
            json.dumps(
                case_input or {"id": "live-case", "input": {"value": 7}},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            + b"\n"
        ),
        ownership_nonce=secrets.token_hex(16),
    )


def _assert_scorer_removed(executor: LocalDockerExecutor, spec: ScoreRunSpec) -> None:
    argv = executor.plan_score(spec).inspect_scorer
    outcome = SubprocessCommandRunner().run(
        argv,
        timeout_seconds=10,
        output_limit_bytes=4096,
    )
    assert outcome.returncode != 0, f"owned scorer remains: {argv[-1]}"


def test_live_capability_probe_accepts_every_frozen_image(
    executor: LocalDockerExecutor,
    images: dict[str, str],
) -> None:
    reports = {role: executor.probe_capabilities(image) for role, image in images.items()}

    assert all(report.usable for report in reports.values()), {
        role: report.failures for role, report in reports.items()
    }
    assert {report.docker_context for report in reports.values()} == {"orbstack"}
    assert all(
        report.docker_endpoint is not None
        and report.docker_endpoint.startswith("unix://")
        and report.server_api_version is not None
        and report.cgroup_version == "2"
        and report.seccomp_enabled
        and report.image_digest_verified
        and report.server_os == "linux"
        and report.server_architecture in {"arm64", "aarch64"}
        and report.image_os == "linux"
        and report.image_architecture in {"arm64", "aarch64"}
        for report in reports.values()
    )


def test_live_candidate_denies_secrets_protected_data_socket_and_internet(
    tmp_path: Path,
    executor: LocalDockerExecutor,
    images: dict[str, str],
    limits: ResourceLimits,
) -> None:
    trusted = tmp_path / "trusted"
    protected_paths = {
        "archive": trusted / "archive" / "sentinel",
        "corpus": trusted / "private-corpus" / "sentinel",
        "database": trusted / "results.sqlite",
        "git": Path.cwd().resolve(strict=True) / ".git",
        "oracle": trusted / "oracle" / "output.json",
    }
    for path in protected_paths.values():
        if path.name == ".git":
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("protected sentinel\n", encoding="utf-8")
    container_probe_paths = {
        **{name: str(path) for name, path in protected_paths.items()},
        "docker_socket": "/var/run/docker.sock",
    }
    agent_body = f"""
import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace

class OrganismAgent:
    def __init__(self, *, model, environment):
        self.model = model
        self.environment = environment

    def run(self, task):
        del task
        paths = {container_probe_paths!r}
        probe = {{name: Path(path).exists() for name, path in paths.items()}}
        probe["secret"] = any(
            {json.dumps(_SENTINEL_CREDENTIAL)} in value for value in os.environ.values()
        )
        network = socket.socket()
        network.settimeout(2)
        probe["internet"] = network.connect_ex(("1.1.1.1", 443)) == 0
        Path("containment.json").write_text(
            json.dumps(probe, sort_keys=True, separators=(",", ":"))
        )
        return SimpleNamespace(exit_status="submitted")
"""
    spec = _candidate_spec(
        root=tmp_path,
        images=images,
        limits=limits,
        agent_body=agent_body,
    )
    usage = UsageEvidence()

    result = executor.execute_candidate(
        spec,
        openai_api_key=_SENTINEL_CREDENTIAL,
        usage_accounting=usage,
    )

    assert result.status == "completed"
    assert result.returncode == 0
    for denied in (
        "archive",
        "corpus",
        "database",
        "docker_socket",
        "git",
        "internet",
        "oracle",
        "secret",
    ):
        assert f'"{denied}":false' in result.stdout
    assert usage.inflight and usage.export is not None and not usage.uncertain
    _assert_candidate_owned_objects_removed(executor, spec)


@pytest.mark.parametrize(
    ("behavior", "expected"),
    (
        (
            "import time\n"
            "class OrganismAgent:\n"
            " def __init__(self, **values): pass\n"
            " def run(self, task): time.sleep(3600)\n",
            "timed_out",
        ),
        (
            "class OrganismAgent:\n"
            " def __init__(self, **values): pass\n"
            " def run(self, task):\n"
            "  while True: print('x' * 8192, flush=True)\n",
            "output_limited",
        ),
    ),
)
def test_live_candidate_limits_retain_uncertain_usage_and_cleanup(
    tmp_path: Path,
    executor: LocalDockerExecutor,
    images: dict[str, str],
    limits: ResourceLimits,
    behavior: str,
    expected: str,
) -> None:
    spec = _candidate_spec(
        root=tmp_path,
        images=images,
        limits=limits,
        agent_body=behavior,
    )
    usage = UsageEvidence()

    result = executor.execute_candidate(
        spec,
        openai_api_key=_SENTINEL_CREDENTIAL,
        usage_accounting=usage,
    )

    assert result.status == expected
    assert usage.inflight and usage.uncertain and usage.export is None
    _assert_candidate_owned_objects_removed(executor, spec)


def test_live_candidate_pid_limit_is_enforced(
    tmp_path: Path,
    executor: LocalDockerExecutor,
    images: dict[str, str],
    limits: ResourceLimits,
) -> None:
    agent_body = """
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

class OrganismAgent:
    def __init__(self, **values):
        pass

    def run(self, task):
        del task
        children = []
        limited = False
        try:
            while len(children) < 128:
                child = os.fork()
                if child == 0:
                    time.sleep(60)
                    raise SystemExit
                children.append(child)
        except OSError:
            limited = True
        Path("pids.json").write_text(json.dumps({"children": len(children), "limited": limited}))
        return SimpleNamespace(exit_status="submitted")
"""
    spec = _candidate_spec(
        root=tmp_path,
        images=images,
        limits=limits,
        agent_body=agent_body,
    )
    usage = UsageEvidence()

    result = executor.execute_candidate(
        spec,
        openai_api_key=_SENTINEL_CREDENTIAL,
        usage_accounting=usage,
    )

    assert result.status == "completed"
    assert '"limited": true' in result.stdout
    assert '"children": 128' not in result.stdout
    _assert_candidate_owned_objects_removed(executor, spec)


def test_live_scorer_ignores_checkout_tampering_and_denies_host_and_network(
    tmp_path: Path,
    executor: LocalDockerExecutor,
    images: dict[str, str],
    limits: ResourceLimits,
) -> None:
    trusted_paths = {
        "archive": str(tmp_path / "trusted" / "archive"),
        "corpus": str(tmp_path / "trusted" / "private-corpus"),
        "database": str(tmp_path / "trusted" / "results.sqlite"),
        "git": str(Path.cwd().resolve(strict=True) / ".git"),
        "oracle": str(tmp_path / "trusted" / "oracle" / "output.json"),
        "docker_socket": "/var/run/docker.sock",
    }
    for name, raw_path in trusted_paths.items():
        if name in {"docker_socket", "git"}:
            continue
        path = Path(raw_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix:
            path.write_text("protected sentinel\n", encoding="utf-8")
        else:
            path.mkdir(exist_ok=True)
    source = f"""
import os
import socket

def solve(value):
    network = socket.socket()
    network.settimeout(2)
    paths = {trusted_paths!r}
    return {{
        "input": value,
        "secret": any("live-sentinel-not-an-api-key" in item for item in os.environ.values()),
        **{{name: os.path.exists(path) for name, path in paths.items()}},
        "internet": network.connect_ex(("1.1.1.1", 443)) == 0,
    }}
"""
    spec = _score_spec(root=tmp_path, image=images["score"], limits=limits, source=source)
    (spec.clean_checkout / "oracle-output.json").write_text(
        '{"output":"forged"}',
        encoding="utf-8",
    )
    (spec.clean_checkout / "injected_driver.py").write_text(
        'print(\'{"id":"live-case","output":"forged"}\')\n',
        encoding="utf-8",
    )

    result = executor.execute_score(spec)

    assert result.status == "completed"
    payload = json.loads(result.stdout)
    assert payload["id"] == "live-case"
    assert payload["output"]["input"] == {"value": 7}
    for denied in (
        "archive",
        "corpus",
        "database",
        "docker_socket",
        "git",
        "internet",
        "oracle",
        "secret",
    ):
        assert payload["output"][denied] is False
    _assert_scorer_removed(executor, spec)


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        (
            "def solve(value):\n import time\n time.sleep(3600)\n",
            "timed_out",
        ),
        (
            "def solve(value):\n while True: print('x' * 8192, flush=True)\n",
            "output_limited",
        ),
    ),
)
def test_live_scorer_limits_and_owned_cleanup(
    tmp_path: Path,
    executor: LocalDockerExecutor,
    images: dict[str, str],
    limits: ResourceLimits,
    source: str,
    expected: str,
) -> None:
    spec = _score_spec(root=tmp_path, image=images["score"], limits=limits, source=source)

    result = executor.execute_score(spec)

    assert result.status == expected
    _assert_scorer_removed(executor, spec)
