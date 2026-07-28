from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import AnyHttpUrl

from rsi.candidate_usage import CandidateUsageAccounting
from rsi.database import Database
from rsi.docker_executor import (
    CandidateRunSpec,
    DockerExecutorConfig,
    LocalDockerExecutor,
    ScoreRunSpec,
    SubprocessCommandRunner,
)
from rsi.models import ExperimentSpec, PricingSnapshot, ResourceLimits
from rsi.sqlite_budget import SqliteBudgetLedger

pytestmark = [
    pytest.mark.live_docker,
    pytest.mark.skipif(
        os.environ.get("RSI_RUN_LIVE_DOCKER") != "1",
        reason="set RSI_RUN_LIVE_DOCKER=1 to run the live OrbStack containment suite",
    ),
]

_PINNED_IMAGE = re.compile(r"^sha256:[0-9a-f]{64}$")
_SENTINEL_CREDENTIAL = "live-sentinel-not-an-api-key"
_LIVE_MAX_USD = Decimal("2")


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
        pytest.fail(
            "operator must supply local immutable image IDs as sha256:<64 hex>: "
            + ", ".join(invalid)
        )
    return values


@pytest.fixture(scope="session")
def images() -> dict[str, str]:
    values = _images()
    runner = SubprocessCommandRunner()
    for role, image in values.items():
        outcome = runner.run(
            (
                "docker",
                "--context",
                "orbstack",
                "image",
                "inspect",
                "--format",
                "{{.Id}}",
                image,
            ),
            timeout_seconds=15,
            output_limit_bytes=4096,
        )
        if outcome.returncode != 0 or outcome.stdout.strip() != image:
            pytest.fail(
                f"operator-supplied {role} image is not locally inspectable by exact ID: {image}"
            )
    return values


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


class LiveUsageContext:
    def __init__(
        self,
        *,
        accounting: CandidateUsageAccounting,
        database: Database,
        experiment_id: int,
        ledger: SqliteBudgetLedger,
        manifest_hash: str,
        pricing: PricingSnapshot,
    ) -> None:
        self.accounting = accounting
        self.database = database
        self.experiment_id = experiment_id
        self.ledger = ledger
        self.manifest_hash = manifest_hash
        self.pricing = pricing


def _candidate_pricing() -> PricingSnapshot:
    return PricingSnapshot(
        model="candidate-exact",
        effective_date=date(2026, 7, 27),
        source_url=AnyHttpUrl("https://example.invalid/live-no-api"),
        input_usd_per_million=Decimal("1"),
        cached_input_usd_per_million=Decimal("0.25"),
        output_usd_per_million=Decimal("4"),
    )


def _usage_context(
    root: Path,
    *,
    images: dict[str, str],
    limits: ResourceLimits,
) -> LiveUsageContext:
    database = Database(root / "usage" / "results.sqlite")
    database.migrate()
    pricing = _candidate_pricing()
    meta_pricing = pricing.model_copy(update={"model": "meta-exact"})
    spec = ExperimentSpec(
        name="live-no-api-containment",
        seed=27,
        meta_model="meta-exact",
        candidate_model="candidate-exact",
        meta_reasoning_effort="minimal",
        candidate_reasoning_effort="minimal",
        meta_rollout_tokens=128,
        iterations=1,
        resource_limits=limits,
        pricing=(meta_pricing, pricing),
        task_bundle_digests={
            "development": "a" * 64,
            "promotion": "b" * 64,
            "audit": "c" * 64,
        },
        task_ids={
            "development": tuple(f"development-{index}" for index in range(8)),
            "promotion": tuple(f"promotion-{index}" for index in range(4)),
            "audit": tuple(f"audit-{index}" for index in range(4)),
        },
        image_digests=images,
    )
    manifest = spec.canonical_json(max_usd=_LIVE_MAX_USD)
    experiment_id = database.create_experiment(
        spec.manifest_hash(max_usd=_LIVE_MAX_USD),
        manifest,
    )
    ledger = SqliteBudgetLedger(
        database=database,
        experiment_id=experiment_id,
        phase="candidate",
        provider="openai",
    )
    return LiveUsageContext(
        accounting=CandidateUsageAccounting(ledger=ledger),
        database=database,
        experiment_id=experiment_id,
        ledger=ledger,
        manifest_hash=spec.manifest_hash(max_usd=_LIVE_MAX_USD),
        pricing=pricing,
    )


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
    usage: LiveUsageContext,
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
        manifest_hash=usage.manifest_hash,
        lease_expires_at=datetime.now(UTC) + timedelta(minutes=2),
        solve_subnet=f"10.253.{subnet_octet}.0/24",
        candidate_ip=f"10.253.{subnet_octet}.3",
        ownership_nonce=secrets.token_hex(16),
        max_usd=_LIVE_MAX_USD,
        pricing=usage.pricing,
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
    labels = (
        "--filter",
        f"label=rsi.run={spec.run_id}",
        "--filter",
        f"label=rsi.owner={spec.ownership_nonce}",
    )
    for argv in (
        ("docker", "--context", "orbstack", "ps", "-aq", *labels),
        ("docker", "--context", "orbstack", "network", "ls", "-q", *labels),
    ):
        outcome = runner.run(argv, timeout_seconds=10, output_limit_bytes=4096)
        assert outcome.returncode == 0
        assert not outcome.stdout.strip(), f"owned labeled Docker object remains: {argv}"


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
    labeled = SubprocessCommandRunner().run(
        (
            "docker",
            "--context",
            "orbstack",
            "ps",
            "-aq",
            "--filter",
            f"label=rsi.run={spec.run_id}",
            "--filter",
            f"label=rsi.owner={spec.ownership_nonce}",
        ),
        timeout_seconds=10,
        output_limit_bytes=4096,
    )
    assert labeled.returncode == 0
    assert not labeled.stdout.strip(), "owned labeled scorer remains"


def _reservation_call_id(spec: CandidateRunSpec) -> str:
    return hashlib.sha256(
        f"{spec.manifest_hash}:{spec.run_id}:candidate-run-reservation".encode()
    ).hexdigest()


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
    usage = _usage_context(tmp_path, images=images, limits=limits)
    spec = _candidate_spec(
        root=tmp_path,
        images=images,
        limits=limits,
        usage=usage,
        agent_body=agent_body,
    )

    result = executor.execute_candidate(
        spec,
        openai_api_key=_SENTINEL_CREDENTIAL,
        usage_accounting=usage.accounting,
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
    reopened = SqliteBudgetLedger(
        database=Database(usage.database.path),
        experiment_id=usage.experiment_id,
        phase="candidate",
        provider="openai",
    )
    assert reopened.entry(_reservation_call_id(spec)).status == "rejected"
    assert reopened.committed_usd == Decimal("0")
    assert len(reopened.entries()) == 1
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
    usage = _usage_context(tmp_path, images=images, limits=limits)
    spec = _candidate_spec(
        root=tmp_path,
        images=images,
        limits=limits,
        usage=usage,
        agent_body=behavior,
    )

    result = executor.execute_candidate(
        spec,
        openai_api_key=_SENTINEL_CREDENTIAL,
        usage_accounting=usage.accounting,
    )

    assert result.status == expected
    reopened = SqliteBudgetLedger(
        database=Database(usage.database.path),
        experiment_id=usage.experiment_id,
        phase="candidate",
        provider="openai",
    )
    entry = reopened.entry(_reservation_call_id(spec))
    assert entry.status == "uncertain"
    assert entry.reservation.reserved_usd == Decimal("0.262912")
    assert reopened.committed_usd == entry.reservation.reserved_usd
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
    usage = _usage_context(tmp_path, images=images, limits=limits)
    spec = _candidate_spec(
        root=tmp_path,
        images=images,
        limits=limits,
        usage=usage,
        agent_body=agent_body,
    )

    result = executor.execute_candidate(
        spec,
        openai_api_key=_SENTINEL_CREDENTIAL,
        usage_accounting=usage.accounting,
    )

    assert result.status == "completed"
    assert '"limited": true' in result.stdout
    assert '"children": 128' not in result.stdout
    _assert_candidate_owned_objects_removed(executor, spec)


def test_live_nonzero_candidate_terminalizes_usage_and_owned_cleanup(
    tmp_path: Path,
    executor: LocalDockerExecutor,
    images: dict[str, str],
    limits: ResourceLimits,
) -> None:
    usage = _usage_context(tmp_path, images=images, limits=limits)
    spec = _candidate_spec(
        root=tmp_path,
        images=images,
        limits=limits,
        usage=usage,
        agent_body=(
            "from types import SimpleNamespace\n"
            "class OrganismAgent:\n"
            " def __init__(self, **values): pass\n"
            " def run(self, task): return SimpleNamespace(exit_status='failed')\n"
        ),
    )

    result = executor.execute_candidate(
        spec,
        openai_api_key=_SENTINEL_CREDENTIAL,
        usage_accounting=usage.accounting,
    )

    assert result.status == "failed"
    assert result.returncode == 3
    assert usage.ledger.entry(_reservation_call_id(spec)).status == "rejected"
    assert usage.ledger.committed_usd == Decimal("0")
    _assert_candidate_owned_objects_removed(executor, spec)


def test_live_scorer_ignores_checkout_tampering_and_denies_host_and_network(
    tmp_path: Path,
    executor: LocalDockerExecutor,
    images: dict[str, str],
    limits: ResourceLimits,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host_api_key = "sk-host-only-live-score-sentinel"
    host_second_secret = "second-host-only-live-score-sentinel"
    monkeypatch.setenv("OPENAI_API_KEY", host_api_key)
    monkeypatch.setenv("RSI_LIVE_SECOND_SECRET", host_second_secret)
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
        "host_api_key": any({host_api_key!r} in item for item in os.environ.values()),
        "host_second_secret": any({host_second_secret!r} in item for item in os.environ.values()),
        "api_key_variable": "OPENAI_API_KEY" in os.environ,
        "second_secret_variable": "RSI_LIVE_SECOND_SECRET" in os.environ,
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
        "host_api_key",
        "host_second_secret",
        "api_key_variable",
        "second_secret_variable",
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


def test_live_nonzero_scorer_has_owned_cleanup(
    tmp_path: Path,
    executor: LocalDockerExecutor,
    images: dict[str, str],
    limits: ResourceLimits,
) -> None:
    spec = _score_spec(
        root=tmp_path,
        image=images["score"],
        limits=limits,
        source="def solve(value):\n raise RuntimeError('intentional live nonzero')\n",
    )

    result = executor.execute_score(spec)

    assert result.status == "failed"
    assert result.returncode != 0
    _assert_scorer_removed(executor, spec)
