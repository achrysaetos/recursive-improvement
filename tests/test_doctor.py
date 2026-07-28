from pathlib import Path

from rsi.docker_executor import CapabilityReport
from rsi.doctor import Doctor, DoctorStatus


class StubSystem:
    def __init__(self, *, docker_ok: bool, disk_free: int, api_key: bool = True):
        self.docker_ok = docker_ok
        self.disk_free = disk_free
        self.api_key = api_key

    def python_version(self) -> tuple[int, int]:
        return (3, 12)

    def machine(self) -> str:
        return "arm64"

    def has_api_key(self) -> bool:
        return self.api_key

    def docker_server_version(self) -> str | None:
        return "29.0" if self.docker_ok else None

    def docker_platform(self) -> str | None:
        return "linux/arm64" if self.docker_ok else None

    def docker_context(self) -> str | None:
        return "orbstack"

    def free_disk_bytes(self, path: Path) -> int:
        return self.disk_free


class StubCapabilityProbe:
    def __init__(self, reports: dict[str, CapabilityReport]) -> None:
        self.reports = reports
        self.images: list[str] = []

    def probe_capabilities(self, image: str) -> CapabilityReport:
        self.images.append(image)
        return self.reports[image]


def _capability_report(*, usable: bool = True) -> CapabilityReport:
    return CapabilityReport(
        usable=usable,
        failures=() if usable else ("Docker must provide cgroup v2",),
        docker_context="orbstack",
        docker_endpoint="unix:///private/tmp/orbstack.sock",
        server_api_version="1.47",
        server_os="linux",
        server_architecture="arm64",
        cgroup_version="2" if usable else "1",
        seccomp_enabled=True,
        image_os="linux",
        image_architecture="arm64",
        image_digest_verified=True,
    )


def test_doctor_reports_blocking_failures_without_short_circuiting(tmp_path: Path) -> None:
    # Catches diagnostics that hide additional blockers after Docker fails.
    report = Doctor(StubSystem(docker_ok=False, disk_free=10 * 1024**3, api_key=False)).run(
        tmp_path
    )

    assert report.status is DoctorStatus.BLOCKED
    assert {check.name for check in report.checks if not check.ok} == {
        "api_key",
        "docker",
        "docker_platform",
        "disk",
    }


def test_doctor_accepts_arm64_with_enough_disk_and_running_docker(tmp_path: Path) -> None:
    # Catches accidentally requiring x86 for the local v1 profile.
    report = Doctor(StubSystem(docker_ok=True, disk_free=25 * 1024**3)).run(tmp_path)

    assert report.status is DoctorStatus.READY


def test_doctor_blocks_non_arm64_docker_platform(tmp_path: Path) -> None:
    system = StubSystem(docker_ok=True, disk_free=25 * 1024**3)
    system.docker_platform = lambda: "linux/amd64"  # type: ignore[method-assign]

    report = Doctor(system).run(tmp_path)

    assert report.status is DoctorStatus.BLOCKED
    assert [check.name for check in report.checks if not check.ok] == ["docker_platform"]


def test_doctor_requires_explicit_orbstack_context(tmp_path: Path) -> None:
    system = StubSystem(docker_ok=True, disk_free=25 * 1024**3)
    system.docker_context = lambda: "desktop-linux"  # type: ignore[method-assign]

    report = Doctor(system).run(tmp_path)

    assert report.status is DoctorStatus.BLOCKED
    assert [check.name for check in report.checks if not check.ok] == ["orbstack_context"]


def test_doctor_probes_every_frozen_image_when_spec_images_are_supplied(
    tmp_path: Path,
) -> None:
    # Catches paid diagnostics checking only the solve image or weakening daemon checks.
    images = {
        "solve": "sha256:" + "1" * 64,
        "gateway": "sha256:" + "2" * 64,
        "score": "sha256:" + "3" * 64,
    }
    probe = StubCapabilityProbe(
        {
            images["solve"]: _capability_report(),
            images["gateway"]: _capability_report(),
            images["score"]: _capability_report(usable=False),
        }
    )

    report = Doctor(
        StubSystem(docker_ok=True, disk_free=25 * 1024**3),
        capability_probe=probe,
    ).run(tmp_path, image_digests=images)

    assert probe.images == [images["solve"], images["gateway"], images["score"]]
    assert report.status is DoctorStatus.BLOCKED
    assert [check.name for check in report.checks if not check.ok] == ["docker_image_score"]
    assert "cgroup v2" in report.checks[-1].detail


def test_doctor_simple_diagnostics_do_not_require_image_probe(tmp_path: Path) -> None:
    # Catches accidentally making ordinary `rsi doctor` require a manifest.
    probe = StubCapabilityProbe({})

    report = Doctor(
        StubSystem(docker_ok=True, disk_free=25 * 1024**3),
        capability_probe=probe,
    ).run(tmp_path)

    assert report.status is DoctorStatus.READY
    assert probe.images == []
