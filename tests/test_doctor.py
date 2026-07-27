from pathlib import Path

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
