"""Local prerequisites and containment diagnostics."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from rsi.docker_executor import (
    CapabilityReport,
    DockerExecutorConfig,
    LocalDockerExecutor,
    SubprocessCommandRunner,
)


class SystemProbe(Protocol):
    def python_version(self) -> tuple[int, int]: ...

    def machine(self) -> str: ...

    def has_api_key(self) -> bool: ...

    def docker_server_version(self) -> str | None: ...

    def docker_platform(self) -> str | None: ...

    def docker_context(self) -> str | None: ...

    def free_disk_bytes(self, path: Path) -> int: ...


class DockerCapabilityProbe(Protocol):
    def probe_capabilities(self, image: str) -> CapabilityReport: ...


class DoctorStatus(StrEnum):
    READY = "ready"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True, slots=True)
class DoctorReport:
    status: DoctorStatus
    checks: tuple[DoctorCheck, ...]


class LocalSystem:
    """Read-only probes against the operator's local machine."""

    def python_version(self) -> tuple[int, int]:
        return sys.version_info[:2]

    def machine(self) -> str:
        return platform.machine().lower()

    def has_api_key(self) -> bool:
        return any(name == "OPENAI_API_KEY" for name in os.environ)

    def docker_server_version(self) -> str | None:
        try:
            result = subprocess.run(
                ["docker", "version", "--format", "{{.Server.Version}}"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0:
            return None
        return result.stdout.strip() or None

    def free_disk_bytes(self, path: Path) -> int:
        return shutil.disk_usage(path).free

    def docker_platform(self) -> str | None:
        try:
            result = subprocess.run(
                ["docker", "info", "--format", "{{.OSType}}/{{.Architecture}}"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0:
            return None
        return result.stdout.strip().lower() or None

    def docker_context(self) -> str | None:
        try:
            result = subprocess.run(
                ["docker", "context", "show"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0:
            return None
        return result.stdout.strip() or None


class Doctor:
    MINIMUM_FREE_BYTES = 20 * 1024**3

    def __init__(
        self,
        system: SystemProbe | None = None,
        *,
        capability_probe: DockerCapabilityProbe | None = None,
    ) -> None:
        self.system = system or LocalSystem()
        self._capability_probe = capability_probe

    def run(
        self,
        data_root: Path,
        *,
        image_digests: Mapping[str, str] | None = None,
    ) -> DoctorReport:
        python_version = self.system.python_version()
        machine = self.system.machine()
        server = self.system.docker_server_version()
        docker_platform = self.system.docker_platform()
        docker_context = self.system.docker_context()
        free_bytes = self.system.free_disk_bytes(data_root)
        has_api_key = self.system.has_api_key()
        checks = [
            DoctorCheck(
                "python",
                python_version == (3, 12),
                f"found {python_version[0]}.{python_version[1]}; require 3.12",
            ),
            DoctorCheck(
                "architecture",
                machine in {"arm64", "aarch64"},
                f"found {machine}; local v1 requires arm64",
            ),
            DoctorCheck(
                "api_key",
                has_api_key,
                "OPENAI_API_KEY is present" if has_api_key else "OPENAI_API_KEY is absent",
            ),
            DoctorCheck(
                "docker",
                server is not None,
                f"Docker server {server}" if server else "Docker/OrbStack daemon is unavailable",
            ),
            DoctorCheck(
                "orbstack_context",
                docker_context == "orbstack",
                (
                    "Docker context is orbstack"
                    if docker_context == "orbstack"
                    else f"Docker context is {docker_context or 'unavailable'}; require orbstack"
                ),
            ),
            DoctorCheck(
                "docker_platform",
                docker_platform in {"linux/arm64", "linux/aarch64"},
                (
                    f"Docker platform {docker_platform}"
                    if docker_platform
                    else "Docker platform could not be inspected"
                ),
            ),
            DoctorCheck(
                "disk",
                free_bytes >= self.MINIMUM_FREE_BYTES,
                f"{free_bytes / 1024**3:.1f} GiB free; require at least 20 GiB",
            ),
        ]
        if image_digests is not None:
            probe = self._capability_probe or _local_capability_probe(data_root)
            for role in ("solve", "gateway", "score"):
                image = image_digests.get(role)
                if image is None:
                    checks.append(
                        DoctorCheck(
                            f"docker_image_{role}",
                            False,
                            f"frozen {role} image digest is absent",
                        )
                    )
                    continue
                try:
                    capability = probe.probe_capabilities(image)
                except Exception as error:
                    checks.append(
                        DoctorCheck(
                            f"docker_image_{role}",
                            False,
                            f"strong Docker probe failed: {type(error).__name__}",
                        )
                    )
                    continue
                detail = _capability_detail(capability)
                checks.append(
                    DoctorCheck(
                        f"docker_image_{role}",
                        capability.usable,
                        detail,
                    )
                )
        status = DoctorStatus.READY if all(check.ok for check in checks) else DoctorStatus.BLOCKED
        return DoctorReport(status=status, checks=tuple(checks))


def _local_capability_probe(data_root: Path) -> LocalDockerExecutor:
    return LocalDockerExecutor(
        runner=SubprocessCommandRunner(),
        config=DockerExecutorConfig(
            egress_network="rsi-egress",
            protected_roots=(data_root.resolve(strict=False), Path.cwd().resolve(strict=False)),
        ),
    )


def _capability_detail(report: CapabilityReport) -> str:
    if report.failures:
        return "; ".join(report.failures)
    return (
        f"context={report.docker_context}; endpoint={report.docker_endpoint}; "
        f"api={report.server_api_version}; server={report.server_os}/"
        f"{report.server_architecture}; cgroup=v{report.cgroup_version}; "
        f"seccomp={'enabled' if report.seccomp_enabled else 'disabled'}; "
        "limits=memory,pids; "
        f"image={report.image_os}/{report.image_architecture}; digest=verified"
    )
