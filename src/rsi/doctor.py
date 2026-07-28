"""Local prerequisites and containment diagnostics."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol


class SystemProbe(Protocol):
    def python_version(self) -> tuple[int, int]: ...

    def machine(self) -> str: ...

    def has_api_key(self) -> bool: ...

    def docker_server_version(self) -> str | None: ...

    def docker_platform(self) -> str | None: ...

    def docker_context(self) -> str | None: ...

    def free_disk_bytes(self, path: Path) -> int: ...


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

    def __init__(self, system: SystemProbe | None = None) -> None:
        self.system = system or LocalSystem()

    def run(self, data_root: Path) -> DoctorReport:
        python_version = self.system.python_version()
        machine = self.system.machine()
        server = self.system.docker_server_version()
        docker_platform = self.system.docker_platform()
        docker_context = self.system.docker_context()
        free_bytes = self.system.free_disk_bytes(data_root)
        has_api_key = self.system.has_api_key()
        checks = (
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
        )
        status = DoctorStatus.READY if all(check.ok for check in checks) else DoctorStatus.BLOCKED
        return DoctorReport(status=status, checks=checks)
