"""Runtime state paths kept deliberately outside the source repository."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_data_path


class UnsafeRuntimeRoot(ValueError):
    """Raised when trusted state could become visible to candidate source."""


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    root: Path

    @classmethod
    def default(cls) -> RuntimePaths:
        return cls.from_root(user_data_path("rsi", "Recursive Improvement"))

    @classmethod
    def from_root(cls, root: Path) -> RuntimePaths:
        return cls(root=root.expanduser().resolve(strict=False))

    @property
    def database(self) -> Path:
        return self.root / "results.sqlite"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def trajectories(self) -> Path:
        return self.root / "trajectories"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def private_corpus(self) -> Path:
        return self.root / "private-corpus"

    @property
    def codex_homes(self) -> Path:
        return self.root / "codex-homes"

    @property
    def workspaces(self) -> Path:
        return self.root / "workspaces"

    def initialize(self, *, project_root: Path) -> None:
        project = project_root.expanduser().resolve(strict=False)
        filesystem_root = Path(self.root.anchor)
        home = Path.home().expanduser().resolve(strict=False)
        if self.root == filesystem_root:
            raise UnsafeRuntimeRoot("runtime root must not be the filesystem root")
        if self.root == home:
            raise UnsafeRuntimeRoot("runtime root must not be the user's home directory")
        if (
            self.root == project
            or self.root.is_relative_to(project)
            or project.is_relative_to(self.root)
        ):
            raise UnsafeRuntimeRoot(
                "runtime root must be outside and must not overlap the project repository: "
                f"{self.root}"
            )
        for directory in (
            self.root,
            self.artifacts,
            self.trajectories,
            self.reports,
            self.private_corpus,
            self.codex_homes,
            self.workspaces,
        ):
            directory.mkdir(parents=True, exist_ok=True)
            directory.chmod(0o700)
