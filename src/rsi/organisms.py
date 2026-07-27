"""Deterministic export of the compact editable baseline organism."""

from __future__ import annotations

import json
import shutil
from importlib import resources
from pathlib import Path

_UPSTREAM_COMMIT = "a83fcae82d2a08f0ee0c688f9d137b3566c097f8"
_AGENT_SOURCE = '''\
"""Stable entrypoint for the editable organism."""

from .runtime import OrganismAgent

__all__ = ["OrganismAgent"]
'''
_INIT_SOURCE = '''\
"""Self-contained editable organism package."""

from .agent import OrganismAgent

__all__ = ["OrganismAgent"]
'''

BASELINE_FILES = frozenset(
    {
        "__init__.py",
        "actions.py",
        "agent.py",
        "contracts.py",
        "runtime.py",
    }
)


class BaselineOrganismExporter:
    """Create one dependency-free, attributed parent export outside Git."""

    def export(self, destination: Path) -> Path:
        unresolved = destination.expanduser()
        if unresolved.is_symlink():
            raise ValueError("organism export destination must not be a symlink")
        if unresolved.exists() and (not unresolved.is_dir() or any(unresolved.iterdir())):
            raise FileExistsError(
                f"organism export destination is not an empty directory: {unresolved}"
            )
        unresolved.mkdir(parents=True, exist_ok=True)
        unresolved.chmod(0o700)

        package = resources.files("rsi.organism")
        sources = {
            "__init__.py": _INIT_SOURCE,
            "agent.py": _AGENT_SOURCE,
            "actions.py": package.joinpath("actions.py").read_text(encoding="utf-8"),
            "contracts.py": package.joinpath("contracts.py").read_text(encoding="utf-8"),
            "runtime.py": package.joinpath("runtime.py").read_text(encoding="utf-8"),
        }
        for name, document in sources.items():
            path = unresolved / name
            path.write_text(document, encoding="utf-8")
            path.chmod(0o600)

        license_source = package.joinpath("mini-swe-agent-MIT.txt")
        license_path = unresolved / "MINI_SWE_AGENT_LICENSE.txt"
        with license_source.open("rb") as source, license_path.open("wb") as output:
            shutil.copyfileobj(source, output)
        license_path.chmod(0o600)

        origin = {
            "adaptation": "typed provider-neutral compact coding-agent loop",
            "license": "MIT",
            "source_commit": _UPSTREAM_COMMIT,
            "upstream": "https://github.com/SWE-agent/mini-swe-agent",
        }
        origin_path = unresolved / "ORIGIN.json"
        origin_path.write_text(
            json.dumps(origin, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        origin_path.chmod(0o600)
        return unresolved
