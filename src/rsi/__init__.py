"""Trusted controller for the local recursive-improvement research harness."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("recursive-improvement")
except PackageNotFoundError:  # pragma: no cover - source tree without installation
    __version__ = "0.0.0"

__all__ = ["__version__"]
