"""What the chain tests share: stages that name their package when they raise."""

from __future__ import annotations

from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version


class StageError(Exception):
    """A stage of the chain raised; the message names the stage and its package."""


def package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


@contextmanager
def stage(name: str, package: str):
    """Re-raise any error of the stage with its name, package and version."""
    try:
        yield
    except Exception as error:
        raise StageError(
            f"stage {name} ({package} {package_version(package)}) raised "
            f"{type(error).__name__}: {error}"
        ) from error
