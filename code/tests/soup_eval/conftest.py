"""Fixtures of the soup_eval tests: no network, no model, no Docker unless a test is marked `docker`."""

from __future__ import annotations

import functools
import subprocess

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "docker: needs a running Docker daemon and the pinned sandbox image")


@functools.cache
def docker_ready() -> bool:
    """True when `docker info` answers and the pinned sandbox image is on this machine."""
    from soup_eval import sandbox

    try:
        return sandbox.docker_available() and sandbox.image_present()
    except (OSError, subprocess.SubprocessError):
        return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if all(not item.get_closest_marker("docker") for item in items):
        return
    if docker_ready():
        return
    skip = pytest.mark.skip(reason="Docker daemon or the pinned sandbox image is not available")
    for item in items:
        if item.get_closest_marker("docker"):
            item.add_marker(skip)
