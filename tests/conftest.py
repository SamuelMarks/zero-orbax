"""Pytest configuration, path setup, and isolation fixtures for the zero-orbax test suite."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator

import pytest

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_PATH = os.path.join(_REPO_ROOT, "src")

if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)

from zero_orbax.core import BarrierSync, VirtualFileSystem  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_virtual_stores() -> Iterator[None]:
    """Reset the context-scoped VirtualFileSystem and BarrierSync stores around every test.

    Yields:
        None: Executes the test with clean virtual stores.
    """
    VirtualFileSystem().reset()
    BarrierSync().reset()
    yield
    VirtualFileSystem().reset()
    BarrierSync().reset()
