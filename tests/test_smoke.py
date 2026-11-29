"""Smoke tests for the initial package scaffold."""

from __future__ import annotations

import lumen


def test_package_exposes_version() -> None:
    """The package should be importable and expose its version."""
    assert lumen.__version__ == "0.1.0"
