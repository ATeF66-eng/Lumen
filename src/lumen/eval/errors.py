"""Evaluation-specific errors with actionable messages."""

from __future__ import annotations


class EvalError(ValueError):
    """Raised when evaluation inputs are missing, malformed, or inconsistent."""
