"""Structured logging configuration.

The pipeline logs JSON by default so run diagnostics are machine-readable. Command-line result
summaries use Typer output; library code uses the standard :mod:`logging` API, never ``print``.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any


class JsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        context = getattr(record, "context", None)
        if isinstance(context, dict):
            payload.update(context)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO", fmt: str = "json") -> None:
    """Configure the root logger for CLI and service use.

    Args:
        level: Log level name. Unknown values fall back to ``INFO``.
        fmt: ``json`` for structured output, ``text`` for human-readable local debugging.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_lumen_handler", False):
            root.removeHandler(handler)
            handler.close()

    handler = logging.StreamHandler(stream=sys.stderr)
    handler._lumen_handler = True  # type: ignore[attr-defined]
    if fmt == "text":
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    else:
        handler.setFormatter(JsonFormatter())

    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
