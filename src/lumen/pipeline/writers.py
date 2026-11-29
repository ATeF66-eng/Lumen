"""Writers for JSONL frame records and JSON run metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class JsonlWriter:
    """Write one compact JSON object per line, with explicit UTF-8 and LF newlines."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8", newline="\n")

    def write(self, record: BaseModel) -> None:
        """Append one model record as a JSON line."""
        self._handle.write(record.model_dump_json())
        self._handle.write("\n")

    def flush(self) -> None:
        """Flush buffered records to disk."""
        self._handle.flush()

    def close(self) -> None:
        """Close the output file."""
        self._handle.close()

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


def write_json(path: Path, payload: BaseModel | dict[str, Any]) -> None:
    """Write a model or dictionary as deterministic, human-readable JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, BaseModel):
        data: Any = payload.model_dump(mode="json")
    else:
        data = payload
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(data, indent=2, ensure_ascii=False))
        handle.write("\n")
