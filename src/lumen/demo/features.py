"""Truthful capability matrix schema and loader backed by ``docs/features.yaml`` (D4)."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import ValidationError, field_validator, model_validator

from lumen.schemas import LumenModel

DEFAULT_FEATURES_PATH = Path("docs/features.yaml")


class FeatureStatus(StrEnum):
    """Explicit readiness levels for the Lumen Feature Map."""

    IMPLEMENTED = "implemented"
    PROTOTYPE = "prototype"
    SIMULATED = "simulated"
    PLANNED = "planned"


class FeatureEntry(LumenModel):
    """One capability entry in ``docs/features.yaml``."""

    id: str
    name: str
    category: str
    status: FeatureStatus
    phase: str
    summary: str
    evidence_paths: list[str]
    limitations: str

    @field_validator("id", "name", "category", "phase", "summary", "limitations")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("feature entry text fields must be non-empty")
        return stripped


class FeatureCatalog(LumenModel):
    """Validated capability inventory loaded from ``docs/features.yaml``."""

    schema_version: str = "1.0"
    title: str
    reviewed_at: str
    disclaimer: str
    features: list[FeatureEntry]

    @field_validator("title", "reviewed_at", "disclaimer")
    @classmethod
    def _non_empty_meta(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("catalog header fields must be non-empty")
        return stripped

    @model_validator(mode="after")
    def _unique_ids(self) -> FeatureCatalog:
        if not self.features:
            raise ValueError("features catalog must contain at least one entry")
        seen: set[str] = set()
        for entry in self.features:
            if entry.id in seen:
                raise ValueError(f"duplicate feature id: {entry.id!r}")
            seen.add(entry.id)
        return self


def load_feature_catalog(path: Path = DEFAULT_FEATURES_PATH) -> FeatureCatalog:
    """Read and validate ``docs/features.yaml``."""
    target = Path(path)
    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read feature catalog {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"feature catalog root must be a mapping: {target}")
    try:
        return FeatureCatalog.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"invalid feature catalog in {target}:\n{exc}") from exc


def feature_status_counts(catalog: FeatureCatalog) -> dict[FeatureStatus, int]:
    """Return entry counts keyed by :class:`FeatureStatus`."""
    counts: dict[FeatureStatus, int] = {status: 0 for status in FeatureStatus}
    for item in catalog.features:
        counts[item.status] += 1
    return counts
