"""Validate the local inventory of recorded videos and evaluation labels."""

from __future__ import annotations

from hashlib import file_digest
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class DatasetError(ValueError):
    """The dataset manifest or one of its paths is invalid."""


SplitGroup = Annotated[str, Field(min_length=1, pattern=r"^\S+$")]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
DatasetSplit = Literal["train", "development", "test"]


class SplitLock(BaseModel):
    """Checksums and globally scoped provenance for a versioned dataset."""

    model_config = ConfigDict(extra="forbid")

    split: DatasetSplit
    asset_sha256: Sha256
    source: SplitGroup
    factory: SplitGroup | None = None
    camera: SplitGroup | None = None
    session: SplitGroup | None = None
    near_duplicate: SplitGroup | None = None
    prior_development_use: bool = False

    @model_validator(mode="after")
    def _require_fresh_test_data(self) -> SplitLock:
        if self.split == "test" and self.prior_development_use:
            raise ValueError("test asset was previously used for development")
        return self


class DatasetRecording(BaseModel):
    """Files associated with one recording, including label-only fixtures."""

    model_config = ConfigDict(extra="forbid")

    video: str | None = None
    image: str | None = None
    coco: str | None = None
    mot: str | None = None
    events: str | None = None
    phones: str | None = None
    ppe: str | None = None
    synthetic_annotations: str | None = None
    split_lock: SplitLock | None = None

    @model_validator(mode="after")
    def _require_asset(self) -> DatasetRecording:
        if not self.model_dump(exclude={"split_lock"}, exclude_none=True):
            raise ValueError("recording must declare at least one file")
        if self.split_lock is not None and (
            (self.video is None) == (self.image is None) or self.synthetic_annotations is not None
        ):
            raise ValueError("a locked sample must declare one real video or image")
        return self


class DatasetManifest(BaseModel):
    """Typed local data configuration keyed by recording name."""

    model_config = ConfigDict(extra="forbid")

    version: SplitGroup | None = None
    recordings: dict[str, DatasetRecording] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_split_groups(self) -> DatasetManifest:
        groups: dict[tuple[str, str], tuple[str, DatasetSplit]] = {}
        for name, recording in self.recordings.items():
            lock = recording.split_lock
            if (self.version is None) != (lock is None):
                raise ValueError(f"{name}: split locking requires a version and metadata for every sample")
            if lock is None:
                continue
            for kind in ("asset_sha256", "source", "factory", "camera", "session", "near_duplicate"):
                value = getattr(lock, kind)
                if value is None:
                    continue
                other_name, other_split = groups.setdefault((kind, value), (name, lock.split))
                if other_split != lock.split:
                    raise ValueError(
                        f"{kind} group {value!r} spans splits: {other_name} ({other_split}) "
                        f"and {name} ({lock.split})"
                    )
        return self


def _recording_file(root: Path, value: str) -> Path:
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (
        not value.strip()
        or posix.is_absolute()
        or windows.anchor
        or ".." in posix.parts
        or ".." in windows.parts
        or ":" in value
    ):
        raise DatasetError(f"expected a root-relative file path, got {value!r}")
    resolved = (root / Path(*windows.parts)).resolve()
    if not resolved.is_relative_to(root):
        raise DatasetError(f"path escapes the data root: {value!r}")
    if not resolved.is_file():
        raise DatasetError(f"file is missing or is not a regular file: {value!r}")
    return resolved


def check_dataset(root: Path, manifest_path: Path | None = None) -> dict[str, dict[str, Path]]:
    """Load the YAML or JSON manifest and resolve its declared files beneath the root."""
    try:
        root = root.expanduser().resolve(strict=True)
        if not root.is_dir():
            raise DatasetError(f"data root is not a directory: {root}")
        path = manifest_path if manifest_path is not None else root / "manifest.yaml"
        manifest = DatasetManifest.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, RuntimeError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise DatasetError(f"could not load dataset manifest: {exc}") from exc
    recordings: dict[str, dict[str, Path]] = {}
    errors: list[str] = []
    for name, recording in manifest.recordings.items():
        files: dict[str, Path] = {}
        assets = recording.model_dump(exclude={"split_lock"}, exclude_none=True)
        for kind, relative in assets.items():
            try:
                asset = _recording_file(root, relative)
                if recording.split_lock is not None and kind in {"image", "video"}:
                    with asset.open("rb") as handle:
                        digest = file_digest(handle, "sha256").hexdigest()
                    if digest != recording.split_lock.asset_sha256:
                        raise DatasetError(f"SHA-256 mismatch for {relative!r}")
                files[kind] = asset
            except (DatasetError, OSError, RuntimeError) as exc:
                errors.append(f"{name}.{kind}: {exc}")
        recordings[name] = files
    if errors:
        raise DatasetError("\n".join(errors))
    return recordings
