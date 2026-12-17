"""Multi-camera Demo Mode manifest loading and shared-timeline seeding (D0)."""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import yaml
from pydantic import ValidationError, field_validator, model_validator

from lumen.config import (
    ConfigError,
    LoadedConfig,
    current_public_demo_seed_scope,
    get_settings,
    load_config,
    unsafe_demo_output_reason,
    with_config,
)
from lumen.context.zones import ZoneError, read_zones_file, validate_zones_file
from lumen.demo.scenario import DemoError
from lumen.demo.synthetic import (
    DEMO_HEIGHT,
    DEMO_START_TIME,
    DEMO_WIDTH,
    DEMO_ZONE_POLYGON,
    build_detection_script,
    render_source_video,
)
from lumen.ingestion.camera import TimestampAnchor
from lumen.perception.fake import FakeDetector, FakePose, FakeTracker
from lumen.pipeline.run import run_ingestion
from lumen.schemas import (
    LumenModel,
    RunManifest,
    TimestampSource,
    Zone,
    ZoneKind,
    ZonesFile,
    ensure_utc,
    utcnow,
)
from lumen.storage import Repository

logger = logging.getLogger(__name__)

DEFAULT_DEMO_MANIFEST = Path("demo/demo.yaml")
DEMO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_demo_id(value: str) -> str:
    """Validate that ``demo_id`` is a safe single-segment identifier.

    Accepted format: ``^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`` (1 to 64 ASCII
    alphanumerics, underscores, or hyphens, starting with an alphanumeric).
    Rejects path separators, ``.`` / ``..`` traversal, null bytes, and
    leading/trailing whitespace before use in run IDs or filesystem metadata.
    """
    if not isinstance(value, str):
        raise ValueError("demo_id must be a string")
    if "\x00" in value or value != value.strip():
        raise ValueError("demo_id must not contain null bytes or surrounding whitespace")
    if "/" in value or "\\" in value or ".." in value or value in {".", ".."}:
        raise ValueError("demo_id must not contain path separators or traversal components")
    if not DEMO_ID_PATTERN.fullmatch(value):
        raise ValueError(
            "demo_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
        )
    return value


class DemoCameraSpec(LumenModel):
    """One camera slot inside a multi-camera Demo Mode manifest."""

    id: str
    display_name: str
    area: str
    video_path: str
    config_path: str = "configs/default.yaml"
    zones_file: str | None = None
    loop_length_s: float
    offset_s: float = 0.0
    max_frames: int | None = None

    @field_validator("id", "display_name", "area", "video_path", "config_path")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("demo camera fields must be non-empty")
        return stripped

    @field_validator("loop_length_s")
    @classmethod
    def _positive_loop(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError("loop_length_s must be positive")
        return float(value)

    @field_validator("offset_s")
    @classmethod
    def _non_negative_offset(cls, value: float) -> float:
        if value < 0.0:
            raise ValueError("offset_s must be non-negative")
        return float(value)

    @field_validator("max_frames")
    @classmethod
    def _positive_max_frames(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("max_frames must be at least 1")
        return value


class DemoManifest(LumenModel):
    """Manifest defining cameras synced onto one shared synthetic wall-clock timeline."""

    schema_version: str = "1.0"
    demo_id: str = "demo-site-v1"
    title: str = "Lumen Multi-Camera Demo Replay"
    timeline_start: datetime = DEMO_START_TIME
    loop_duration_s: float = 40.0
    cameras: list[DemoCameraSpec]

    @field_validator("demo_id")
    @classmethod
    def _valid_demo_id(cls, value: str) -> str:
        return validate_demo_id(value)

    @field_validator("title")
    @classmethod
    def _non_empty_meta(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("manifest metadata fields must be non-empty")
        return stripped

    @field_validator("timeline_start")
    @classmethod
    def _utc_timeline_start(cls, value: datetime) -> datetime:
        normalized = ensure_utc(value)
        assert normalized is not None
        return normalized

    @field_validator("loop_duration_s")
    @classmethod
    def _positive_loop_duration(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError("loop_duration_s must be positive")
        return float(value)

    @model_validator(mode="after")
    def _unique_camera_ids(self) -> DemoManifest:
        if not self.cameras:
            raise ValueError("cameras must contain at least one camera")
        seen: set[str] = set()
        for camera in self.cameras:
            if camera.id in seen:
                raise ValueError(f"duplicate camera id in demo manifest: {camera.id!r}")
            seen.add(camera.id)
        return self


class DemoSeedCameraResult(LumenModel):
    """Persisted metadata for one seeded camera run on the shared demo timeline."""

    camera_id: str
    display_name: str
    area: str
    run_id: str
    output_dir: str
    annotated_video: str | None = None
    zones_file: str | None = None
    loop_length_s: float
    offset_s: float
    timeline_start: datetime
    duration_s: float
    processed_frames: int
    event_count: int
    used_synthetic_fallback: bool = False


class DemoSeedSession(LumenModel):
    """Session index written beside seeded runs for synchronized Demo Mode playback."""

    schema_version: str = "1.0"
    demo_id: str
    title: str
    manifest_path: str
    timeline_start: datetime
    loop_duration_s: float
    timestamp_source: TimestampSource = TimestampSource.SYNTHETIC
    seeded_at: datetime
    database_url: str
    cameras: list[DemoSeedCameraResult]


def _redact_db_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.password is None:
        return url
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{parsed.username}:***@{host}" if parsed.username else host
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def _resolve_relative(raw_path: str, manifest_dir: Path, repo_root: Path | None) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()
    from_manifest = (manifest_dir / candidate).resolve()
    if from_manifest.exists():
        return from_manifest
    if repo_root is not None:
        from_root = (repo_root / candidate).resolve()
        if from_root.exists():
            return from_root
        return from_root
    return (Path.cwd().resolve() / candidate).resolve()


def _detect_repo_root(start: Path) -> Path | None:
    for parent in (start, *start.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "lumen").is_dir():
            return parent
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").is_file() and (cwd / "src" / "lumen").is_dir():
        return cwd
    return None


def load_demo_manifest(manifest_path: Path) -> DemoManifest:
    """Load and validate a multi-camera Demo Mode YAML manifest."""
    path = Path(manifest_path).resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DemoError(f"cannot read demo manifest {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise DemoError(f"invalid YAML in demo manifest {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DemoError(f"demo manifest root must be a mapping: {path}")
    try:
        return DemoManifest.model_validate(raw)
    except ValidationError as exc:
        raise DemoError(f"invalid DemoManifest in {path}:\n{exc}") from exc


def _needs_local_weights_missing(loaded: LoadedConfig, repo_root: Path | None) -> bool:
    """Return true when a YOLO config points to an absent local weight under models/."""
    detector = loaded.config.perception.detector
    if detector.backend != "yolo":
        return False
    checks: list[str] = [detector.model]
    if loaded.config.perception.pose.enabled and loaded.config.perception.pose.backend == "yolo":
        checks.append(loaded.config.perception.pose.model)
    if loaded.config.perception.phone_detection.model:
        checks.append(loaded.config.perception.phone_detection.model)
    if loaded.config.perception.ppe.enabled:
        checks.append(loaded.config.perception.ppe.model)
    for model_ref in checks:
        if "/" in model_ref or "\\" in model_ref:
            candidate = _resolve_relative(model_ref, loaded.path.parent, repo_root)
            if not candidate.exists():
                return True
    return False


def _override_camera_config(
    loaded: LoadedConfig,
    *,
    camera: DemoCameraSpec,
    zones_path: Path | None,
    zones_override: ZonesFile | None,
) -> LoadedConfig:
    data: dict[str, Any] = loaded.config.model_dump(mode="json")
    data["camera"]["id"] = camera.id
    data["camera"]["name"] = camera.display_name
    data["camera"]["location"] = camera.area
    data["output"]["write_db"] = True
    data["output"]["write_jsonl"] = True
    data["output"]["annotated_video"] = True
    if zones_override is not None:
        data["camera"]["resolution"] = list(zones_override.resolution)
        if zones_path is not None:
            data["context"]["zones_file"] = str(zones_path)
    try:
        updated_cfg = type(loaded.config).model_validate(data)
    except ValidationError as exc:
        raise DemoError(f"invalid config override for camera {camera.id!r}:\n{exc}") from exc
    if zones_override is not None:
        return with_config(
            loaded,
            updated_cfg,
            comment="Demo Mode seeded configuration",
            zones=zones_override,
            zones_path=zones_path,
            workstations=(),
            workstation_paths=(),
        )
    return with_config(loaded, updated_cfg, comment="Demo Mode seeded configuration")


def _scale_polygon_to_demo(
    polygon: list[tuple[float, float]],
    source_resolution: tuple[int, int],
) -> list[tuple[float, float]]:
    src_w, src_h = source_resolution
    scale_x = DEMO_WIDTH / float(src_w)
    scale_y = DEMO_HEIGHT / float(src_h)
    return [(round(float(x) * scale_x, 1), round(float(y) * scale_y, 1)) for x, y in polygon]


def _synthetic_fallback_config(
    loaded: LoadedConfig,
    *,
    camera: DemoCameraSpec,
    existing_zones: ZonesFile | None,
) -> LoadedConfig:
    data: dict[str, Any] = loaded.config.model_dump(mode="json")
    data["camera"]["id"] = camera.id
    data["camera"]["name"] = camera.display_name
    data["camera"]["location"] = camera.area
    data["camera"]["resolution"] = [DEMO_WIDTH, DEMO_HEIGHT]
    data["camera"]["fps"] = 10.0
    data["ingestion"]["target_fps"] = 5.0
    data["perception"]["detector"]["backend"] = "fake"
    data["perception"]["detector"]["model"] = "fake-detector"
    data["perception"]["detector"]["classes"] = ["person", "cell phone"]
    data["perception"]["detector"]["device"] = "cpu"
    data["perception"]["detector"]["half"] = False
    data["perception"]["tracker"]["backend"] = "fake"
    data["perception"]["pose"]["enabled"] = True
    data["perception"]["pose"]["backend"] = "fake"
    data["perception"]["pose"]["model"] = "fake-pose"
    data["perception"]["pose"]["device"] = "cpu"
    data["perception"]["phone_detection"]["mode"] = "full_frame"
    data["perception"]["phone_detection"]["model"] = None
    data["perception"]["ppe"]["enabled"] = False
    data["evidence"]["pre_roll_s"] = 2.0
    data["evidence"]["post_roll_s"] = 3.0
    data["evidence"]["head_blur"]["enabled"] = True
    data["evidence"]["head_blur"]["apply_to_annotated_video"] = True
    data["evidence"]["head_blur"]["apply_to_evidence"] = True
    data["output"]["annotated_video"] = True
    data["output"]["write_jsonl"] = True
    data["output"]["write_db"] = True
    data["context"]["zones_file"] = None
    data["context"]["workstation_files"] = []
    data["context"]["machine_telemetry_file"] = None

    updated_cfg = type(loaded.config).model_validate(data)
    zone_kind = (
        existing_zones.zones[0].kind
        if existing_zones is not None and existing_zones.zones
        else ZoneKind.WORK_AREA
    )
    fallback_zone_list: list[Zone] = [
        Zone(
            id="demo_zone_1",
            name=f"{camera.area} Zone",
            camera_id=camera.id,
            resolution=(DEMO_WIDTH, DEMO_HEIGHT),
            polygon=list(DEMO_ZONE_POLYGON),
            kind=zone_kind,
            emit_entry=True,
            enabled=True,
            notes="Synthetic fallback polygon for offline Demo Mode seeding.",
        )
    ]
    if existing_zones is not None and len(existing_zones.zones) > 1:
        for extra_zone in existing_zones.zones[1:]:
            if extra_zone.kind is not ZoneKind.RESTRICTED or not extra_zone.enabled:
                continue
            fallback_zone_list.append(
                Zone(
                    id=extra_zone.id,
                    name=extra_zone.name,
                    camera_id=camera.id,
                    resolution=(DEMO_WIDTH, DEMO_HEIGHT),
                    polygon=_scale_polygon_to_demo(
                        extra_zone.polygon,
                        existing_zones.resolution,
                    ),
                    kind=ZoneKind.RESTRICTED,
                    emit_entry=extra_zone.emit_entry,
                    enabled=extra_zone.enabled,
                    notes=extra_zone.notes,
                )
            )
    fallback_zones = ZonesFile(
        camera_id=camera.id,
        resolution=(DEMO_WIDTH, DEMO_HEIGHT),
        zones=fallback_zone_list,
    )
    return with_config(
        replace(loaded, machine_telemetry=None, machine_telemetry_path=None),
        updated_cfg,
        comment="Demo Mode synthetic fallback configuration",
        zones=fallback_zones,
        zones_path=None,
        workstations=(),
        workstation_paths=(),
    )


def seed_demo_manifest(
    *,
    manifest_path: Path,
    output_dir: Path = Path("outputs/demo_seed"),
    force: bool = False,
    fallback_synthetic: bool = False,
    force_synthetic: bool = False,
    repository: Repository | None = None,
    database_url: str | None = None,
    write_session_marker: bool = True,
    allow_nonempty_output: bool = False,
) -> DemoSeedSession:
    """Run the demo pipeline across all cameras in ``manifest_path`` onto one synthetic clock.

    ``force_synthetic`` always uses deterministic generated footage and fake backends,
    regardless of whether local videos or model weights exist. Public demonstration startup
    uses it so a hosted instance never depends on private operational media or weights.
    When ``allow_nonempty_output`` is true, the caller has already verified directory
    ownership and cleared owned camera subdirectories, so ``output_dir`` itself is never
    recursively deleted.
    """
    unsafe_reason = unsafe_demo_output_reason(output_dir)
    if unsafe_reason is not None:
        raise DemoError(f"refusing demo seed output {output_dir}: {unsafe_reason}")

    settings = get_settings()
    resolved_out = Path(output_dir).resolve()
    if settings.is_public_demo:
        scope = current_public_demo_seed_scope()
        if scope is None:
            raise DemoError(
                "Demo seeding is disabled in public demonstration mode. "
                "Set LUMEN_DEMO_MODE=normal for local or production seeding."
            )
        if (
            not force_synthetic
            or force
            or resolved_out != scope.output_dir
            or database_url != scope.database_url
            or repository is not None
        ):
            raise DemoError(
                "Public demonstration seeding only permits controlled synthetic initialization "
                "into the isolated public demo storage."
            )

    resolved_manifest = Path(manifest_path).resolve()
    manifest = load_demo_manifest(resolved_manifest)
    try:
        validated_demo_id = validate_demo_id(manifest.demo_id)
    except ValueError as exc:
        raise DemoError(f"invalid demo_id in manifest: {exc}") from exc
    manifest_dir = resolved_manifest.parent
    repo_root = _detect_repo_root(manifest_dir)

    if resolved_out.exists() and not resolved_out.is_dir():
        raise DemoError(f"demo seed output path is not a directory: {resolved_out}")
    if not allow_nonempty_output and resolved_out.exists() and any(resolved_out.iterdir()):
        if not force:
            raise DemoError(
                f"demo seed output directory is not empty: {resolved_out}. "
                "Pass --force to replace it."
            )
        shutil.rmtree(resolved_out)
    resolved_out.mkdir(parents=True, exist_ok=True)

    resolved_database_url = database_url or settings.effective_database_url
    sqlite_creator = scope.sqlite_creator if settings.is_public_demo and scope is not None else None
    owns_repo = repository is None
    active_repo = repository or Repository.from_url(
        resolved_database_url,
        sqlite_creator=sqlite_creator,
        sqlite_journal_mode="DELETE" if sqlite_creator is not None else None,
    )
    if owns_repo:
        active_repo.initialize()

    seeded_at = utcnow()
    run_stamp = f"{seeded_at.strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"
    results: list[DemoSeedCameraResult] = []

    try:
        for camera in manifest.cameras:
            cfg_path = _resolve_relative(camera.config_path, manifest_dir, repo_root)
            try:
                loaded = load_config(cfg_path)
            except ConfigError as exc:
                raise DemoError(f"camera {camera.id!r} config failed: {exc}") from exc

            zones_path: Path | None = None
            zones_override: ZonesFile | None = loaded.zones
            if camera.zones_file is not None:
                zones_path = _resolve_relative(camera.zones_file, manifest_dir, repo_root)
                try:
                    raw_zones = read_zones_file(zones_path)
                    zones_override = raw_zones.model_copy(
                        update={
                            "camera_id": camera.id,
                            "zones": [
                                zone.model_copy(update={"camera_id": camera.id})
                                for zone in raw_zones.zones
                            ],
                        }
                    )
                    validate_zones_file(zones_override)
                except (ZoneError, ValueError) as exc:
                    raise DemoError(
                        f"camera {camera.id!r} zones file failed ({zones_path}): {exc}"
                    ) from exc

            video_path = _resolve_relative(camera.video_path, manifest_dir, repo_root)
            use_synthetic = bool(force_synthetic)
            if not use_synthetic and not video_path.exists():
                if not fallback_synthetic:
                    raise DemoError(
                        f"demo video not found for camera {camera.id!r}: {video_path}. "
                        "Provide the video or pass --fallback-synthetic."
                    )
                use_synthetic = True
            elif not use_synthetic and _needs_local_weights_missing(loaded, repo_root):
                if not fallback_synthetic:
                    raise DemoError(
                        f"configured model weights missing for camera {camera.id!r}. "
                        "Place the weights in models/ or pass --fallback-synthetic."
                    )
                use_synthetic = True

            if "/" in camera.id or "\\" in camera.id or camera.id in {".", ".."}:
                raise DemoError(f"invalid demo camera id {camera.id!r}")
            cam_out_dir = resolved_out / camera.id
            if cam_out_dir.is_symlink():
                raise DemoError(f"camera output directory must not be a symlink: {cam_out_dir}")
            if cam_out_dir.resolve().parent != resolved_out:
                raise DemoError(f"camera output directory escaped demo output: {cam_out_dir}")
            if allow_nonempty_output and cam_out_dir.exists() and any(cam_out_dir.iterdir()):
                raise DemoError(
                    f"camera output directory is not empty before seeding: {cam_out_dir}"
                )
            cam_out_dir.mkdir(parents=True, exist_ok=True)
            cam_anchor = TimestampAnchor(
                wall_clock=manifest.timeline_start + timedelta(seconds=camera.offset_s),
                source=TimestampSource.SYNTHETIC,
            )
            run_id = f"{validated_demo_id}_{camera.id}_{run_stamp}"

            if use_synthetic:
                logger.warning(
                    "seeding camera with synthetic fallback footage",
                    extra={"context": {"camera_id": camera.id, "missing_video": str(video_path)}},
                )
                cam_cfg = _synthetic_fallback_config(
                    loaded,
                    camera=camera,
                    existing_zones=zones_override,
                )
                restricted_zone = next(
                    (
                        zone
                        for zone in (cam_cfg.zones.zones if cam_cfg.zones is not None else ())
                        if zone.kind is ZoneKind.RESTRICTED
                        and zone.enabled
                        and zone.id != "demo_zone_1"
                    ),
                    None,
                )
                fallback_video = cam_out_dir / "source_synthetic.mp4"
                render_source_video(fallback_video, restricted_zone=restricted_zone)
                run_result = run_ingestion(
                    video_path=fallback_video,
                    camera_id=camera.id,
                    loaded_config=cam_cfg,
                    timestamp_anchor=cam_anchor,
                    output_dir=cam_out_dir,
                    max_frames=camera.max_frames,
                    run_id=run_id,
                    probe_container=False,
                    synthetic_input=True,
                    detector=FakeDetector(build_detection_script(restricted_zone=restricted_zone)),
                    tracker=FakeTracker(),
                    pose_estimator=FakePose(),
                    repository=active_repo,
                )
            else:
                cam_cfg = _override_camera_config(
                    loaded,
                    camera=camera,
                    zones_path=zones_path or loaded.zones_path,
                    zones_override=(
                        zones_override.model_copy(
                            update={
                                "camera_id": camera.id,
                                "zones": [
                                    z.model_copy(update={"camera_id": camera.id})
                                    for z in zones_override.zones
                                ],
                            }
                        )
                        if zones_override is not None
                        else None
                    ),
                )
                run_result = run_ingestion(
                    video_path=video_path,
                    camera_id=camera.id,
                    loaded_config=cam_cfg,
                    timestamp_anchor=cam_anchor,
                    output_dir=cam_out_dir,
                    max_frames=camera.max_frames,
                    run_id=run_id,
                    probe_container=False,
                    repository=active_repo,
                )

            run_manifest = RunManifest.model_validate_json(
                run_result.manifest_path.read_text(encoding="utf-8")
            )
            annotated_rel = (
                "annotated.mp4" if (cam_out_dir / "annotated.mp4").is_file() else None
            )
            results.append(
                DemoSeedCameraResult(
                    camera_id=camera.id,
                    display_name=camera.display_name,
                    area=camera.area,
                    run_id=run_result.run_id,
                    output_dir=str(cam_out_dir),
                    annotated_video=annotated_rel,
                    zones_file=camera.zones_file,
                    loop_length_s=camera.loop_length_s,
                    offset_s=camera.offset_s,
                    timeline_start=cam_anchor.wall_clock,
                    duration_s=run_manifest.duration_s,
                    processed_frames=run_result.processed_frames,
                    event_count=run_result.event_count,
                    used_synthetic_fallback=use_synthetic,
                )
            )
    finally:
        if owns_repo:
            active_repo.dispose()

    session = DemoSeedSession(
        demo_id=manifest.demo_id,
        title=manifest.title,
        manifest_path=str(resolved_manifest),
        timeline_start=manifest.timeline_start,
        loop_duration_s=manifest.loop_duration_s,
        seeded_at=seeded_at,
        database_url=_redact_db_url(resolved_database_url),
        cameras=results,
    )
    if write_session_marker:
        session_path = resolved_out / "demo_session.json"
        temporary = session_path.with_suffix(".json.tmp")
        if session_path.is_symlink() or temporary.is_symlink():
            raise DemoError("demo session marker path must not be a symlink")
        temporary.write_text(
            session.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(session_path)
    return session
