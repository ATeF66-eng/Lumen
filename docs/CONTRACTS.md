# Lumen Contracts

This document defines the boundaries between modules. If a change affects one of these contracts,
update the schemas, this document, and the tests together.

## 1. Schema version and provenance

Phase 1 uses `schema_version: "1.0"`. Public contracts live in `src/lumen/schemas.py` and are
exported to `schemas/*.json` by `lumen export-schemas`.

Every record that describes a moment in a video carries:

- `schema_version`
- `camera_id`
- `video_time_s`
- `timestamp` (wall clock, ISO 8601 UTC) or `null`
- `timestamp_source`
- `track_id` where a person/object track is relevant
- `confidence` where a model or rule produced a score, with an explicit basis on events
- model name/version where a model produced the value

Unknown values are explicit `null`. Missing evidence never becomes a guessed value.

## 2. Timestamp policy

Resolution order for a run:

1. `--start-time` with a timezone (`timestamp_source: cli`).
2. Container `creation_time` metadata with a timezone (`timestamp_source: container_metadata`).
3. Relative time only: `timestamp = null`, `timestamp_source: video_relative`, and a warning.

The demo uses an explicit synthetic anchor (`timestamp_source: synthetic`). File modification
time and run start time are not wall-clock anchors. A naive `--start-time` or creation time is
rejected or ignored rather than assumed to be UTC.

Wall-clock-dependent rules such as `unexpected_absence` must check `timestamp_source`. When the
source is `video_relative`, they record an internal `insufficient_evidence` reason and emit no
event.

## 3. Coordinate spaces

- Source video: native pixels, origin top-left.
- Detection bbox: `[x1, y1, x2, y2]` in native pixels, floats.
- Keypoints: `(x, y, visibility)` in native pixels; missing joints are `(null, null, 0)`.
- Zone polygons: native pixels, validated against the configured camera resolution.
- Inference resize: `VideoReader` returns `image` (resized) and `original` (native) plus
  `scale_x`/`scale_y`. Perception backends must map detections back to native coordinates before
  returning them. Stored coordinates are always native.
- Foot point for zone containment: `((x1 + x2) / 2, y2)`.

A camera/zone resolution mismatch is a configuration error. Do not scale zones silently.

## 4. Modules

### `lumen.schemas`

Input: Python values from modules. Output: validated Pydantic v2 models and JSON Schemas.

Public models: `Detection`, `Keypoints`, `FrameResult`, `Event`, `Zone`, `ZonesFile`,
`WorkstationProfile`, `RunManifest`, `CameraMetadata`, `ModelInfo`, `EventEvidence`.

Invariants include: finite bboxes with positive area, confidence in `[0, 1]`, COCO-17 keypoint
order, consistent timestamps, event end >= start, review timestamps for reviewed events, and
run-relative evidence paths without `..`.

### `lumen.config`

Input: a YAML path, optional environment variables (`LUMEN_*`). Output: `LoadedConfig` containing
an `AppConfig`, resolved zone/workstation files, and a deterministic SHA-256 `config_hash`.

Unknown YAML keys are rejected. Referenced files are resolved relative to the config file, then
the current working directory. Cross-file checks: camera ids match, zone/workstation resolutions
match the camera, workstation zone ids exist, and workstation ids are unique.

Environment settings (`lumen.config.Settings`): `LUMEN_DATABASE_URL`, `LUMEN_API_KEY`,
`LUMEN_OUTPUT_DIR`, `LUMEN_HOST`, `LUMEN_PORT`, `LUMEN_DASHBOARD_PORT`, `LUMEN_LOG_LEVEL`,
`LUMEN_LOG_FORMAT`. No secret is committed.

### `lumen.ingestion.sampling`

Input: source FPS, target FPS, video timestamp. Output: accept/skip decision.

Uses a timestamp schedule rather than a fixed stride. If the target exceeds the source rate,
every source frame is accepted and `effective_fps` reports the source ceiling.

### `lumen.ingestion.camera`

Input: optional CLI start time, video path, optional pre-probed container creation time. Output:
`TimestampAnchor` and `TimestampMapper`.

Never fabricates a wall-clock time. Logs a warning when only relative time is available.

### `lumen.ingestion.video`

Input: video path, target FPS, max inference width, optional max frames. Output:
`VideoMetadata` and an iterator of `FrameSample` records.

`FrameSample` contains `frame_index`, `video_time_s` (frame index / source FPS), `image`
(inference size), `original` (native), and scale factors. The reader decodes sequentially and can
only be iterated once.

### `lumen.pipeline.writers`

Input: Pydantic records or dictionaries. Output: UTF-8 JSONL with LF newlines, or indented JSON.

### `lumen.pipeline.manifest`

Input: run identity, loaded config, video metadata, timestamp anchor, outputs, counts, status.
Output: `RunManifest` with git commit, `git_dirty`, config hash, model identities, FPS,
start/end, device, seed, Python/platform, and output paths.

Model versions are `null` until a backend reports them. No version is invented.

### `lumen.pipeline.run`

Input: video path, camera id, `LoadedConfig`, optional start time/output dir/max frames/run id.
Output: run directory containing `config.yaml`, `frames.jsonl` (M1), `manifest.json`.

M1 writes empty `detections`/`keypoints`. M2 adds detection/tracking/annotation outputs to the
same layout. A failure after the video opens still writes a `failed` manifest.

### `lumen.cli`

Input: command-line arguments. Output: files, exit codes, user-facing summaries, structured logs.

Commands implemented in M1: `run` (ingestion), `export-schemas`, `validate-config`, `version`.
Commands reserved for later milestones fail with exit code 2 and a milestone message.

## 5. Event lifecycle contract (M3+)

- A rule evaluates observations and asks the shared lifecycle manager to open/update/close an
  event keyed by `(rule_id, camera_id, track_id, zone_id/workstation_id)`.
- Debounce: N consecutive active frames before opening.
- Hysteresis: M consecutive inactive frames before closing.
- Cooldown: no new event for the same key for a configured period after close.
- Merge: one open event absorbs consecutive active hits; do not emit one event per frame.
- Export closed events. Events still open at EOF are marked `open_at_end`.
- Every event starts `review_status: pending`; only a human review changes it.
- Rules record effective params and a human-readable observation-only explanation.

## 6. Perception interfaces (M2+)

```text
Detector.detect(frame, frame_index, camera_id) -> list[Detection]
Tracker.update(detections, frame) -> list[Detection]  # track_id populated
PoseEstimator.estimate(frame, detections) -> list[Keypoints]
```

Backends must be swappable (YOLO/ByteTrack first; RT-DETR/RTMPose/BoT-SORT later). Tests use
`FakeDetector`/`FakeTracker`/`FakePose` and never require weights, network, or a GPU.

## 7. Storage/API contracts (M4+)

- `runs` stores run manifests and status.
- `events` stores final candidate events with review fields.
- `clips` stores evidence paths, time ranges, and frame counts.
- `audit_log` stores every review change: timestamp, action, previous value, new value, note,
  actor.
- `GET /clips/{id}` serves only files under the configured output root; reject traversal.
- Optional API key auth uses `LUMEN_API_KEY`; when unset, the API logs a warning.

The dashboard reads the same repository. It does not bypass review/audit logic.

## 8. Privacy and safety invariants

- No face recognition, face embeddings, face crops, audio, or cross-camera re-identification.
- Track IDs are temporary, per-camera, and reset per run.
- Head blur is on by default for all rendered video and evidence clips.
- No worker scoring, productivity metrics, intent inference, or machine/safety integration.
- No restricted dataset downloads; only user-provided and synthetic data.

## 9. Failure behavior

- Invalid config: `ConfigError`, CLI exit 1, no partial success message.
- Unreadable video: `VideoError`, CLI exit 1.
- Pipeline exception after video open: failed manifest with error text, then re-raise.
- Insufficient evidence: internal diagnostic, no event.
- Missing model version/device: explicit `null` or `n/a`, never a fabricated value.
