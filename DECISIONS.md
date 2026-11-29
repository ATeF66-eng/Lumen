# Lumen Decisions Log

Decisions are recorded here when they affect data contracts, privacy, event semantics, or the
ability to run the project. Dates use ISO 8601. Status is `accepted`, `proposed`, or `superseded`.

## D-001 - Python 3.11 project environment, CPU-first

- Date: 2026-11-29
- Status: accepted

The machine default is Python 3.14.2, which is newer than the tested ML stack. The project uses a
Python 3.11 virtual environment (3.11.9 is available locally) and targets `>=3.11,<3.13`.
PyTorch is CPU-first. `perception.device: auto` selects CUDA only when
`torch.cuda.is_available()` is true, otherwise CPU. Tests and CI are CPU-only and must never
require a GPU. After M2 works on CPU, the README will document an optional CUDA PyTorch install.

## D-002 - Timestamp provenance; never fabricate wall-clock time

- Date: 2026-11-29
- Status: accepted

Timestamp resolution order:

1. `--start-time` if provided (`timestamp_source: cli`).
2. Container metadata `creation_time` if present (`timestamp_source: container_metadata`).
3. Otherwise relative timestamps from video start: `timestamp = null`,
   `timestamp_source: video_relative`, with `video_time_s` always present and a logged warning.

A wall-clock timestamp is never invented. `--start-time` is optional for every run. Rules that
need wall-clock expectations (for example `unexpected_absence`) only run when the timestamp source
is trusted. The demo uses an explicitly synthetic fixed anchor and labels it `synthetic`.

## D-003 - Phone persistence starts at 3 seconds

- Date: 2026-11-29
- Status: accepted

`possible_phone_use` requires the phone-person association to persist for 3.0 seconds by default
(not 2.0 seconds) to reduce false alerts. The value is YAML-configurable. This is an untuned
starting point.

## D-004 - Defaults are untuned and must be revisited after real evaluation

- Date: 2026-11-29
- Status: accepted

Starting defaults are 5 FPS sampling, 5 s pre-roll / 8 s post-roll evidence, 3 s phone
persistence, 30 s absence, and 60 s inactivity. Inactivity remains disabled by default. These are
untuned assumptions, not validated production thresholds, and must be revisited after M8
evaluation on real footage.

## D-005 - M2 real-footage validation is deferred

- Date: 2026-11-29
- Status: accepted

No real pilot clip is available yet. M2 acceptance uses the synthetic/fake pipeline path.
Real-footage validation is tracked in PLAN.md: when a clip becomes available, run `lumen run`,
record detection quality and failure cases, and document the results. No restricted dataset is
downloaded automatically.

## D-006 - Head blur defaults on

- Date: 2026-11-29
- Status: accepted

All rendered video and evidence clips blur heads by default. Pose head keypoints are used when
visible; otherwise the top fraction of the person bbox is blurred. The blur is configurable but
must not be silently disabled. This is a privacy measure, not a claim of anonymization.

## D-007 - Shared database for CLI, API, and dashboard

- Date: 2026-11-29
- Status: accepted

SQLite is the default store (`lumen.db`); PostgreSQL is selected with `DATABASE_URL`. The pipeline,
FastAPI app, and Streamlit dashboard share a repository layer. For the Phase 1 MVP the dashboard
reads the database directly; the API remains the integration surface. SQLite uses WAL mode.

## D-008 - No face recognition, audio, or cross-camera identity

- Date: 2026-11-29
- Status: accepted

Track IDs are temporary integers assigned per run and per camera. Lumen stores no face
embeddings, face crops, biometric templates, audio, or cross-camera identity. No worker scoring or
per-person productivity metrics are produced.

## D-009 - Ultralytics AGPL-3.0 and no LICENSE file yet

- Date: 2026-11-29
- Status: accepted

Ultralytics YOLO is AGPL-3.0. Lumen deliberately has no `LICENSE` file in Phase 1. A project
license and the AGPL obligations must be reviewed before distribution. README and this log record
the TODO. Model weights are local artifacts and are not committed.

## D-010 - Native-pixel zones and foot-point containment

- Date: 2026-11-29
- Status: accepted

Zones are static polygons in native video pixel coordinates, validated against camera resolution.
A person is inside a zone when the bottom-center foot point of the bbox is inside the polygon.
Inference resizing maps coordinates back to native space. A resolution mismatch is a configuration
error, not a reason to scale silently.

## D-011 - Events are reviewable candidates

- Date: 2026-11-29
- Status: accepted

Event types are `zone_entry`, `possible_phone_use`, `unexpected_absence`, and
`inactivity_candidate`. Events describe observations only. They never infer intent, productivity,
or identity. The event engine uses debounce, hysteresis, cooldown, and merging. Every event starts
with `review_status: pending`; only a human review changes it.

## D-012 - Optional local API authentication

- Date: 2026-11-29
- Status: accepted

The API is local by default. If `LUMEN_API_KEY` is set, mutating and read endpoints require it via
an API-key dependency. If it is unset, the API runs open and logs a warning. No secret is ever
committed.

## D-013 - One fixed camera per run; offline recorded video

- Date: 2026-11-29
- Status: accepted

Phase 1 processes recorded video from one fixed camera per run. There is no live streaming, no
multi-camera fusion, and no cross-camera tracking. Zones are static for the duration of the run.

## D-014 - M1 frame records and run layout

- Date: 2026-11-29
- Status: accepted

M1 writes one `FrameResult` per processed frame to `frames.jsonl`, a `config.yaml` snapshot, and
`manifest.json` in the run directory. Detections and keypoints are empty until M2/M6. The
`timestamp` field is nullable; when no trusted wall-clock anchor exists it is `null` and
`video_time_s` carries the relative time. This keeps the "every record carries a timestamp field"
contract while refusing to fabricate a wall-clock value.

## D-015 - Run manifests expose uncommitted working trees

- Date: 2026-11-29
- Status: accepted

The run manifest records both `git_commit` and `git_dirty`. A dirty flag means the outputs came
from code that differs from the recorded commit. This prevents a manifest from implying that an
uncommitted run matches the named commit exactly.

## D-016 - Frame and flat detection records are both written

- Date: 2026-11-29
- Status: accepted

M2 writes `frames.jsonl` with one `FrameResult` per processed frame and detections embedded, plus
`detections.jsonl` with one flat `DetectionRecord` per detection. The flat rows repeat run, camera,
frame, video time, timestamp, and timestamp source so they can be filtered or evaluated without a
join. The duplication is intentional: frame-level reads stay convenient, and detection-level
evaluation stays simple.

## D-017 - Model identity is explicit and never invented

- Date: 2026-11-29
- Status: accepted

Ultralytics checkpoints do not expose a semantic model version. A YOLO checkpoint reports
`version: "sha256:<12 hex>"` computed from the local weight file, which is reproducible and honest.
ByteTrack has no weight version and reports `null`. Pose models are omitted from manifests until
M6 because the pipeline does not yet produce keypoints. The manifest `device` is the resolved
detector device (`cpu` or `cuda:N`), not the requested `auto` value.

## D-018 - Annotated video is H.264 at the effective processing FPS

- Date: 2026-11-29
- Status: accepted

Annotated video is encoded with imageio-ffmpeg/libx264 at the effective processing FPS, so playback
duration matches the sampled run rather than the source frame rate. Head blur is applied to the top
fraction of each person box before boxes, labels, and HUD text are drawn. The HUD shows camera,
video-relative time, and the wall-clock timestamp or an explicit unavailable line.

## D-019 - ByteTrack tracks persons only

- Date: 2026-11-29
- Status: accepted

Only person detections are passed to ByteTrack; cell-phone detections keep their detector identity
and `track_id: null`. This avoids treating a phone as a persistent object track and keeps the
future phone-use rule anchored to the person track. The `lap` dependency is declared because
ByteTrack requires it. BoT-SORT is accepted by the config schema but rejected at runtime until a
later milestone implements it; there is no silent fallback.

## D-020 - Zone containment is boundary-inclusive and foot-point based

- Date: 2026-11-29
- Status: accepted

Zone containment uses shapely prepared polygons with `covers` on the bbox bottom-center foot
point `((x1+x2)/2, y2)`. A point exactly on a polygon boundary counts as inside; this avoids
frame-to-frame flicker when a worker stands on a painted line. Polygons are validated for finite
coordinates, positive area, and non-self-intersection, and must lie within the configured camera
resolution. Disabled zones and zones with `emit_entry: false` are skipped entirely. A camera or
resolution mismatch is a configuration error, never a silent scale.

## D-021 - Event lifecycle opens on debounce and exports only closed events

- Date: 2026-11-29
- Status: accepted

The shared event engine keys an event by `(rule_id, camera_id, track_id, zone_id/workstation_id)`.
Debounce counts consecutive active frames before opening; the event start is the first frame of
the active streak, not the frame that crossed the threshold. Hysteresis counts consecutive
inactive frames before closing; the event end is the last active frame. Cooldown suppresses a new
event for the same key for a configured period after close. Consecutive active hits merge into one
open event. Closed events are exported immediately; events still open at EOF are exported with
`open_at_end`. The engine exposes the event ids observed on the current frame so evidence only
updates keyframes on frames where the event is actually active.

## D-022 - Evidence clips and keyframes are review artifacts, not training data

- Date: 2026-11-29
- Status: accepted

Each event gets one H.264 MP4 clip with the configured pre-roll and post-roll at the effective
processing FPS, plus up to three JPEG keyframes: first active, peak-confidence active, and last
active, deduplicated by time. Clips are rendered from a raw-frame ring buffer through the same
blur/annotation policy as the annotated video, so pre-roll frames cannot leak unblurred heads.
Evidence paths are run-relative and validated without `..`. Evidence is written for human review;
it is not a face or identity dataset, and no cross-camera linkage is stored.

## D-023 - The offline demo is synthetic and explicitly labeled

- Date: 2026-11-29
- Status: accepted

`lumen demo` generates its own synthetic video, detection script, zones, and workstation profile,
then runs the real ingestion/event/evidence pipeline with `FakeDetector`/`FakeTracker`. It uses a
fixed synthetic timestamp anchor (`timestamp_source: synthetic`) and never downloads weights or
touches the network. The scenario intentionally shows a phone near the worker and an empty station
after the worker leaves, but the phone and absence rules stay disabled until M7; M3 only emits the
`zone_entry` candidate. Demo output is written under `outputs/` and is gitignored.
