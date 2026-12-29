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
- Status: superseded by [D-051](#d-051---head-blur-is-deployment-specific)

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
- Status: accepted; the identity-storage parts are superseded by
  [D-052](#d-052---registered-workers-are-identified-by-printed-tags)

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
`manifest.json` in the run directory. M1 started with empty detections and keypoints; M2 and M6
filled them. The `timestamp` field is nullable; when no trusted wall-clock anchor exists it is
`null` and `video_time_s` carries the relative time. This keeps the "every record carries a
timestamp field" contract while refusing to fabricate a wall-clock value.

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
ByteTrack has no weight version and reports `null`. Pose models appear in the manifest only when
pose is enabled and report the same checkpoint content identity. The manifest `device` is the
resolved detector device (`cpu` or `cuda:N`), not the requested `auto` value.

## D-018 - Annotated video is H.264 at the effective processing FPS

- Date: 2026-11-29
- Status: accepted

Annotated video is encoded with imageio-ffmpeg/libx264 at the effective processing FPS, so playback
duration matches the sampled run rather than the source frame rate. Head blur uses visible face
keypoints when pose is available and otherwise falls back to the top fraction of each person box.
It runs before boxes, labels, and HUD text are drawn. The HUD shows camera, video-relative time,
and the wall-clock timestamp or an explicit unavailable line.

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
active, deduplicated by time. Clips are rendered from a raw-frame ring buffer using the configured
evidence annotation policy. It applies to pre-roll, the active interval, and post-roll.
Evidence paths are run-relative and validated without `..`. Evidence is written for human review;
it is not a face or identity dataset, and no cross-camera linkage is stored.

## D-023 - The offline demo is synthetic and explicitly labeled

- Date: 2026-11-29
- Status: accepted

`lumen demo` generates its own synthetic video, detection script, zones, and workstation profile,
then runs the real ingestion/event/evidence pipeline with `FakeDetector`/`FakeTracker`/`FakePose`.
It uses a fixed synthetic timestamp anchor (`timestamp_source: synthetic`) and never downloads
weights or touches the network. The scenario intentionally shows a phone near the worker and an
empty station after the worker leaves, but the phone and absence rules stay disabled until M7; M3
only emits the `zone_entry` candidate. M6 also writes deterministic pose keypoints and movement
feature windows. Demo output is written under `outputs/` and is gitignored.

## D-024 - The database is a queryable projection over the JSON artifacts

- Date: 2026-11-29
- Status: accepted

Completed runs, events, clips, and audit rows are stored in SQLAlchemy 2.0 tables when
`output.write_db` is true. Each row keeps the full validated manifest/event JSON alongside indexed
scalar columns, so the database can filter quickly without becoming a second source of truth.
SQLite is the default (`lumen.db`, WAL, foreign keys on, busy timeout); PostgreSQL is selected with
`DATABASE_URL` or `LUMEN_DATABASE_URL`, and the optional `postgres` extra installs psycopg 3.
Tables are created at startup because Phase 1 has no migration tool. Saving a run is atomic and
replaces an existing run id only when the caller asks for replacement; failed pipeline runs keep
their on-disk failed manifest and are not persisted.

## D-025 - Reviews are explicit transitions with append-only audit rows

- Date: 2026-11-29
- Status: accepted

A pipeline event starts `pending`. A human may move it to `confirmed`, `dismissed`, or `uncertain`,
and may correct that decision later; the API never accepts `pending` as a review. Every accepted
change updates the event and appends one audit row in the same transaction, with timestamp, action,
previous value, new value, note, and actor (`api` when `LUMEN_API_KEY` is configured, otherwise
`local`). Audit rows are append-only. Purging an event sets its audit rows' event id to `null`
instead of deleting them, so the review trail survives evidence retention.

## D-026 - The local API is optional-key and clip serving is root-confined

- Date: 2026-11-29
- Status: accepted

`lumen serve` binds to the configured local host by default. `/health` is always open; when
`LUMEN_API_KEY` is set, every data endpoint requires the matching `X-API-Key` header. Without a key
the API is intentionally usable for local review and logs a startup warning. Clip responses resolve
the stored run-relative path under the registered run output root and reject absolute paths,
traversal, and missing files. `POST /runs` registers an externally produced manifest; it does not
accept arbitrary events, which keeps event creation in the pipeline.

## D-027 - Purge uses event time and keeps runs and audit history

- Date: 2026-11-29
- Status: accepted

`lumen purge --older-than-days N` selects events whose `start_timestamp` is older than the cutoff;
video-relative events without a wall clock use `created_at`. It deletes the event rows and their
clip/keyframe files, keeps the run rows and review audit history, and appends one purge audit
summary row. `--dry-run` computes the same counts without deleting rows or files. Files outside the
run root are skipped and counted as unsafe rather than followed; missing files are counted without
aborting. Retention is manual in Phase 1: there is no scheduler and no automatic deletion.

## D-028 - Local review cannot be exposed by accident

- Date: 2026-11-29
- Status: accepted

`lumen serve` refuses a non-loopback bind when `LUMEN_API_KEY` is unset and prints an actionable
error before uvicorn starts. Loopback review remains key-free. `POST /runs` no longer accepts a
client-supplied output root: the run is registered under `LUMEN_OUTPUT_DIR/<run_id>`, and a
`run_id` that resolves outside that root is rejected. Default config paths are resolved from the
repository root when available (or from `--config`), so `lumen demo` and `lumen run` work from
another working directory and fail with a clear message when the repository cannot be found. CI
runs lint and tests on Python 3.11 with CPU-only PyTorch; the ByteTrack test skips itself when
Ultralytics is unavailable.

## D-029 - The dashboard is a local review surface over the shared repository

- Date: 2026-11-29
- Status: accepted

The Streamlit dashboard reads the shared repository directly, as decided in D-007, and launches
with `lumen dashboard` through the current interpreter. It binds to loopback and has no separate
authentication layer; it is a local review surface, not a remote service. The only write path is
the same explicit review transition used by the API (`confirmed`, `dismissed`, or `uncertain`),
with actor `local` and an append-only audit row. Run health shows processing throughput from the
manifest's wall-clock duration and p50/p95 frame latency from `frames.jsonl`; missing or malformed
artifacts produce `n/a` rather than estimates. Evidence and annotated-video paths use the same
run-root confinement as the API. Null timestamps and confidences stay visibly null.

## D-030 - Pose is associated to tracks; movement features stay conservative

- Date: 2026-11-29
- Status: accepted

Pose estimation is a separate backend behind the `PoseEstimator` Protocol. The YOLO pose model
runs on the native frame and its person boxes are matched to tracked person boxes by greedy IoU
(`perception.pose.match_iou`). Only tracked persons receive keypoints, and unmatched pose results
are ignored because they have no temporary track identity. Keypoints are COCO-17; missing or
non-finite coordinates are explicit nulls with `visibility: 0.0`, never interpolated.

Movement features are sliding windows per temporary track, written to `features.jsonl` when
`perception.features.enabled` is true. Window bounds describe the samples actually used. Keypoint
displacement is normalized by median person height, and centroid speed is reported in pixels/s and
normalized units. Posture is a coarse, conservative standing/sitting/unknown heuristic from visible
hip-knee-ankle angles: insufficient or low-visibility keypoints produce `unknown` and null
keypoint metrics. Box-only windows may still report centroid speed when pose is disabled. These
records are observations for review and later rules, never worker scores, intent, or productivity
measures.

## D-031 - M7 rules are observations over the shared lifecycle

- Date: 2026-11-29
- Status: accepted

`possible_phone_use`, `unexpected_absence`, and `inactivity_candidate` reuse `EventEngine`; rules
only produce per-frame `Observation` records. The factory omits rules whose prerequisites are
absent. Phone requires a tracked person, a visible wrist, a phone center in the upper-body band,
and a wrist distance at most 0.35 person heights; persistence is 3.0 s by default, and the event
confidence is the mean per-frame minimum of person and phone detection confidence. Absence is
workstation-scoped, requires a trusted wall clock and an active expected-occupancy window, and
reports null confidence with `not_applicable`. Inactivity is disabled by default,
workstation-scoped, and excluded for stationary tasks and allowed waits; it resets on detection
gaps or leaving the station and requires continuous evidence. None of these events assert intent,
distraction, productivity, or a worker score.

## D-032 - The M7 demo proves the stationary-task exclusion

- Date: 2026-11-29
- Status: accepted

The synthetic demo enables all three M7 rules in configuration. Its timeline shows a phone near a
visible wrist and an empty station during expected occupancy, producing `possible_phone_use` and
`unexpected_absence`. The same worker stands still at the station for an extended period, and the
workstation profile declares `stationary_task: true`, so no `inactivity_candidate` is produced
even though the inactivity rule is enabled. This keeps the standing-still false-positive visible
in the demo rather than hiding it by disabling the rule. Acceptance remains deterministic
fake-backend testing (D-005); a real pilot clip is still required before tuning thresholds for
deployment.

## D-033 - Evaluation uses compact in-repo metrics over existing dependencies

- Date: 2026-11-29
- Status: accepted

M8 implements COCO-style detection AP and single-class CLEAR MOT/HOTA inside `lumen.eval`
instead of adding `pycocotools`, `motmetrics`, or TrackEval. Detection AP uses 101-point
interpolation over IoU 0.50:0.05:0.95; tracking uses optimal IoU assignment through the existing
`lap` dependency, MOTA/IDSW at 0.5 IoU, IDF1 from a global matched-count assignment, and HOTA
averaged over 0.05:0.05:0.95. This keeps the offline install small and testable, but it is a
compact evaluator rather than a bit-for-bit replacement for the reference toolkits. The report and
`docs/CONTRACTS.md` state that limitation. No evaluation downloads data or weights.

## D-034 - Events match by time and scope; review precision excludes uncertain

- Date: 2026-11-29
- Status: accepted

Event ground truth is a Lumen JSON document of labeled video-time intervals. Matching is one-to-one
per event type with a default minimum temporal IoU of 0.30; when a label declares a `zone_id` or
`workstation_id`, the candidate must have the same scope. Track ids are not required because
tracker ids are temporary and may switch inside one event. Reported delay is candidate start minus
labeled start, so a positive value means the candidate was late. False alerts per camera-hour use
the run's video duration. Review precision is `confirmed / (confirmed + dismissed)`; `pending` and
`uncertain` are reported separately and excluded. A temporal match is not evidence that the
candidate and label share a cause, and review precision is not a measure of worker behavior.

## D-035 - Runtime instrumentation separates wall clock from stage latency

- Date: 2026-11-29
- Status: accepted

`FrameResult.stage_timings_ms` records `detector`, `tracker`, and optional `pose` durations for
each processed frame; `processing_ms` remains the total perception time for that frame.
`RunManifest.peak_rss_mb` is the maximum sampled process RSS, written for completed and failed runs
when the platform can report it. Evaluation reports wall-clock throughput from manifest
start/finish (including model loading and evidence encoding) separately from per-frame p50/p95
latency. Missing values stay null and render as `n/a`. These numbers are hardware- and
codec-dependent and are not a deployment guarantee.

## D-036 - Phase 1 closes with local packaging and a demo-based CI smoke

- Date: 2026-11-29
- Status: accepted

M9 keeps the supported Phase 1 deployment path as a local Python install. Docker packaging remains
optional and is not included because the dashboard binds to loopback and has no remote
authentication layer; a compose file that exposed it would need an authenticated proxy and a site
privacy review. CI runs on Ubuntu with Python 3.11, CPU-only PyTorch, `ruff`, the full test suite,
the offline demo, and an evaluation report smoke against the committed synthetic event labels.
The final docs state the AGPL-3.0 Ultralytics implication, the missing project `LICENSE` TODO, and
the privacy/retention limits. Phase 1 remains synthetic/fixture-validated under D-005; a real pilot
clip and independent labels are required before any field-accuracy claim.

## D-037 - Border person boxes use an opt-in confidence filter

- Date: 2026-11-30
- Status: accepted

`perception.detector.edge_min_confidence` is off by default (`null`). When set, a `person` box that
touches or lies within `edge_margin_px` (default 8) native pixels of a frame border is dropped if
its confidence is below the threshold; a box exactly at the threshold is kept. The filter runs
after detector coordinates are mapped to native pixels and before tracking, so stored detections,
tracks, evidence, and evaluation all see the same filtered stream. Non-person classes such as
`cell phone` are never filtered. This is a precision aid for truncated people at frame edges, not
a substitute for real-clip tuning; `0.65` is a starting point for warehouse footage, and the
default-off behavior keeps existing runs and the demo unchanged.

## D-038 - Accuracy presets are overlays; benchmark reports missing labels as n/a

- Date: 2026-11-30
- Status: accepted

A0 introduces `configs/presets/{fast,balanced,accurate}.yaml` and `lumen run --preset NAME`.
A preset is a partial tuning overlay on a complete base config selected by `--config` (default
`configs/default.yaml`), not a standalone run configuration. Only explicitly set fields override
the base; the merged result is validated, re-hashed, serialized, and copied into the run as
`config.yaml`. Presets can change ingestion sampling and detector/tracker/pose tuning settings,
but cannot change camera identity, context files, rules, evidence policy, output policy, or
logging. `fast` matches the current defaults, so applying it changes no behavior;
`configs/default.yaml` is not modified by A0.

`lumen bench` runs each named preset in a temporary directory with annotated video and database
writes disabled and writes only `reports/bench.md`. Person and phone precision/recall come from
COCO labels; MOT labels provide MOTA/IDF1/HOTA, ID switches, and track fragmentation
`(unique predicted person ids / unique MOT person ids) - 1`. Phone metrics use native-pixel width
buckets `<24`, `24-48`, and `>48`; ground-truth width defines GT/TP/recall buckets and predicted
width defines FP/precision buckets, with matching one-to-one per frame across bucket boundaries.
Missing or empty labels produce `n/a`/`not evaluated` cells naming the missing input; the bench
never derives ground truth from detector output. Benchmark reports are gitignored artifacts, and
no videos, weights, labels, or databases are uploaded.

## D-039 - Camera motion is measured and reported, never used to suppress events

- Date: 2026-11-30
- Status: accepted

A1 adds `lumen camera check`, per-run global-motion statistics, and optional preprocessing. Motion
is estimated with sparse feature tracking and a RANSAC partial-affine fit, with phase correlation
as a fallback, between consecutive processed frames in native pixels. `camera.expected_static`
defaults to `true` and `camera.motion_threshold_px` defaults to `3.0`; sustained motion (at least two
over-threshold comparisons and at least 10% of analyzed frames, or every comparison in a very short
clip) logs one warning, and zone-scoped events receive `camera moved; zone geometry may be invalid`.
Events are not suppressed and detection coordinates are not changed.

Preprocessing is a strict off-by-default block: `stabilize`, `enhance` (CLAHE), `denoise`,
`sharpen` (unsharp mask), and `deinterlace`. Stabilization aligns frames to the first accepted frame
with an in-memory partial-affine transform and preserves source dimensions, so zones drawn on that
frame stay valid. The pipeline documents and tests the resulting first-frame reference space; it
does not silently rescale zones or detections.

The schema version becomes `1.1` for the additive camera fields and manifest motion statistics.
Readers accept `1.0` and `1.1`. `configs/default.yaml` is unchanged; its effective behavior adds
the one-warning motion check and manifest statistics because the new camera defaults are populated
by the config model.

## D-040 - Person quality filters are opt-in and never become conclusions

- Date: 2026-11-30
- Status: accepted

A2 adds class-specific detector confidence (`person_confidence`, `phone_confidence`), person
plausibility filters (`min_box_height_px`, `min_box_area_ratio`, aspect-ratio range, and native-pixel
`ignore_regions`), and optional pose-assisted verification. Every new threshold defaults to disabled
(`null` or `0.0`), and shipped presets plus `configs/default.yaml` are unchanged, so existing demo and
run outputs are unaffected unless a config or preset enables a filter.

Class thresholds use `detector.confidence` as the fallback, and comparisons are inclusive. The YOLO
backend runs at the lowest configured class threshold so a lower override can recover boxes; the
pipeline applies the exact per-class threshold after mapping to native pixels and before tracking.
Person geometry filters also run before tracking, affect only `person`, use native pixels, treat
aspect ratio as width/height, and drop a person when its bottom-center foot point is inside an ignore
region (boundary included). Non-person classes are never changed.

Pose verification is off by default. When enabled, a person strictly below `verify_below_conf` must
have at least `min_visible_keypoints` with visibility at least `min_keypoint_visibility` in the
matched pose; otherwise the person and its pose are dropped after pose association and before
frame/detection output, annotation, features, and events. This can drop partly occluded real people,
so the docs state the trade-off. A dropped detection is not evidence that a person is absent and no
filter turns a detection into a conclusion. No appearance embeddings, identity storage, schema
change, or new dependency is introduced.

## D-041 - Phone passes add recall; confirmation is additive metadata

- Date: 2026-11-30
- Status: accepted

A3 adds `perception.phone_detection` with `full_frame` (default), `tiled`, `hand_roi`, and `auto`.
The main detector still runs for persons and phones. Tiled and hand-ROI modes add a phone-only pass
after tracking and, for hand ROI, after pose association; main-pass phones are kept and duplicates
are merged with native-space NMS. Tiled covers the native frame with overlapping `tile_size`/
`overlap` tiles, and the last row/column is flush with the frame edge. Hand ROI takes in-memory
square crops of `roi_factor * person bbox height` around visible wrists and runs the phone-only
pass at `hand_roi_confidence` (default `0.20`); the backend's `imgsz` performs the effective
upscale. Crops are never written to disk. `auto` expands to `hand_roi` when pose is enabled and to
`tiled` otherwise. `every_n_frames` applies only to the extra phone-only pass; skipped frames keep
their main-pass phones unchanged and unconfirmed.

A detected phone is associated to the nearest visible wrist of a tracked person within
`events.possible_phone_use.wrist_distance_person_heights`. Its bbox height must be inside
`[min_phone_height_ratio, max_phone_height_ratio]` of the person bbox height (default `0.02-0.40`,
inclusive). Plausible hits are tracked per `(temporary person track id, wrist side)` in a bounded
window; confirmation requires `confirmation_hits` of the last `confirmation_window` processed phone
frames (default 3 of 5). Losing the track or wrist resets the history. Confirmed phones carry a
`PhoneConfirmation` object with mode, track, wrist, hits, and window; their raw class name, bbox,
and confidence are unchanged. Without pose there is no wrist key, so phones remain raw and
`possible_phone_use` does not fire. The rule consumes confirmed phones only and records mode,
hits/window, confirmation wrist, phone height and size ratio, distance, anchor, bbox, and phone
confidence in its params and explanation.

`configs/default.yaml` is unchanged, but the effective default behavior adds confirmation, so phone
event timing shifts by the warm-up window: the demo phone event starts at 8.4 s instead of 8.0 s and
keeps the same 11.8 s end. This is inherent to the required confirmation behavior, not an untuned
threshold change. The schema becomes `1.2` for the additive `PhoneConfirmation` object; readers
accept `1.0`, `1.1`, and `1.2`. No new dependency, appearance embedding, identity storage, or crop
artifact is introduced. COCO `cell phone` does not cover tablets; custom weights may expose a
`phone` class. A cadence greater than 1 reduces phone-only inference cost but also removes phone
observations on skipped frames, so keep `every_n_frames: 1` when `possible_phone_use` persistence
must accumulate on every frame.

## D-042 - Tracking quality uses BoT-SORT without ReID and motion-only stitching

- Date: 2026-11-30
- Status: accepted

A4 adds `botsort` behind the existing `Tracker` interface using Ultralytics BOTSORT. The adapter
loads the configured tracker YAML and then forces `with_reid: false`, `model: null`, and
`gmc_method: sparseOptFlow`, so a YAML cannot enable appearance matching or load a ReID model. No
appearance embedding, face feature, or cross-camera state is introduced. `configs/trackers/` adds
explicit ByteTrack and BoT-SORT YAMLs. Presets select them: `fast` uses ByteTrack, `balanced` uses
BoT-SORT, and `accurate` uses BoT-SORT with stitching.

Stitching is optional and off by default. It joins a new track id to a recently lost id only when
the video-time gap is at most `max_gap_s` (default 2.0), the constant-velocity predicted centre is
within `max_dist_person_heights` (default 1.5), and width/height similarity is at least
`min_size_similarity` (default 0.5). It uses only time and box geometry and holds state per tracker
instance, so it cannot merge across cameras. Merged detections keep the established id and record
the replaced id in `stitched_from`. `TrackStitcher` requires `video_time_s`; it raises rather than
assuming a frame rate.

The annotated HUD now shows `People in frame: N` from per-frame person detections. `lumen bench`
reports unique person tracks and fragmentation both before and after stitching; the before count
is recovered from `stitched_from`, not from a second tracker pass. The schema becomes `1.3` for the
additive optional `stitched_from` field; readers accept `1.0`-`1.3`. A4 does not change
`configs/default.yaml`. Real fragmentation gains remain unmeasured until MOT person tracks on a
real clip are supplied; the bench reports `not evaluated` without them.

## D-043 - Half precision is automatic on CUDA only; hardware setup stays manual

- Date: 2026-12-01
- Status: accepted

`perception.detector.half` is tri-state: `auto` (default), `true`, or `false`. `auto` resolves to
half precision only when `device: auto` resolves to CUDA; CPU and MPS always stay full precision.
`true` requires CUDA and raises a clear `PerceptionError` on CPU instead of silently running
unsupported precision. `false` forces full precision on every device. This changes the default
`configs/default.yaml` value from `false` to `auto`, which affects CUDA runs only; CPU behavior is
unchanged.

Lumen does not install drivers, CUDA, or CUDA-enabled PyTorch. The README documents a manual
Windows wheel install and a `torch.cuda.is_available()` verification step. Model weights continue
to follow the existing Ultralytics download behavior on first real use; the test suite and demo
never require network, weights, or a GPU.

`lumen bench --devices` runs each preset once per listed device and adds a Hardware table with
resolved device, best/median FPS, and the measured CPU-versus-CUDA ratio. An empty `--devices`
keeps the preset's configured device, so existing benchmark commands and CPU-only CI are unchanged.


## D-044 - Multi-camera Demo Mode manifest and shared synthetic timeline (D0)

- Date: 2026-12-05
- Status: accepted

`demo/demo.yaml` defines multi-camera replay manifests (`DemoManifest` / `DemoCameraSpec`) with
per-camera display metadata, relative paths to local gitignored clips, run configs, zones files,
`loop_length_s`, and timeline `offset_s`. `lumen demo seed` (`seed_demo_manifest`) runs the real
`run_ingestion` pipeline per camera anchored onto one shared `TimestampSource.SYNTHETIC` clock
(`timeline_start + offset_s`), writes all runs into the shared SQLite/PostgreSQL repository, and
emits `outputs/demo_seed/demo_session.json`. Existing `lumen demo` remains backward compatible via a
Typer sub-app callback (`invoke_without_command=True`). When local videos or model weights are
absent (e.g. CI or fresh checkouts), fallback to deterministic fake synthesis requires explicit
`--fallback-synthetic` (`used_synthetic_fallback: true`) rather than failing silently or pretending
synthetic clips are real footage.


## D-045 - Demo Mode Camera Wall uses separate DEMO_PAGES group and loopback Range server (D1)

- Date: 2026-12-05
- Status: accepted

`src/lumen/dashboard/registry.py` preserves `PAGES` (`EXPECTED_PAGE_COUNT = 8`) for the eight
core operations/review pages and registers Demo Mode pages separately in `DEMO_PAGES` (mounted as
a `"Demo Mode (Replay)"` navigation group in `st.navigation`). Live Monitoring remains unchanged and
explicitly reports live RTSP feeds unavailable.

The D1 Camera Wall (`demo_camera_wall.py`) renders 2-6 synchronized `<video>` tiles inside a
Streamlit HTML component (`build_camera_wall_html`) driven by a shared client-side synthetic demo
clock (`play/pause/reset/loop/speed` and timeline scrubber), showing per-tile people count, status
chip, last candidate event, and a persistent `SIMULATED / DEMO REPLAY` badge. Local annotated MP4
files are served strictly over a loopback `127.0.0.1` allowlisted HTTP `206 Partial Content`
Range server (`LocalMediaServer`) with no new third-party dependencies.


## D-046 - Alert Center replay feed and bilingual candidate templates (D2)

- Date: 2026-12-05
- Status: accepted

`src/lumen/demo/templates.py` adds deterministic English (`en`) and Arabic RTL (`ar`) alert
message formatting across all six `EventType` values (`zone_entry`, `restricted_zone_entry`,
`possible_phone_use`, `possible_missing_ppe`, `unexpected_absence`, `inactivity_candidate`), with
centralized severity mapping (`high` for `restricted_zone_entry`, `medium` for phone/PPE/absence,
`low` for zone/inactivity) and mandatory candidate framing (`"Candidate for review"` /
`"تنبيه مرشح للمراجعة البشرية"`).

`src/lumen/dashboard/app_pages/demo_alert_center.py` feeds prioritized event cards and `st.toast`
popups as the shared demo clock advances, opens the head-blurred evidence clip and keyframes inline,
and writes `Confirm` / `Dismiss` / `Uncertain` decisions with mandatory rationale directly into
`Repository.review_event`.


## D-047 - Pluggable Demo Mode notification interface and mobile preview (D3)

- Date: 2026-12-05
- Status: accepted

`src/lumen/demo/notifications.py` introduces a `NotificationBackend` protocol and
`NotificationDispatcher` decoupled from the dashboard UI, with three concrete backends:

1. `ConsoleNotificationBackend` — formatted candidate log/stream preview.
2. `FileFeedNotificationBackend` — append-only JSONL feed (`outputs/demo_seed/notifications_feed.jsonl`)
   read back by Alert Center.
3. `TelegramNotificationBackend` — optional Telegram Bot API client strictly **OFF by default**,
   requiring both explicit opt-in (`enabled=True`) and `LUMEN_TELEGRAM_BOT_TOKEN` +
   `LUMEN_TELEGRAM_CHAT_ID` environment variables before making any HTTP call.

`build_phone_preview_html` renders a Brand-Kit mobile messenger card supporting English (LTR) and
Arabic (RTL) with mandatory `DEMO REPLAY` and candidate-for-review framing inside Alert Center.


## D-048 - Truthful Feature Map backed by docs/features.yaml (D4)

- Date: 2026-12-05
- Status: accepted

`docs/features.yaml` stores Lumen's explicit capability inventory categorized strictly as
`implemented`, `prototype`, `simulated`, or `planned` (`FeatureCatalog` / `FeatureEntry` in
`src/lumen/demo/features.py`). Automated tests verify schema integrity and confirm that every
listed `evidence_paths` target exists in the repository. `demo_feature_map.py` renders this
matrix under Demo Mode with live status/category filters and explicit limitations so stakeholders
review readiness without confusing simulated replays or planned milestones with active capabilities.


## D-049 - Dashboard deploys as a Streamlit container; Vercel is not a target

- Date: 2026-12-05
- Status: accepted

The review dashboard is a long-running Streamlit server with WebSocket sessions and local
SQLite/artifacts, so it cannot run on Vercel's request-scoped serverless runtime. Deployment uses
the included `Dockerfile` on Render/Fly/Railway with `/data` as a persistent volume, CPU-only
torch, preloaded YOLO weights, and `LUMEN_OUTPUT_DIR`/`LUMEN_DATABASE_URL` pointing at the
volume.

Hosted deployments fail closed without `LUMEN_DASHBOARD_PASSWORD`
(`LUMEN_REQUIRE_DASHBOARD_AUTH=1`) and set `LUMEN_ALLOW_HEAD_BLUR_DISABLE=0` so the Upload
page cannot turn off privacy blur. This is a shared-password gate, not per-user identity; public
exposure should sit behind Cloudflare Access, Tailscale, or an OIDC proxy.


## D-050 - Free public demo deploys to Streamlit Community Cloud

- Date: 2026-12-05
- Status: accepted

The full Docker dashboard needs more memory and durable storage than any
permanently free host reliably provides. The zero-cost showcase therefore runs
the isolated public synthetic demo on Streamlit Community Cloud at
<https://lumen-demo.streamlit.app>, using the root `.streamlit/config.toml` and
the lightweight `requirements.txt` (no torch or ultralytics).

Streamlit exposes top-level Community Cloud secrets as environment variables,
so the deployment sets `LUMEN_DEMO_MODE=public` and auto-seeds four synthetic
camera runs. The app hides Upload & Run and Draw Zones from navigation; their
direct routes stay registered and render explicit read-only guards. Community
Cloud storage is ephemeral and the app sleeps when idle, so demo data is rebuilt
after a restart and the first request may be slow.

The public demo has no password because it contains no operational data and no
write controls. Uploads, review decisions, database maintenance, and zone writes
remain gated behind `LUMEN_DASHBOARD_PASSWORD` in the full container deployment
(D-049). The Render service and disk were removed to stop charges; the checked-in
`render.yaml` remains an optional full-dashboard template.

## D-051 - Head blur is deployment-specific

- Status: accepted

Head blur was removed from the MVP business plan and acceptance criteria. The authenticated
local Windows pilot leaves it off for preview, new recordings, clips, and keyframes. Local
uploads offer it as an option and default to off. The standard CLI profile enables it, and
hosted dashboard deployments enforce it on operational video produced by the dashboard.
Evidence may show identifiable workers and remains subject to camera access and site retention
rules. See [Privacy and safety](docs/PRIVACY.md#4-evidence-and-head-blur).

## D-052 - Registered workers are identified by printed tags

- Date: 2026-12-23
- Status: accepted; supersedes the identity-storage parts of D-008

The project owner decided that Lumen stores worker identity so safety events can be followed up
with the right person. An administrator registers a worker, who gets a permanent ID (`W-001`) and a
5x5 ArUco tag worn on the chest and back.

- **Unknown instead of a guess.** Three matching readings confirm a worker for as long as the track
  certainly follows one person. A close overlap, gap, jump, different code, or duplicate ID makes
  the worker unknown until the tag is read again. An event is named only when one worker was certain
  for all of it. Reviewers can correct the result, with an audit entry.
- **No reuse.** Worker IDs and tag codes are never issued twice, so an old recording cannot point to
  a different person. The dictionary holds 250 codes, including replaced tags.
- **Names stay in the database.** Video, JSONL, and events carry only the worker ID. Names need
  `workers:read`. Registering, replacing, and erasing need the administrator permission
  `workers:write`.
- **Why tags.** Faces in the pilot clips are roughly 8 to 38 pixels wide and often masked. Workers
  share uniforms, so clothing cannot tell them apart. 4x4 codes produced one false code in 112
  untagged frames; 5x5 codes produced none.

Unchanged from D-008: no face recognition, face embeddings, face crops, biometric templates,
appearance matching, or audio, and no worker scoring or per-person productivity metrics. The same
tag gives the same ID on every camera; nothing else links cameras.

A tag proves which tag was seen, not who wore it. Results so far come from simulated tags. A trial
with printed tags must show zero wrong IDs in at least 300 checks before site use.

## D-053 - Reviews become training images

- Date: 2026-12-23
- Status: accepted

The project owner asked for the models to learn from reviewed mistakes. Dismissing an event in the
dashboard now needs a reason, and events keep up to three frames without drawn boxes.

- **The reason decides the label.** "It was a tablet" makes an image with no phone. "A real phone,
  not in use" keeps the phone label, because the detector was right and the rule was not.
  "It was all being worn" turns `no_helmet` into `helmet`.
- **Left out instead of guessed.** A frame is skipped when it also holds something the review does not
  settle, such as a second phone or another person.
- **Boxes come from the model.** A reviewer confirms what is there, not how tight the box is, so a
  sample of the export needs a look before training.
- **Training from reviews** is described in
  [D-054](#d-054---models-train-from-reviews-in-the-dashboard).

The reason describes a detection mistake, never a worker.

## D-054 - Models train from reviews in the dashboard

- Date: 2026-12-23
- Status: accepted

An engineer can start training for the phone, helmet and vest, or person model on **Train Models** or
with `lumen train-from-reviews`.

- **Mixed with practice images.** Reviews are about a sixth of each short training, and the rest comes
  from the data the model already knew, so it does not forget. The new model is averaged with the
  current one, which was the best variant of the last phone model.
- **Whole recordings are held out.** About a quarter of the reviewed images are only used for testing. A
  recording stays on its side for good, so later trainings cannot learn from the test.
- **Fixed rule.** A new model is offered only when it makes fewer mistakes on the held-out reviews, finds
  at most 0.5 points fewer objects in the older test images, and gives at most 5% more false detections.
- **A person decides.** Nothing switches by itself. Switching writes `models/replacements.json`, which
  is local and never committed; `final_config.yaml` stays unchanged and going back is one click.
- **One job at a time**, in its own process, never beside live detection, because both need the graphics
  card.

The practice images are prepared once with `scripts/prepare_review_base.py`. The person set contains
CrowdHuman, which is for non-commercial use only.

## D-055 - The chat assistant uses an online service and only reads

- Date: 2026-12-23
- Status: accepted

The project owner asked for a chat assistant on a free online model. The default is `gpt-oss-120b` on
Groq, whose free plan needs no credit card. Any service with the same `/chat/completions` format works
through `LUMEN_ASSISTANT_BASE_URL` and `LUMEN_ASSISTANT_MODEL`.

- **Off by default.** Without a key nothing is sent, and Lumen stays offline.
- **Facts come from tools** that read events, the user guide, and training state with the user's own
  role and camera access.
- **No actions.** A model can be wrong or misled, so reviews, settings, and training stay with people.
- **No worker data.** Names, worker IDs, notes, and pictures are never sent, which also means the
  assistant cannot rank or judge workers.

[PRIVACY.md](docs/PRIVACY.md#chat-assistant) lists exactly what is sent.

## D-056 - Live detection sends Telegram alerts

- Date: 2026-12-23
- Status: accepted

The project owner asked for real alerts. Live detection with a camera connected to this computer now
sends a Telegram message when a candidate event opens, not when its recording is saved.

- **Off by default.** An administrator adds a bot token, connects a chat, and can change the event types,
  language, and repeat time while the camera runs. The token stays in `.env`.
- **Few messages.** The same event type on the same camera and zone is held back for 10 minutes by
  default. The next message says how many were held. Too many messages would make people ignore them.
- **Detection never waits.** Sending has its own thread. Network trouble is retried for up to 10 minutes,
  and every alert that was not sent is listed with the reason.
- **Careful words, no personal data.** Every message says it can be wrong. There are no pictures, names,
  or worker IDs.

An alert is not a safety function: Telegram, the internet, or the model can fail. It must not replace
guards, interlocks, or supervision. The separate network camera worker does not send alerts.

**Update 2026-12-23:** the project owner asked for alerts from recorded videos too. Videos analyzed on
Upload & Run now send the same alerts while they are analyzed, with the file name and the time in the
video. Repeats are held by video time and start fresh for each run. `lumen run` and the fake test
backend stay silent.

## D-057 - Dark theme, 3D header scenes, and motion

- Date: 2026-12-23
- Status: accepted

The project owner asked for a livelier dashboard with a dark mode, 3D visuals, and animations.

- **Both themes are Streamlit themes.** Tables, charts, and inputs follow them. Colors live in
  `design/tokens.json` (`color` and `color_dark`). Until someone chooses, the computer's setting decides.
- **The theme button uses Streamlit's own menu.** Streamlit has no public call for switching, and a page
  reload would sign the person out. The menu is therefore visible (`toolbarMode = "viewer"`), and still
  works if a Streamlit update breaks the button.
- **Scenes are decoration.** Each page has its own (`assets/scenes.js`). They show no data and are hidden from screen readers. They are drawn on a
  small 2D canvas without a 3D library, so nothing is downloaded and detection keeps the graphics card.
- **Drawings for quiet moments.** Empty pages, training, and the assistant have small animated SVG images
  made for Lumen. Rive was tried: its free plan shows a splash screen before
  every animation, and its player adds 1.5 to 3 MB.
- **Motion stops when it could disturb.** Scenes stand still while a live camera is shown, and everything
  stops when the computer asks for reduced motion. Numbers never count up, because a value that is still
  changing would be false.

## D-058 - Visitors use their own camera

- Date: 2026-12-24
- Status: accepted

The project owner shares Lumen over the internet and wants friends to try live detection with their own
camera, not to see the owner's.

- **Viewers no longer see the shared camera.** `live:watch` now guards it, for Operators and above. The
  media route checks it, not only the page.
- **Nothing is stored.** A visitor's run writes no recording, event, evidence, or alert, and does not look
  up registered workers. The pictures come from people who are not part of the site.
- **Pictures travel as ordinary requests.** Every request carries a proof bound to the session, three are
  under way at once, and old pictures are dropped. This works through a tunnel without extra ports.
- **One visitor at a time.** Each run is a separate process with its own models and needs about 4 GB of
  memory. A turn ends after 10 minutes, or 15 seconds after the browser stops sending. Training ends it.
- **Input is not trusted.** Size and format are checked before a picture is opened, in the separate process.

## D-059 - A Guest role that starts from nothing

- Date: 2026-12-26
- Status: accepted
- Changes: D-058

The project owner wants two separate faces: a product trial for visitors and possible customers, and the
dashboard for the site. Until now visitors needed a Viewer account, which can read recordings and events.

- **Guests are outside every role group.** The Guest role has exactly one permission, `live:own_camera`. A new
  permission reaches guests only when it names them.
- **Several locks, not a hidden menu.** Site pages are not registered for guests, every page checks its
  permission, the repository refuses accounts without a read permission, and the API and media routes check again.
- **One permission for every live stream.** The network camera stream asked for `runs:read` and now asks for
  `live:watch`, like the USB camera. Viewers therefore no longer see it. Reviewers keep their assigned cameras
  and do not get the trial.
- **Existing accounts stay as they are.** Nobody is changed to Guest automatically, and no migration is needed.

## D-060 - Turns, a waiting line, and who may use the graphics card

- Date: 2026-12-26
- Status: accepted
- Changes: D-058

- **The server decides everything about time.** First come, first served, one place per account, a short
  reservation, and one fixed end that no restart, second tab, or camera change can move.
- **The camera stays off while someone waits.**
- **Site camera, then training, then visitors.** Visitors make room within about a second and keep their place.
  They wait while the site camera runs, unless an administrator allows both.
- **Locks prove that the memory is free.** Every process with visitor models holds a file lock that the operating
  system releases when it is gone. Training takes all of them first. This also works for training from the command
  line and for a second dashboard process.
- **Limits do not rely on the browser.** Picture rate, size, number of requests, and starts are checked by the
  server.

A line shared between several dashboard processes was left out: Lumen runs one per computer.

## D-061 - Visitor detection without files, over ordinary requests

- Date: 2026-12-26
- Status: accepted
- Changes: D-058

- **The pipeline has a mode that stores nothing.** Before, each run wrote a manifest and a copy of the
  configuration into a temporary folder, which stayed behind after a crash. The new mode writes no file and refuses
  to start if anything in its settings would store or send data.
- **Ordinary requests stay the way to send pictures.** They work through a tunnel without extra ports. WebRTC was
  not needed at the measured speeds.
- **Pictures are numbered.** Late ones are dropped, and each result is sent once. Between the processes they
  travel as plain bytes instead of text, which is a quarter less to copy.
- **The picture keeps its shape.** Upright phones are no longer put into a wide black frame, so the models see them
  larger.
- **Processes stop by themselves first.** They get four seconds and are then ended. They still leave with
  `os._exit`, because the model libraries can hang while Python shuts down and nothing is left to save.
- **Decoration rests while a camera is on**, and all motion stops with reduced motion, also when that setting changes
  while the page is open.

## D-062 - One set of models for several visitors, as an option

- Date: 2026-12-26
- Status: accepted, off by default

`LUMEN_GUEST_INFERENCE_MODE=shared` keeps one process with one set of models. Each visitor has own pictures,
tracking, and events. One thread makes every model call, because the model libraries keep state between calls, and
visitors take turns.

Three visitors at 12 pictures a second needed 3.6 GB, as much as one visitor alone. All results in the test carried
the right visitor's mark. It stays off because the owner asked for proof first, and because all visitors' pictures
are then opened in one process. Before turning it on for the public, test it with real phones for several hours.
If it fails twice in a row, Lumen goes back to separate processes.

## D-063 - Rules, maps, and zones belong to a position of the camera

- Date: 2026-12-27
- Status: accepted

An independent review showed that approved rules could be released, and started, with zones of an earlier camera position, because
only the picture size was compared.

- **A scene is part of the proof.** Trial results and releases hold the approved position and a fingerprint of the zones. It is
  compared at every step and at every start. Nothing stops monitoring: the installed rules are used, with the reason.
- **Any new approval ends older rules**, also with the same size and zones. Only a person knows whether a camera hangs
  elsewhere, and trying the rules again takes a minute.
- **Going back changes both files or none.** A plan is written first, so a crash can be undone. No database is needed for that.
- **Old maps keep old zones** through the fingerprint of the run, not through dates.
- Older releases stay readable with their old fingerprints. Older versions of Lumen refuse the new ones and use the installed rules.

## D-064 - What a test uses is never learned from, by one rule

- Date: 2026-12-27
- Status: accepted
- Changes: D-054

The training job had its own check and compared reviews only with held-out reviews. It now uses the same rule as the download of
training images (`TrainingOnly`): nothing from recordings kept aside, no copies of them, also after their pictures expired, and
nothing that looks like a fixed test image. Practice images are compared with the tests too.

30 images are needed as before. After copies were left out, three quarters of them must remain for training, because up to a
quarter is held out. Models trained before this change were not checked again. Their comparisons already leave out test images
that training has seen (`docs/MODEL_COMPARISON.md`).

## D-065 - Age counts from the queue, and nothing old is sent

- Date: 2026-12-27
- Status: accepted

The delivery queue used to try once before it deleted what was too old, so a worker that was off for long could still deliver it.
Retention is a promise about data and comes first. The age counts from entering the queue by the clock of the worker. A server
that cannot check or store evidence answers 503, not 422, because 422 makes the worker give up for good.

## D-066 - A report is one moment, and says only what recordings tell

- Date: 2026-12-27
- Status: accepted

The end of the analysis decides about a recording and everything in it. Reports keep the numbers of all observations behind them,
so deleting any ends the report, including the period before. Shares of recordings that count in part are told only within half a
point. The alternative, splitting by time, would invent when a rule could judge.

## D-067 - Names are the rule in translations, and words are declared

- Date: 2026-12-27
- Status: accepted

Translating at the door to the browser made pages simple, but it also translated a camera called "Open". A list of exceptions
would never be complete. So parts of sentences, choices, and cells are names unless the code says otherwise, and names that stand
alone are marked. The price is that a new choice of words stays English until it is declared, which a test finds.

## D-068 - What was never looked at is looked at now

- Date: 2026-12-27
- Status: accepted

The checks that a computer usually skips were all run once: the browser checks over HTTPS, the graphics card, and the ones that
need Linux. That found what no other test had seen, and each has a test now: the search button lay over the button that closes the
menu of a phone, headings and phrases in tables had no Arabic, Draw Zones did not look where uploads are stored when the outputs
are somewhere else, and the language of one test stayed for the next one.

One old browser check was wrong, not the page: `test_responsive_kpi_rows` expected four numbers on Live Monitoring. It was written on
2026-12-17 at 03:17, and `531056f` took these numbers off the page two hours later. The check only runs when somebody asks for the
browser checks, so nobody saw it. The owner decided on 2026-12-27 that the page is right. Live Monitoring has a check of its own
now, `test_live_monitoring_shows_the_camera_and_then_the_alerts`: the camera, then the alerts, no numbers, nothing wider than the
screen. The other pages with numbers are checked as before.

## D-069 - Evidence, camera positions and training data after the follow-up review

- Date: 2026-12-29
- Status: accepted
- Updates D-063 through D-066

1. The first calibration invalidates earlier trial receipts and releases. An operator can run a new trial on
   a recording that shows the same view. The installed rules apply until a fresh release is approved and published.
2. A continuous camera health interval alone cannot justify a combined map across a calibration change.
   When the history is unreadable, inspect recordings separately.
3. A timeout from either video checker leaves the observation queued for retry within the retention period.
   The API still checks the original clip before accepting it.
4. Test images and their near matches are excluded even when their thumbnails have no visible detail.
   The minimum after filtering rounds up to 23 images for a requirement of 30.
5. Legacy comparisons and unlisted observations have incomplete provenance. Recheck their totals and
   require a new report when a retention purge could have removed their sources. Current reports keep source IDs.
