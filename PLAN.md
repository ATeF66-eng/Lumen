# Lumen Phase 1 - Implementation Plan

Status: in progress
Date: 2026-11-29
Repository: `D:\lumen`
Remote: `https://github.com/ATeF66-eng/Lumen.git`

## 1. Goal

Build an offline, reviewable, privacy-conscious prototype that turns recorded industrial video
into person detections, temporary per-camera tracks, zone/absence/phone candidates, and short
evidence clips that a manager can confirm or dismiss.

Phase 1 scope: worker and workstation perception. No activity recognition, 3D perception,
trajectory prediction, digital twin, face recognition, cross-camera re-identification, audio,
worker scoring, or machine/safety-system integration.

Success is not "the model is right". Success is "the system produces inspectable evidence and
never presents a guess as a conclusion".

## 2. Environment inspection

| Item | Finding | Consequence |
|---|---|---|
| OS | Windows (win32), PowerShell | Use `pathlib`, no bash-only scripts |
| Default Python | 3.14.2 | Too new for the ML stack; do not use |
| Python 3.11 | 3.11.9 available via `py -3.11` | Create project venv with 3.11 |
| Package manager | `uv 0.12.7` available | Use `uv venv` + `uv pip`; document pip fallback |
| GPU | NVIDIA RTX 3050 6 GB, driver 621.24 | Usable, but installed torch is CPU-only |
| Torch | 2.13.0+cpu globally | Start CPU-first; optional CUDA install documented after M2 |
| FFmpeg | 9.0 on PATH; `imageio-ffmpeg` installed | H.264 clips and annotated video feasible |
| Git | 2.51.0, user configured | Ready to initialize |
| GitHub CLI | Not installed | Use git push; stop on auth failure |
| Remote | Reachable, appears empty | First push after M0 |
| Disk | ~18 GB free on D: | Enough for venv, CPU torch, demo outputs; avoid CUDA unless needed |
| Repo | Empty, not a git repo | Scaffold from scratch |

## 3. Architecture

```mermaid
flowchart LR
    V[Recorded video] --> IN[Ingestion: sample, resize, timestamps]
    IN --> DET[Detector]
    IN --> POSE[Pose estimator]
    DET --> TRK[Tracker]
    TRK --> CTX[Zones + workstation profiles]
    POSE --> CTX
    CTX --> RULES[Rules: zone, phone, absence, inactivity]
    RULES --> ENG[Event engine: debounce, hysteresis, cooldown]
    ENG --> EVID[Evidence: ring buffer, H.264 clips, keyframes]
    ENG --> OUT[JSONL + annotated video + manifest]
    EVID --> STORE[(SQLite / PostgreSQL)]
    OUT --> STORE
    STORE --> API[FastAPI]
    STORE --> DASH[Streamlit dashboard]
```

Design rules:

- Perception backends sit behind small Protocols: `Detector`, `Tracker`, `PoseEstimator`.
- YOLO + ByteTrack is the first implementation, not a dependency of the domain layer.
- Rules are independent classes; adding a rule does not change ingestion or perception.
- The event engine owns lifecycle; rules report observations.
- Storage is a shared repository layer used by CLI, API, and dashboard.
- Demo and tests use `FakeDetector`/`FakeTracker`/`FakePose`; no weights or network needed.

## 4. Contracts and conventions

### 4.1 Common record fields

Every detection, frame result, event, and manifest carries:

- `schema_version` (literal `"1.0"` for Phase 1)
- `camera_id`
- `timestamp` (ISO 8601 UTC with offset, or `null` when wall-clock time is unknown)
- `timestamp_source`
- `track_id` where applicable (nullable; per-camera, temporary)
- `class_name` where applicable
- `coordinates` where applicable
- `confidence` where applicable (nullable with explicit basis)
- model name and version where a model produced the value
- explicit `null` for unknown values; no invented defaults

### 4.2 Timestamps (approved 2026-11-29)

Resolution order:

1. `--start-time` if provided (`source: cli`).
2. Container metadata `creation_time` if present (`source: container_metadata`).
3. Otherwise relative timestamps from video start: `timestamp = null`,
   `source: video_relative`, `video_time_s` always present, and a logged warning.

`--start-time` is optional. A wall-clock time is never fabricated. The demo uses an explicitly
synthetic fixed anchor (`source: synthetic`). Rules that depend on wall-clock expectations
(`unexpected_absence`) run only when the source is trusted (`cli`, `container_metadata`, or
`synthetic` for the demo); otherwise they record `insufficient_evidence` internally and emit
nothing. File modification time and run start time are not used as wall-clock anchors.

### 4.3 Geometry

- Coordinates are native video pixels, origin top-left, `bbox` as `[x1, y1, x2, y2]`.
- Zones are native-resolution polygons and are validated against the camera resolution.
  A mismatch is a configuration error; no silent scaling.
- Zone containment uses the person bbox bottom-center foot point: `((x1+x2)/2, y2)`.
- Inference may resize frames, but detections/keypoints are mapped back to native coordinates.
- Pose is COCO-17 with `(x, y, visibility)`; missing joints are explicit nulls.

### 4.4 Identity and privacy

- `track_id` is an integer assigned by the tracker, valid only inside one run/camera.
- No face embeddings, face crops, or appearance matching. Registered workers are identified by
  printed tag and stored under [D-052](DECISIONS.md#d-052---registered-workers-are-identified-by-printed-tags).
- The MVP business plan does not require head blur. The local Windows pilot and local uploads
  default to clear playback and evidence. Uploads can opt in. The standard CLI profile enables
  head blur, and hosted dashboard deployments enforce it. See [D-051](DECISIONS.md#d-051---head-blur-is-deployment-specific).
- Evidence clips are video-only. Audio is ignored.

### 4.5 Event semantics

- Event names are candidates: `zone_entry`, `possible_phone_use`, `unexpected_absence`,
  `inactivity_candidate`.
- Internal lifecycle: candidate -> open -> closed. Only closed events (or events still open at
  EOF, marked `open_at_end`) are exported.
- Debounce opens an event after N consecutive active frames; hysteresis closes after M
  consecutive inactive frames; cooldown suppresses a new event for the same key; consecutive
  hits merge into one event with start/end.
- `review_status` starts `pending`. Only a human review changes it to
  `confirmed` / `dismissed` / `uncertain`.
- Each event records `rule_id`, `rule_version`, effective `params`, a human-readable
  observation-only `explanation`, evidence references, and confidence with a basis.
- No event text infers intent, productivity, or identity.

### 4.6 Confidence

- Detector confidence is the model score.
- Event confidence is rule-specific and documented in `docs/RULES.md`; it is derived only from
  observed values (e.g. mean person confidence, phone confidence, pose visibility).
- Where confidence is not meaningful (e.g. absence of detections), use `null` plus
  `confidence_basis: "not_applicable"` rather than inventing a number.
- Insufficient evidence (wrists hidden, clock untrusted, no pose) produces no event and an
  internal diagnostic; it never produces a guessed event.

## 5. Repository layout

```text
configs/                 default.yaml, cameras/*.yaml, zones/*.yaml, workstations/*.yaml
data/                    raw/ and labels/ (gitignored, .gitkeep only)
models/                  local weights (gitignored, .gitkeep only)
outputs/                 runs, clips, videos, JSONL (gitignored, .gitkeep only)
schemas/                 exported JSON Schemas (committed)
src/lumen/
  schemas.py             Pydantic v2 contracts
  config.py              settings + YAML loading + validation
  logging.py             structured JSON logging
  cli.py                 Typer entry point
  ingestion/             video.py, sampling.py, camera.py
  perception/            base.py, detector.py, tracker.py, pose.py, fake.py
  context/               zones.py, draw.py
  events/                lifecycle.py, rules/{zone_entry,phone_use,absence,inactivity}.py
  evidence/              clips.py, blur.py, keyframes.py, writer.py
  pipeline/              run.py, manifest.py, writers.py
  api/                   app.py, db.py, models.py, repository.py, auth.py, audit.py
  dashboard/             app.py
  eval/                  annotations.py, detection.py, tracking.py, events.py, runtime.py, reviews.py, report.py, runner.py
  demo/                  synthetic.py, scenario.py
tests/
docs/                    CONTRACTS.md, RULES.md, PRIVACY.md, ANNOTATION_GUIDELINES.md, EXTENDING.md
reports/                 eval_report.md (sample synthetic report committed)
.github/workflows/ci.yml
PLAN.md  DECISIONS.md  README.md  pyproject.toml
```

No `LICENSE` file in Phase 1. README and DECISIONS.md state the Ultralytics AGPL-3.0
implication and a TODO for a legal/license decision.

## 6. Defaults (config-over-hardcoding; all overridable)

| Setting | Default | Rationale |
|---|---|---|
| `ingestion.target_fps` | 5.0 | Enough for people/zone events, cheap on CPU |
| `ingestion.max_inference_width` | 1280 | Keep small-object recall reasonable |
| `perception.detector` | `yolo11n.pt`, person + cell phone | Fast first backend |
| `perception.tracker` | ByteTrack, `persist=false` | Built-in, per-run IDs |
| `perception.pose` | `yolo11n-pose.pt`, enabled | Provides wrist cues for phone use and optional face keypoints for head blur |
| `perception.features` | enabled, 2 s window, 1 s stride, min 3 frames, 0.5 visibility | Movement cues without guessing |
| `perception.device` | `auto` -> CUDA if available else CPU | Graceful fallback |
| `events.zone_entry` | enabled, debounce 3 frames, hysteresis 3, cooldown 10 s | Stable zone events |
| `events.possible_phone_use` | enabled, **3.0 s** persistence, wrist/upper-body proximity | Conservative |
| `events.unexpected_absence` | enabled only for profiles with trusted expected occupancy | No profile -> no event |
| `events.inactivity_candidate` | disabled | Hard constraint |
| `evidence.pre_roll` / `post_roll` | 5 s / 8 s | Review context |
| `evidence.head_blur` | enabled in `configs/default.yaml` | Rendering policy varies by deployment and profile |
| `storage` | SQLite `lumen.db`; `DATABASE_URL` for PostgreSQL | Local-first |
| `api.auth` | disabled if `LUMEN_API_KEY` unset; warn | Local MVP |
| `logging` | JSON lines to stderr/file | Structured logs |
| `random_seed` | 42 | Determinism where randomness exists |

These defaults are untuned starting points. They must be revisited after M8 evaluation on real
footage (DECISIONS.md D-004). Target-FPS sampling is configurable; evidence pre/post-roll is
converted from seconds to processed frames and the conversion is recorded in the manifest.

## 7. Milestones

### M0 - Setup (Tier A) - [x]

Deliverables:

- `git init -b main`; remote `origin`; `.gitignore` covering `.venv`, `data/raw`, `data/labels`,
  `models`, `outputs`, `.env`, weights, videos, caches, and report artifacts.
- Python 3.11 venv via `uv`; install project editable with dev dependencies.
- `pyproject.toml` with src layout, console script `lumen`, ruff + pytest config, Python
  `>=3.11,<3.13`.
- Scaffold directories, package `__init__.py`, README skeleton, PLAN.md, DECISIONS.md,
  placeholder docs, smoke test.
- First commit and push attempt.

Acceptance:

- `pytest` passes, `ruff check .` clean.
- First commit exists on `main`.
- Push succeeds or the workflow stops with an auth message (no token requests in chat).

### M1 - Schemas, ingestion, CLI skeleton (Tier A) - [x]

Deliverables:

- Pydantic v2 schemas: `Detection`, `Keypoints`, `FrameResult`, `Event`, `Zone`,
  `WorkstationProfile`, `RunManifest`, `ModelInfo`, enums for event/review/timestamp source.
- `lumen export-schemas` writes stable JSON Schemas to `schemas/`.
- Config loader with unknown-key rejection, env settings, camera metadata, YAML validation.
- `lumen validate-config`.
- `VideoReader`: metadata, target-FPS sampling, PTS/frame-index timestamps, optional
  `--start-time`, resize with coordinate mapping back to native.
- CLI skeleton: `run` ingests and writes schema-valid frame records/manifest (empty detections
  until M2), plus `export-schemas`, `validate-config`.
- `docs/CONTRACTS.md` for every module boundary.

Acceptance:

- Schema export is deterministic and committed.
- A generated test clip is read at the requested FPS; timestamps and resize mapping are tested.
- Invalid YAML fails with a clear message; valid example configs pass.
- `pytest` + `ruff` clean; commit/push.

M1 implementation notes: `timestamp` is a nullable wall-clock field; `video_time_s` is always
present. Runs without a trusted anchor write `timestamp_source: video_relative`. The manifest
includes `git_dirty` so an uncommitted working tree is visible. M1 writes `frames.jsonl` with
empty detections and a `config.yaml` snapshot; M2 extends the same run directory.

### M2 - Detection, tracking, annotated output (Tier A) - [x]

Deliverables:

- `Detector`, `Tracker` Protocols and model metadata.
- YOLO detector (person + cell phone) and ByteTrack tracker; lazy imports, device fallback.
- `FakeDetector`/`FakeTracker` for deterministic tests and demo.
- Pipeline: per-frame `detections.jsonl`, H.264 annotated video with boxes, track IDs,
  confidence, timestamps; run manifest with git commit, config hash, model names/versions,
  FPS, start/end, device, and timestamp anchor.
- Optional `--start-time`; manifest records the anchor source.

Acceptance:

- Runs on a sample clip with boxes, IDs, and confidence visible.
- Same pipeline runs fully offline with fake backends on synthetic frames.
- Manifest and JSONL validate against schemas; tests cover manifest fields and sampling.
- Commit/push.

M2 acceptance uses the synthetic/fake path because no real pilot clip is available yet
(DECISIONS.md D-005). **Deferred item:** validate on a real clip when available - run
`lumen run`, record detection quality and failure cases, and add the results to the evaluation
notes.

M2 implementation notes: `frames.jsonl` keeps embedded detections; `detections.jsonl` adds flat
`DetectionRecord` rows with frame/timestamp context. ByteTrack tracks persons only; cell phones
remain untracked. The annotated H.264 video is written at the effective processing FPS. When
enabled, head blur runs before drawing boxes and labels. YOLO checkpoints report a content-hash version
(`sha256:<12>`) because Ultralytics does not expose a semantic model version; ByteTrack reports
`version: null`. Pose was added in M6 and appears in manifests only when enabled. The fake backend path is
`configs/fake.yaml`; a real YOLO smoke run on the synthetic clip also completed, but detection
quality there is not meaningful.

### M3 - Zones, zone events, evidence, demo (Tier A) - [x]

Deliverables:

- Zone and workstation YAML models; shapely validation; foot-point containment.
- Event engine with debounce, hysteresis, cooldown, merge, open/update/close.
- `zone_entry` rule; YAML edits change events without retraining.
- Evidence ring buffer, pre/post-roll H.264 clips via imageio-ffmpeg, keyframes, head blur
  (pose head keypoints, bbox-top fallback), clip metadata.
- OpenCV zone-drawing tool (`lumen zones draw`) saving camera-specific YAML.
- `lumen demo`: synthetic video + scripted FakeDetector scenario (person enters zone, phone
  near person, station left empty), no weights/network.
- Demo seeds outputs and a manifest; evidence clips play in browsers.

Acceptance:

- Editing zone YAML changes events with no model change.
- `lumen demo` runs offline end to end.
- Debounce/hysteresis/cooldown/merge tests pass; foot-point boundary tests pass; blur test
  verifies the head region changes and the rest does not.
- Commit/push.

M3 implementation notes: zone containment uses shapely prepared geometry `covers`, so points on a
polygon boundary count as inside and a foot point exactly on a zone edge is not lost. Disabled
zones and zones with `emit_entry: false` never produce observations. The event engine keys events
by rule, zone, and temporary track id, and exports only after hysteresis closes the event or the
run ends (`open_at_end`). Evidence uses a raw-frame ring buffer; the render callback is applied
only when a clip is finalized, so pre-roll frames keep the same blur/annotation policy as live
frames. Keyframes are the first, peak-confidence, and last active frames, deduplicated by time.
`lumen zones draw` is an OpenCV desktop tool; it saves camera-specific native-pixel YAML and fails
with a clear message when no display is available. The demo uses an explicit
`timestamp_source: synthetic` anchor, short pre/post-roll (2 s / 3 s), and fake backends; the
phone and absence rules remain disabled because they belong to M7. M3 acceptance runs on the
synthetic demo because no real pilot clip is available (D-005).

### M4 - API and storage (Tier A) - [x]

Deliverables:

- SQLAlchemy 2.0 models for runs, events, clips, reviews/audit; SQLite default, PostgreSQL
  via `DATABASE_URL`; WAL for SQLite.
- Shared repository layer used by pipeline, API, and dashboard.
- FastAPI: `POST /runs`, `GET /events` (date, camera, zone, type, status filters),
  `GET /events/{id}`, `PATCH /events/{id}/review`, `GET /clips/{id}`, `GET /health`.
- Review writes an audit row with timestamp, action, previous and new value, note, actor
  (API key label or `local`); path-traversal-safe clip serving.
- Optional API-key auth from `LUMEN_API_KEY`; warning when disabled.
- `lumen purge --older-than-days N` with dry-run and clip/event cleanup; audit summary row.

Acceptance:

- TestClient tests cover filters, review transitions, audit history, auth on/off, clip serving,
  health, and purge.
- Pipeline persists a run and its events; API reads them.
- Commit/push.

### M5 - Dashboard (Tier A) - [x]

Deliverables:

- Streamlit app: run selector, event list with filters, event detail with evidence clip and
  annotated overlay, confidence, rule explanation, params, review buttons, audit history.
- System health: latest run FPS, p50/p95 latency, counts, DB status.
- Dashboard uses the shared repository (direct SQLite/Postgres) for the MVP; API remains the
  integration surface.
- `lumen dashboard` launches Streamlit via the current interpreter.

Acceptance:

- `lumen demo` then `lumen dashboard` shows the full flow including a human review.
- Dashboard smoke test with Streamlit AppTest or repository-level tests; manual browser check.
- Commit/push.

### M6 - Pose and movement cues (Tier B) - [x]

Deliverables:

- `PoseEstimator` Protocol, YOLO pose implementation, FakePose, COCO-17 visibility.
- Sliding-window features per track: normalized keypoint displacement, centroid speed,
  visibility coverage, coarse posture (`standing`/`sitting`/`unknown`).
- `features.jsonl` per track/window with window bounds, frame count, and model metadata.
- Insufficient keypoints -> `unknown`, never a guessed posture.

Acceptance:

- Feature export on synthetic pose sequences; deterministic values tested.
- Low-visibility windows produce `unknown` and no fabricated values.
- Commit/push.

M6 implementation notes: `YoloPoseEstimator` runs the configured pose checkpoint on the native
frame and associates pose boxes to tracked person boxes by greedy IoU, so keypoints carry the
same temporary track id as the detection. `FakePose` provides deterministic standing COCO-17 poses
for tests and the demo. Keypoint confidence is stored as visibility; missing or non-finite
coordinates are explicit nulls with visibility `0.0`. `features.jsonl` contains one
`MovementFeatures` row per track/window with actual sample bounds, frame and pose-frame counts,
visibility coverage, normalized keypoint displacement, centroid speed (pixels/s and normalized),
median person height, posture, and model metadata. Posture uses a conservative hip-knee-ankle
angle heuristic and stays `unknown` when evidence is insufficient. Head blur now prefers visible
face keypoints with the bbox-top fallback. M6 acceptance uses the deterministic fake path because
no real pilot clip is available (D-005).

### M7 - Remaining rules (Tier B/C) - [x]

Deliverables:

- `possible_phone_use`: phone-person association via wrist/upper-body proximity, normalized by
  person height, persistence over 3.0 s; requires visible wrists/upper body; cooldown.
- `unexpected_absence`: station empty beyond T while the workstation profile expects occupancy;
  requires trusted wall clock; null confidence with `not_applicable` basis.
- `inactivity_candidate`: OFF by default; workstation profile, movement threshold, allowed-wait
  exclusions, stationary-task exclusion; no event when the profile declares a stationary task
  or evidence is insufficient.
- Each rule: `evaluate(state) -> list[Event]`, YAML params, `rule_id`, effective params,
  evidence fields, explanation, confidence, `review_status="pending"`.
- Demo extended: phone event, absence event, and a standing-still false-positive scenario that
  correctly emits no inactivity event.

Acceptance:

- Deterministic scenario tests, including phone visible but not near a person; person standing
  still at a stationary task; wrists hidden; absence with untrusted clock; inactivity disabled.
- No per-person productivity or intent fields anywhere in schemas/API/dashboard.
- Commit/push.

M7 implementation notes: the three rules are `Observation` producers over the shared
`EventEngine`, so debounce, hysteresis, cooldown, merge, evidence, and review status stay in one
place. `build_rules` omits a rule when its prerequisites are missing. Phone association uses a
visible wrist and the person's upper-body band, with distance normalized by person height, 3.0 s
persistence, and a cooldown. Absence is workstation-scoped, requires a trusted wall clock and an
active same-day expected-occupancy window, and always reports null confidence with
`not_applicable`. Inactivity is off by default, requires an eligible profile (not
`stationary_task`, not `allowed_wait`, not disabled by `rule_overrides`), resets on detection gaps
or leaving the station, and requires pose visibility across at least half the window when
`require_pose` is true. The demo emits `zone_entry`, `possible_phone_use`, and
`unexpected_absence`, while its stationary-task profile suppresses `inactivity_candidate`. M7
acceptance remains synthetic/fake under D-005 because no real pilot clip is available.

### M8 - Evaluation (Tier B) - [x]

Deliverables:

- COCO-format detection evaluation: precision, recall, AP/mAP at IoU thresholds; error analysis.
- MOT-format tracking evaluation: MOTA, IDF1, ID switches; HOTA via a compact single-class
  evaluator using the existing `lap` dependency (D-033). No TrackEval or motmetrics dependency.
- Event evaluation against labeled intervals: per-type precision/recall/F1, false alerts per
  camera-hour, event delay; temporal matching rules documented (D-034).
- Runtime evaluation: processing FPS, p50/p95 stage latency, peak RSS.
- `lumen eval reviews`: per-rule precision from confirmed/dismissed reviews.
- `reports/eval_report.md` with metrics, error analysis, latency, and honest limitations;
  sample report from synthetic/demo data committed, real pilot report local.
- `docs/ANNOTATION_GUIDELINES.md`.

Acceptance:

- `lumen eval ...` runs offline on fixture data and writes a reproducible report.
- Metrics are tested against hand-computed fixtures.
- Review-based precision matches the audit/review data.
- Commit/push.

Implementation notes: `lumen eval report` reads a completed run directory, optionally accepts COCO
detection, MOT tracking, and Lumen event ground truth, and writes Markdown with explicit
"not evaluated" sections when an input is absent. Detection AP is 101-point interpolated; tracking
is single-class CLEAR MOT plus compact HOTA; events use one-to-one temporal-IoU matching; review
precision excludes `pending` and `uncertain`. `frames.jsonl` now records `detector`, `tracker`, and
optional `pose` stage timings, and completed/failed manifests carry sampled `peak_rss_mb`. The
committed sample report uses the synthetic demo and scripted event intervals only; detection and
tracking remain unevaluated until a user supplies labels. This milestone does not tune thresholds
or claim field accuracy (D-005).

### M9 - Polish and CI (Tier A/B) - [x]

Deliverables:

- GitHub Actions CI on Ubuntu CPU: Python 3.11, ruff, pytest, demo smoke.
- Optional Dockerfile + docker-compose (api, dashboard, postgres) with no secrets baked in.
- README: mermaid architecture, quickstart, CLI reference, limitations, privacy, AGPL note,
  TODO for LICENSE.
- `docs/RULES.md`, `docs/PRIVACY.md`, docs for adding rules and workstation profiles.
- Final `lumen demo`, evaluation report, and full test/lint pass.

Acceptance:

- CI green on GitHub.
- A teammate can clone, install, run demo, run a video, review an event, and read the
  limitations/privacy docs from scratch.
- Final commit/push.

Implementation notes: CI now runs lint, tests, the offline demo, and an evaluation report smoke on
Ubuntu/Python 3.11. The README has an architecture diagram, a CLI reference, a limitations section,
and links to the new rule, privacy, and extension docs. `docs/RULES.md` documents the shared
lifecycle and all four rules, `docs/PRIVACY.md` documents data flow/retention/access, and
`docs/EXTENDING.md` documents adding rules, workstation profiles, perception backends, and metrics.
Docker packaging remains optional and was not added: the supported Phase 1 path is a local install,
and the dashboard is loopback-only with no remote authentication. The final demo and evaluation
report are generated from the committed synthetic config and labels; real pilot validation is
still required under D-005.

## 7.1 Accuracy upgrade (A0-A5)

Status: A0-A5 implemented on 2026-12-01. This section covers the first real-footage findings, not a
new Phase 2 capability. The goal is better camera handling, person precision, phone recall, and
track continuity while keeping every event reviewable.

Baseline rules for this upgrade:

- Measure first. No accuracy gain is claimed without labels and a reproducible `lumen bench`
  result. Missing ground truth is reported as `not evaluated`, never inferred from anecdotal clips.
- New behavior is off by default or selected by a preset. `configs/default.yaml` changes only after
  explicit approval.
- No appearance embeddings, face recognition, appearance-based cross-camera matching, audio, or
  worker scoring. Worker identity comes only from printed tags (D-052). Track stitching is motion/position/time only and stays inside one camera.
- Hand/person crops used for inference are held in memory only. The saved annotated video and
  evidence follow the profile's rendering policy.
- Prefer small OpenCV/NumPy implementations. Ask before adding SAHI, onnxruntime, or another heavy
  dependency.
- If a schema changes, bump `schema_version` additively (currently `1.4`) and regenerate
  `schemas/*.json`. Update README, `docs/RULES.md`, and `docs/CONTRACTS.md` with each changed
  contract.

### A0 - Baseline, presets, and benchmark harness

Status: complete on 2026-11-30.

Deliverables:

- `configs/presets/fast.yaml` (current defaults), `balanced.yaml` (`yolo11s`, `imgsz: 960`,
  `target_fps: 10`), and `accurate.yaml` (`yolo11m`, `imgsz: 1280`, `target_fps: 10`).
- `lumen run --preset NAME` with `--config` selecting the complete base configuration. Presets are
  partial overlays on that base; the merged config is validated, hashed, and copied into the run
  output as `config.yaml`. `configs/default.yaml` is unchanged by a preset.
- `lumen bench --video X [--presets fast,balanced,accurate] [--coco-gt F] [--mot-gt F]
  [--phone-gt F]` writes `reports/bench.md` with:
  - person precision/recall and phone precision/recall, including phone-width buckets
    `<24 px`, `24-48 px`, and `>48 px`;
  - `tracked_persons` (unique temporary person ids) versus median per-frame `person_count`;
  - `track_fragmentation` defined as `(unique predicted person ids / unique MOT ground-truth
    person ids) - 1` (0.0 means no extra ids; positive values indicate fragmentation), plus
    MOT ID switches when MOT labels exist;
  - FPS, p50/p95 processing latency, and device for each preset. CPU and GPU rows are reported
    separately when both are run.
- A phone ground-truth format: COCO JSON with a `cell phone` category, `images[].frame_index` or
  image id mapped to run frame indices, and native-pixel `bbox: [x, y, width, height]`. The
  existing COCO loader is reused; `--phone-gt` may be a phone-only COCO file.
- Extend `docs/ANNOTATION_GUIDELINES.md` with phone labeling rules and size buckets.

Acceptance criteria:

- All three presets validate and run through `lumen run --preset` on a synthetic clip.
- `lumen bench` is deterministic on synthetic fixtures, writes a Markdown table with explicit
  `n/a`/`not evaluated` cells, and never commits videos, weights, databases, or benchmark output.
- Phone GT loading and width-bucket accounting have fixture tests; a missing phone GT file cannot
  silently produce a score.
- `pytest` and `ruff` pass; commit and push.

### A1 - Camera quality, motion, and optional preprocessing

Status: complete on 2026-11-30.

Deliverables:

- `lumen camera check --video X` reports resolution, FPS, duration, Laplacian-variance blur,
  brightness/contrast, estimated global motion, and a `static`/`moving` verdict with conservative
  recommendations (for example adjust FPS, fix mount, enable stabilization, or improve lighting).
- Per-frame global motion estimation (feature tracking or phase correlation) with a configurable
  threshold. Add `camera.expected_static: true`; when motion exceeds the threshold, log one warning,
  add `camera_motion` statistics to `manifest.json`, and attach a note to zone-based events:
  "camera moved; zone geometry may be invalid". Events are not suppressed.
- Optional `preprocess` block, every step off by default: `stabilize`, `enhance` (CLAHE on
  luminance), `denoise`, `sharpen` (unsharp mask), and `deinterlace`. Stabilization uses OpenCV
  feature-based affine alignment and writes frames in the first-frame/reference coordinate space so
  zones drawn on that frame stay valid. Document that preprocessed frames and detections share the
  reference space, not a silently rescaled space.

Acceptance criteria:

- `camera check` distinguishes deterministic static and shifted synthetic clips and reports all
  requested measurements.
- The warning is emitted once per run, manifest statistics are schema-valid, and zone events carry
  the motion note rather than disappearing.
- Preprocessing is off by default, deterministic, and stabilization is tested with synthetic
  shifted frames and a reference-space zone.
- Schema changes are versioned and exported; docs/CONTRACTS.md states the coordinate space.
- `pytest` and `ruff` pass; commit and push.

Implementation notes: `lumen camera check` lives in `lumen.camera.check`; per-run motion uses a
streaming feature/RANSAC estimator with phase-correlation fallback and records `camera_motion` in
the manifest. `camera.expected_static` defaults to true and `motion_threshold_px` to `3.0`.
Preprocessing is off by default, runs in a fixed order, keeps source dimensions, and stabilizes to
the first accepted frame. The schema version is `1.1`; readers accept `1.0` and `1.1`.
`configs/default.yaml` is unchanged.

### A2 - Person detection quality

Status: complete on 2026-11-30.

Deliverables:

- Class-specific confidence overrides: `detector.person_confidence` and
  `detector.phone_confidence`, with the existing `detector.confidence` as the fallback.
- Plausibility filters before tracking, with conservative defaults and bounds validation:
  `min_box_height_px`, `min_box_area_ratio`, aspect-ratio range, optional `ignore_regions`
  polygons in native pixels, and the existing edge filter. Non-person classes are unaffected.
- Optional pose-assisted verification, off by default: for person boxes below
  `verify_below_conf` (default `0.65`), require at least `min_visible_keypoints` (default `4`,
  visibility `>= 0.4`) in the matched pose, otherwise drop the person for event/feature output.
  Document that partly occluded real people may be dropped.

Acceptance criteria:

- Config validation rejects impossible thresholds/regions; filters are applied before tracking and
  have unit tests for each geometry boundary and ignored region.
- Pose verification has low-confidence kept/dropped fixture tests and is off by default; the demo
  and existing outputs are unchanged unless a preset or config enables it.
- Docs state the occlusion trade-off and that no filter turns a detection into a conclusion.
- `pytest` and `ruff` pass; commit and push.

Implementation notes: class overrides and all person geometry filters live in
`lumen.perception.filters`, are validated in `DetectorConfig`, and run after native mapping and
before tracking. Ignore regions use the bottom-center foot point and include the polygon boundary.
Pose verification is configured under `perception.pose`, is off by default, and drops unverified
low-confidence persons and their keypoints after pose association and before output, features, and
events. Presets can set the new fields; the shipped presets and `configs/default.yaml` are
unchanged.

### A3 - Phone detection (main goal)

Status: complete on 2026-11-30.

Deliverables:

- `phone_detection.mode`: `full_frame` (current), `tiled`, `hand_roi`, or `auto` (hand ROI when
  pose is available, otherwise tiled). Keep `full_frame` as the conservative default. Full-frame
  keeps the existing detector path; tiled and hand-ROI phone-only passes run after person tracking
  and, for hand ROI, after pose association so wrist locations are available.
- Tiled mode: overlapping tiles with `tile_size`/`overlap`, phone class only, coordinates mapped
  back to the full frame, cross-tile NMS, and `every_n_frames` cadence.
- Hand-ROI mode: for each tracked person with visible wrist keypoints, crop an in-memory square
  around each wrist with side `roi_factor * person bbox height` (`roi_factor` default `0.35`),
  upscale to `imgsz`, detect the phone class, and map boxes back. Crops are never persisted.
- Temporal confirmation: a phone is confirmed only when seen in at least N of the last M processed
  frames (default `3 of 5`), allowing a lower per-frame threshold (`0.15-0.20`) in hand-ROI mode.
  Confirmation is keyed by person track and wrist side when pose is available; a raw phone box is
  not relabeled as confirmed in storage. Size plausibility requires phone box height relative to
  person bbox height to fall in a configurable range.
- `PhoneUseRule` consumes confirmed phones only, keeps `persistence_s` and the event name
  `possible_phone_use`, and records mode, hits N/M, phone size, and wrist distance in its
  explanation/params. The detector class list stays configurable so custom weights with a
  `phone` class can be used; `docs/RULES.md` states that COCO `cell phone` does not cover tablets.

Acceptance criteria:

- FakeDetector scenarios cover full-frame, tiled, hand-ROI, and auto-fallback modes; synthetic
  geometry tests cover tile/ROI mapping and NMS merging.
- Confirmation tests cover below/at N of M, missed frames, and reset on track loss; the rule never
  fires on unconfirmed phones.
- No hand/person crop file is written in tests or runs. The phone event explanation contains
  mode, hits, size, and wrist distance.
- Bench reports phone precision/recall by width bucket when labels exist; otherwise it explicitly
  says the phone labels are missing.
- `pytest` and `ruff` pass; commit and push.

Implementation notes: `perception.phone_detection` adds `mode` (`full_frame` default, `tiled`,
`hand_roi`, `auto`), `class_names`, `tile_size`/`overlap`, `every_n_frames`, `roi_factor`,
`hand_roi_confidence`, `confirmation_hits`/`confirmation_window`, phone-height ratio bounds, and
`nms_iou`. The phone stage runs after tracking/pose, keeps main-pass phones, adds overlapping
tile or in-memory wrist-crop results, maps boxes to native pixels, and merges duplicates with NMS.
Crops are never written. Confirmation is keyed by temporary track and wrist side with a bounded
hit/miss history; confirmed phones carry additive `PhoneConfirmation` metadata while the raw class,
bbox, and confidence stay unchanged. `PhoneUseRule` consumes confirmed phones only and records
mode, hits/window, size, and distance. The schema is `1.2`; readers accept `1.0`-`1.2`.
`configs/default.yaml` is unchanged, but effective default phone-event timing shifts by the
confirmation warm-up (demo start 8.0 s to 8.4 s, end unchanged at 11.8 s). Cadence greater than 1
skips phone-only inference frames; keep it at 1 when the rule must accumulate on every frame.

### A4 - Tracking quality

Status: complete on 2026-11-30.

Deliverables:

- Implement `botsort` behind the existing `Tracker` interface with Ultralytics BOTSORT,
  `with_reid: false`, and `gmc_method: sparseOptFlow`. Add
  `configs/trackers/bytetrack_lumen.yaml` and `configs/trackers/botsort_lumen.yaml`; presets select
  the tracker.
- Optional motion-only tracklet stitching, off by default: merge a lost track with a new track when
  the gap is at most `max_gap_s` (default `2.0`), the constant-velocity predicted position is
  within `max_dist_person_heights`, and box size is similar. No appearance features. Persist
  `stitched_from` on merged detections and report track fragmentation before/after in bench.
- Add `People in frame: N` to the annotated HUD using per-frame person count derived from person
  detections; expose the same count to bench.

Acceptance criteria:

- BOTSORT builds with ReID disabled and flow-based global motion compensation; a test asserts the
  configuration and that no appearance/embedding path is used. The old `botsort` rejection test is
  replaced.
- Stitching tests cover accepted gaps and rejected distance, size, and time conditions; merging
  never crosses cameras.
- Bench reports fragmentation before/after and the overlay shows the count; schema changes are
  bumped/exported.
- `pytest` and `ruff` pass; commit and push.

Implementation notes: `BotSortTracker` forces `with_reid: false`, `model: null`, and
`gmc_method: sparseOptFlow` after loading the YAML, so appearance matching cannot be enabled by
configuration. `configs/trackers/bytetrack_lumen.yaml` and `botsort_lumen.yaml` provide explicit
presets; `fast` selects ByteTrack, `balanced` selects BoT-SORT, and `accurate` adds motion-only
stitching. Stitching is off by default and uses `video_time_s`, a constant-velocity predicted
centre, normalized distance, and width/height similarity. It never shares state across tracker
instances. Merged detections carry `stitched_from`; the schema is `1.3` and readers accept
`1.0`-`1.3`. The annotated HUD shows `People in frame: N`, and `lumen bench` reports fragmentation
before and after stitching. Real fragmentation gains remain unmeasured until MOT person tracks are
supplied.

### A5 - Performance and hardware

Status: complete on 2026-12-01.

Deliverables:

- Keep `device: auto` selecting CUDA when available; make `half` auto-enable only on CUDA (for
  example a tri-state `half: auto|true|false`, default `auto`) while CPU always stays full
  precision.
- Document manual CUDA PyTorch installation on Windows. Do not auto-install or download CUDA
  packages.
- `lumen bench` reports device and CPU versus GPU FPS; CI remains CPU-only.

Acceptance criteria:

- Device resolution and half-precision selection are unit tested, including CPU fallback and
  explicit overrides.
- Windows CUDA setup docs are present; no install script runs automatically.
- Bench output includes device/FPS, and CI still passes on CPU without CUDA.
- `pytest` and `ruff` pass; commit and push.

Implementation notes: `perception.detector.half` is tri-state (`auto`, `true`, `false`) with
`auto` as the default. `resolve_half` enables half precision only when the resolved device is
CUDA; `true` on CPU fails with a clear `PerceptionError`, and `false` keeps full precision on
every device. The README documents a manual Windows CUDA PyTorch install and verification command;
nothing installs or downloads CUDA automatically. `lumen bench --devices cpu,cuda` overrides the
detector and pose device for each preset run and adds a Hardware table with best/median FPS by
resolved device plus the CPU-versus-CUDA ratio. The default run still reports the resolved device
and FPS without requiring a GPU. CI remains CPU-only.

Stretch (not started; ask first): `lumen dataset export-review --run-id R --out data/finetune`
would export reviewed phone detections (confirmed positives, dismissed hard negatives) as a
YOLO-format dataset with heads blurred, local only and gitignored, plus fine-tuning docs. It is not
part of A0-A5 and requires separate approval.

Risk note: the biggest risk is claiming improvement without labels. Phone recall from hand ROI
depends on visible wrists and may fail at high camera angles or when hands overlap; tiled mode costs
CPU and can duplicate detections; lower phone thresholds raise false positives until temporal
confirmation is tuned; BOTSORT/GMC adds latency and can be confused by moving people; stabilization
can invalidate zone geometry if its reference space is not explicit; pose verification can drop
partly occluded people; and motion-only stitching can merge different people if thresholds are too
loose. All new behavior stays off or preset-scoped until bench evidence supports changing
`configs/default.yaml`. To measure phone gains, the user needs roughly 50-100 frames of COCO phone
boxes; to measure fragmentation, the user needs MOT person tracks on the same clip. Without those,
the report will say `not evaluated` and no accuracy number will be claimed.

## 8. Priority mapping

- Tier A (must demo): M0-M5.
- Tier B (best effort): M6 pose/features, M7 phone rule, M8 evaluation.
- Tier C (last): M7 inactivity rule.

If time is short, ship Tier A with a documented real-footage phone/absence gap rather than
weakening privacy or reviewability constraints.

## 9. Testing strategy

- Unit: schemas, config validation, timestamp anchor mapping, sampling, geometry, lifecycle,
  blur, rules, metrics, purge, auth, audit.
- Integration: fake detector/tracker/pose through the full pipeline on synthetic frames;
  JSONL and manifest schema validation; H.264 clip readability.
- API: FastAPI TestClient with temporary SQLite.
- Dashboard: Streamlit AppTest smoke plus repository tests; manual browser acceptance for M5.
- E2E: `lumen demo` in a temp output dir, then dashboard data checks.
- Deterministic: fixed seeds, fixed synthetic anchor, injected clocks, no network, CPU only.
- Every milestone: `ruff check .`, `pytest`, demo smoke; commit and push.

## 10. Data, secrets, and assets

- `data/raw/` and `data/labels/` are gitignored; only `.gitkeep` is committed.
- `models/` is gitignored; weights never committed.
- `outputs/` is gitignored; evidence and videos never committed.
- `schemas/` is committed; `reports/eval_report.md` sample is committed with synthetic provenance.
  `data/annotations/demo_events.json` is the only committed annotation; other annotation files are
  local and gitignored.
- No `.env`, tokens, API keys, or credentials in the repo. Configuration uses env vars and
  documented defaults.
- No dataset auto-download. Only user-provided videos/labels and synthetic data.
- Ultralytics weights may auto-download on first real run; the demo and tests never need them.
  This is documented in README/DECISIONS.

## 11. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Small phones in CCTV | Low recall, false negatives | Pose proximity + persistence; report modest recall honestly; no guessing |
| CPU throughput | Slow offline runs | 5 FPS sampling, small models, optional CUDA path, report latency |
| Track ID switches | Fragmented events | Per-camera only, evidence shows IDs, hysteresis/cooldown, document limits |
| Unknown wall-clock time | Wrong absence windows | Timestamp source on every record; absence requires trusted source |
| Clear evidence shows identifiable workers | Wider exposure if footage is shared | Apply camera grants, authenticated review, and site retention rules |
| Head blur obscures review cues | Harder review | Keep the local pilot clear and apply the hosted rendering policy where enforced |
| YOLO AGPL | Distribution constraints | No LICENSE yet; README/DECISIONS TODO; do not distribute weights |
| SQLite concurrency | API/dashboard contention | WAL, short transactions; PostgreSQL via DATABASE_URL |
| Empty repo / push auth | No remote backup | Stop and report auth failure; never request tokens in chat |
| Python 3.14 default | Install failures | Pin venv to 3.11; document |
| 18 GB disk | CUDA/weights pressure | CPU torch first; weights local; no large assets |

## 12. Assumptions logged in DECISIONS.md

1. One fixed camera per run; zones are static native-pixel polygons.
2. Phase 1 is offline recorded-video processing, not live streaming.
3. Classes are person and cell phone only; pose is COCO-17.
4. Track IDs are temporary, per-camera, reset per run. Permanent worker IDs come from tags (D-052).
5. Dashboard reads the shared database directly; the API is the integration surface.
6. Head blur is deployment-specific. See [D-051](DECISIONS.md#d-051---head-blur-is-deployment-specific).
7. API auth is optional and disabled when `LUMEN_API_KEY` is unset; local use only.
8. Target FPS defaults to 5; all thresholds are YAML-configurable.
9. Timestamp anchor policy as in section 4.2.
10. No LICENSE file yet due to Ultralytics AGPL-3.0; legal decision pending.

## 13. Resolved questions before M1

1. **Pilot footage:** none available; use synthetic/fake acceptance for M2 and defer real-footage
   validation. Tracked in M2.
2. **Timestamp policy:** approved with relative fallback (`timestamp = null`), no fabricated
   wall-clock time.
3. **GPU:** CPU-first; `device: auto`; optional CUDA README section after M2; CI CPU-only.
4. **Defaults:** approved, except phone persistence is 3.0 s. All are untuned and configurable.

## 14. Working agreement

- One milestone at a time; no work on later milestones before the current acceptance passes.
- After each milestone: tests + lint, demo smoke, commit `feat(mX): ...`, push `origin main`.
- If push fails for auth, stop and report; never ask for tokens in chat.
- Update PLAN.md checkboxes and DECISIONS.md with assumptions/decisions.
- Keep modules small, typed, documented, config-driven; no Phase 2-4 code.
- Ask before guessing when an ambiguity changes data contracts, privacy, or event semantics.

## 15. Phase 1 definition-of-done mapping

| Requirement | Milestone |
|---|---|
| Offline `lumen demo` end to end | M3, finalized M5/M7 |
| Real pilot video through dashboard | M2, M4, M5; real-clip validation deferred |
| Detections, per-camera tracks, timestamps, confidence | M2 |
| Zones/profiles via YAML without retraining | M3 |
| Event with evidence and human review | M3, M4, M5, M7 |
| Inactivity exceptions, never stillness = not working | M7 |
| Evaluation with labeled set, error analysis, latency, limitations | M8 |
| CI green, README/docs for a teammate | M9 |

---

## 16. Demo Mode Plan (D0-D7)

Status: proposed (awaiting user approval before implementation).
Date: 2026-12-05.

Goal: add a screen-recordable **Demo Mode** layer on top of the existing 8-page dashboard (`src/lumen/dashboard/`) backed by real pipeline outputs (`lumen run` / `lumen demo`) on a shared synthetic wall-clock timeline, with explicit `SIMULATED / DEMO REPLAY` badges on every simulated view/replay and preserving human-only `candidate for review` semantics throughout. Live Monitoring stays honest and continues to mark unconfigured real-time RTSP feeds unavailable.

Constraints:

- No new heavy dependencies without asking (reuse Streamlit `st.components.v1.html`, FastAPI, Pydantic, PyYAML, OpenCV, SQLite/PostgreSQL).
- Keep the existing 8 core pages (`PAGES` in `src/lumen/dashboard/registry.py`, `EXPECTED_PAGE_COUNT = 8`) intact; register Demo Mode pages under a separate `DEMO_PAGES` group in `st.navigation`.
- Videos stay gitignored; `demo/demo.yaml` points to local sample clips or runs cleanly with fallback synthetic generator for CI/offline environments.
- No invented capabilities, worker scores, or face recognition. The public demo stores no identities.
- Build order: **D0 -> D4 first**, then **D5 -> D7**. After each step: run `pytest` and `ruff check .`, add a `DECISIONS.md` entry, commit, push, and provide run instructions.

### D0 - Multi-Camera Demo Manifest & Shared-Timeline Seeder

Status: complete on 2026-12-05 (commit/D-044).

Deliverables:

- `demo/demo.yaml` manifest schema (`DemoManifest`, `DemoCameraSpec` in Pydantic):
  - `demo_id`, `timeline_start` (UTC ISO 8601, explicitly `TimestampSource.SYNTHETIC`), `loop_duration_s`, `shared_database_url` (optional override), `cameras: list[DemoCameraSpec]`.
  - Per camera: `id`, `display_name`, `area`, `video_path` (gitignored clip), `config_path`, `zones_file`, `loop_length_s`, `offset_s`, `synthetic_fallback: bool` (if a video clip is missing locally, optionally synthesize or fail clearly).
- New module `src/lumen/demo/seed.py` (`seed_demo_manifest`):
  - Loads and validates `demo/demo.yaml` (resolves relative paths from manifest root).
  - Runs the real pipeline (`run_ingestion`) per camera using `TimestampAnchor(wall_clock=timeline_start + timedelta(seconds=offset_s), source=TimestampSource.SYNTHETIC)` so all camera runs share one synchronized wall-clock timeline in `lumen.db` and emit `outputs/demo_seed/<camera_id>/annotated.mp4`, `frames.jsonl`, `detections.jsonl`, `events.jsonl`, `clips/`, and `keyframes/`, plus a `demo_session.json` index linking camera metadata, offsets, and run IDs.
- CLI support under `lumen demo`:
  - Keep `lumen demo` backward compatible while adding `lumen demo seed --manifest demo/demo.yaml --output-dir outputs/demo_seed [--force] [--fallback-synthetic]` (Typer subcommand/callback with `invoke_without_command=True`).
- `.gitignore`: ensure `demo/feed_*.jsonl` / generated demo artifacts under `outputs/` stay gitignored while `demo/demo.yaml` is committed.
- Tests: unit tests for `DemoManifest` validation, multi-camera timeline offset alignment in DB/manifests, and CLI `lumen demo seed` offline run.

### D1 - Camera Wall Page (`SIMULATED / DEMO REPLAY`)

Status: complete on 2026-12-05 (D-045).

Deliverables:

- Dashboard registry extension in `src/lumen/dashboard/registry.py`: add `DEMO_PAGES` separately from `PAGES` (8 core pages untouched) and render a `"Demo Mode"` section in `src/lumen/dashboard/app.py` via `st.navigation`.
- Page `src/lumen/dashboard/app_pages/demo_camera_wall.py`:
  - Persistent header badge: **`SIMULATED / DEMO REPLAY`** ("Synchronized replay of pre-processed pipeline runs; not live RTSP ingestion").
  - **2-6 tiles** selector/grid built from `demo_session.json` (or selected real runs from repository) in a self-contained **Streamlit HTML/JS component** (`streamlit.components.v1.html`) featuring:
    - Shared demo clock bar: Play/Pause, scrubbing slider, Loop toggle, speed (`0.5x`, `1x`, `2x`, `4x`), and shared wall-clock time readout.
    - Synchronized `<video>` playback across tiles using local run `annotated.mp4` artifacts (respecting each tile's `offset_s` and `loop_length_s`) served safely via a small local media helper / inline base64 or Streamlit static/range URL (verified to work offline in browser without copying files out of `outputs/`). Note: if Streamlit HTML video streaming across 2-6 multi-MB MP4s hits iframe/memory friction, ask the user before switching frameworks.
    - Per-tile live telemetry synced to the demo clock timestamp from `frames.jsonl` & `events.jsonl`: camera ID/area, **people count** at current frame, status chip (`Normal` / `Zone occupied` / `Alert active`), last candidate event badge, and `"DEMO REPLAY"` pill on every tile.
- Tests: pure helper tests for clock-to-frame/event index alignment (`demo_wall_timeline`) and `AppTest` smoke test for `demo_camera_wall.py` (with empty state and seeded runs).

### D2 - Alert Center Page (`Candidate for Review` + EN/AR Templates)

Status: complete on 2026-12-05 (D-046).

Deliverables:

- Page `src/lumen/dashboard/app_pages/demo_alert_center.py` (`DEMO_PAGES`):
  - Persistent **`DEMO REPLAY — Candidate Alerts Only`** banner.
  - Shared demo clock integration (`session_state` demo clock / timeline scrubber) so candidate events pop up when the demo clock reaches `event.start_video_time_s` / aligned wall-clock offset:
    - Instant Streamlit `st.toast` notification for newly crossed threshold events + prioritized live feed cards.
    - Deterministic severity mapping by `EventType`:
      - High: `restricted_zone_entry`
      - Medium: `possible_phone_use`, `possible_missing_ppe`, `unexpected_absence`
      - Low / Info: `zone_entry`, `inactivity_candidate`
    - Click/select an alert card to open the real head-blurred evidence clip & keyframes inline with immediate `Confirm` / `Dismiss` / `Uncertain` review actions (rationale required, writing directly to the shared `Repository` audit trail via existing review semantics).
  - Pure bilingual notification template formatter `src/lumen/demo/templates.py`:
    - Supports English (`en`) and Arabic (`ar`, RTL-ready) message templates for every `EventType`, explicitly stating **"candidate for review"** / **"تنبيه مرشح للمراجعة البشرية"** (never a verdict or worker score).
- Tests: unit tests for EN/AR template rendering across all 6 `EventType` values, severity mapping, clock-window event filtering, and `AppTest` review round-trip.

### D3 - Notification Preview & Pluggable Dispatch Interface

Status: complete on 2026-12-05 (D-047).

Deliverables:

- Clean notification backend interface in `src/lumen/demo/notifications.py`:
  - `NotificationBackend` protocol (`send(message: AlertNotification) -> DeliveryResult`) and `NotificationDispatcher`.
  - Built-in implementations:
    - `ConsoleNotificationBackend` (structured log / stdout preview).
    - `FileFeedNotificationBackend` (append-only JSONL feed e.g. `outputs/demo_seed/notifications_feed.jsonl` read back by the dashboard).
    - `TelegramNotificationBackend` (**OFF by default**; enabled only when explicitly toggled and `LUMEN_TELEGRAM_BOT_TOKEN` + `LUMEN_TELEGRAM_CHAT_ID` env vars are set; tests use mocked HTTP transport, zero network calls in CI).
- Dashboard integration inside `demo_alert_center.py` (or paired `"Dispatch & Mobile Preview"` panel):
  - Phone-style mobile chat mockup (Brand Kit styled HTML component) previewing the exact English or Arabic candidate alert card with severity pill, timestamp, camera/area, `"Candidate for human review"` disclaimer, and optional keyframe thumbnail.
  - Explicit channel toggles (Console, Dashboard File Feed, Telegram `[OFF by default - requires env token]`) and live dispatch log.
- Tests: unit tests for dispatcher routing, default-OFF Telegram guard when env tokens are unset, file-feed persistence/readback, and HTML phone preview rendering.

### D4 - Feature Map Page (`docs/features.yaml`)

Status: complete on 2026-12-05 (D-048).

Deliverables:

- Canonical capability inventory `docs/features.yaml` covering all Lumen modules/capabilities with exact status enum:
  - `implemented` (real code + tests), `prototype` (experimental / needs pilot tuning), `simulated` (Demo Mode replay / Stage 2 concept), `planned` (post-pilot Phase 2-4 roadmap).
  - Every entry records: `id`, `name`, `category`, `status`, `summary`, `evidence_paths` (verified repo files/commands), `limitations`, and `phase`. Strictly zero invented capabilities.
- Page `src/lumen/dashboard/app_pages/demo_feature_map.py`:
  - Loads and validates `docs/features.yaml` via Pydantic schema (`FeatureCatalog`), filterable by `status` and `category`.
  - Displays summary KPIs (`implemented` / `prototype` / `simulated` / `planned` counts), status pills, truthful evidence links/limitations, and clear warning that simulated/planned items are not active production capabilities.
- Tests: schema validation test proving every `evidence_paths` item in `docs/features.yaml` actually exists in the repository, plus `AppTest` smoke test for `demo_feature_map.py`.

### D5 - Machines Page (`SIMULATED - Stage 2`) + Telemetry Bridge Docs

Deliverables *(after D0-D4)*:

- Persistent **`SIMULATED - Stage 2 concept`** banner on `src/lumen/dashboard/app_pages/demo_machines.py`.
- Deterministic telemetry generator (`src/lumen/demo/machines.py`) driven by fault profiles from `demo/machines.yaml` (`vibration_rms_mm_s`, `temperature_c`, `current_a`, aligned to the shared demo clock), rendering machine cards (`OK` / `Warning` / `Fault`), live-updating trend chart (Altair/Streamlit native, no `plotly`), and fault alerts with attached keyframe/clip paths.
- `docs/TELEMETRY.md` documenting payload contracts, safety boundaries, and ESP32/PLC integration steps targeting `POST /telemetry/machine-state` (plus optional numeric sensor endpoint or telemetry extension so an ESP32 vibration node can push data later).

### D6 - Remote Access Docs & Architecture Diagram

Deliverables *(after D5)*:

- `docs/REMOTE_ACCESS.md` (with Mermaid edge-vs-cloud diagram) showing the planned data flow.
  Raw camera streams and full video stay on site. The remote path carries approved event records,
  clips, and keyframes under the remote deployment's rendering policy and authenticated transport.

### D7 - Optional Floor Map Page

Deliverables *(after D6, optional)*:

- Optional `src/lumen/dashboard/app_pages/demo_floor_map.py` rendering a static plant floor image/SVG (`demo/floor_plan.svg` or configurable YAML coordinates) with `SIMULATED / DEMO LAYOUT` badge, clickable camera markers synced to active alerts, and static zone overlays.

