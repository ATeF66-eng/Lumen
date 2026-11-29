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
    ENG --> EVID[Evidence: ring buffer, blur, H.264 clips, keyframes]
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
- No face embeddings, no face crops, no cross-camera matching, no identity table.
- Head blur is ON by default for annotated video and evidence clips. Pose head keypoints are
  used when visible; otherwise the top fraction of the person bbox. Configurable, never silently off.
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
| `perception.pose` | `yolo11n-pose.pt`, enabled | Needed for phone rule and head blur |
| `perception.features` | enabled, 2 s window, 1 s stride, min 3 frames, 0.5 visibility | Movement cues without guessing |
| `perception.device` | `auto` -> CUDA if available else CPU | Graceful fallback |
| `events.zone_entry` | enabled, debounce 3 frames, hysteresis 3, cooldown 10 s | Stable zone events |
| `events.possible_phone_use` | enabled, **3.0 s** persistence, wrist/upper-body proximity | Conservative |
| `events.unexpected_absence` | enabled only for profiles with trusted expected occupancy | No profile -> no event |
| `events.inactivity_candidate` | disabled | Hard constraint |
| `evidence.pre_roll` / `post_roll` | 5 s / 8 s | Review context |
| `evidence.head_blur` | enabled | Privacy |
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
remain untracked. The annotated H.264 video is written at the effective processing FPS and applies
head blur before drawing boxes/labels. YOLO checkpoints report a content-hash version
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
| Head blur removes review cues | Harder review | Configurable kernel/fallback; blur only heads; document trade-off |
| YOLO AGPL | Distribution constraints | No LICENSE yet; README/DECISIONS TODO; do not distribute weights |
| SQLite concurrency | API/dashboard contention | WAL, short transactions; PostgreSQL via DATABASE_URL |
| Empty repo / push auth | No remote backup | Stop and report auth failure; never request tokens in chat |
| Python 3.14 default | Install failures | Pin venv to 3.11; document |
| 18 GB disk | CUDA/weights pressure | CPU torch first; weights local; no large assets |

## 12. Assumptions logged in DECISIONS.md

1. One fixed camera per run; zones are static native-pixel polygons.
2. Phase 1 is offline recorded-video processing, not live streaming.
3. Classes are person and cell phone only; pose is COCO-17.
4. Track IDs are temporary, per-camera, reset per run; no re-identification.
5. Dashboard reads the shared database directly; the API is the integration surface.
6. Head blur defaults ON for all rendered videos.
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
