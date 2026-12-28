# Lumen - KAI Human Intelligence Engine, Phase 1

**Illuminating the shop floor: human-aware industrial perception with reviewable evidence.**

Lumen is an offline prototype that processes recorded video from industrial workplaces and
produces **reviewable candidate events** with short evidence clips. It detects people, keeps
temporary per-camera track IDs, applies configurable zones and workstation profiles, and lets a
manager confirm, dismiss, or mark an event as uncertain.

Lumen does not identify people by face or appearance, score workers, infer intent, or connect to
machine or safety systems. Track IDs are temporary and exist only inside one camera run.

> **Current operational status (commit `cb4ada6`, pending owner decisions `D1`–`D11`):**
> **Factory collection is on hold.** Privacy-locked execution (`LUMEN_DEPLOYMENT_PROFILE=production`
> or `container`, or `LUMEN_ALLOW_HEAD_BLUR_DISABLE` locking blur) enforces effective head blur,
> disables recorded and live capture, raw uploads, USB and recorded calibration, pipeline
> `WorkerIdStage` / `worker_id` tagging and `correct_event_worker` (after writability and
> event-existence/scope checks), review exports/training, `POST /runs`, `/live/*`, recorded
> operational media playback, and external transfers (assistant, Telegram, native network decoding,
> live-stream proxy, and live HTTP delivery). Authorized worker-management operations
> (`WorkerRegister`: `add`, `replace_tag`, `set_active`, `erase`) remain possible in non-public
> writable deployments, subject to the existing permission (`workers:write`) and storage checks;
> that reflects current code only and does not approve worker-tag issuance or cross-camera identity
> pending `D3`. Selecting
> [`configs/pilot_candidate.yaml`](configs/pilot_candidate.yaml) imposes pipeline-level restrictions
> only; media playback authorization and withholding are controlled independently by
> deployment/application settings (`Settings.privacy_locked`, `is_public_demo`, `is_raw_upload_path`)
> and route-level policies. Use synthetic fixtures and `configs/pilot_candidate.yaml` for
> privacy-locked rehearsals; see
> [docs/production/PRODUCTION_READINESS_AUDIT.md](docs/production/PRODUCTION_READINESS_AUDIT.md) and
> [docs/production/DECISIONS_REQUIRED.md](docs/production/DECISIONS_REQUIRED.md).

## Status

Phase 1 is feature-complete. See [PLAN.md](PLAN.md) for milestones and acceptance criteria, and
[DECISIONS.md](DECISIONS.md) for the decisions log.

- [x] M0 - Setup
- [x] M1 - Schemas, ingestion, CLI skeleton
- [x] M2 - Detection and tracking
- [x] M3 - Zones, events, evidence, demo
- [x] M4 - API and storage
- [x] M5 - Dashboard
- [x] M6 - Pose and movement cues
- [x] M7 - Phone, absence, inactivity rules
- [x] M8 - Evaluation
- [x] M9 - Polish, CI, documentation

## Architecture

```mermaid
flowchart LR
    V["Recorded video"] --> I["Ingestion<br/>timestamp + FPS sampling"]
    I --> D["Detector<br/>YOLO or fake"]
    D --> T["Tracker<br/>ByteTrack, BoT-SORT, or fake"]
    T --> P["Pose<br/>optional"]
    P --> F["Movement features"]
    T --> C["Zones and workstation profiles"]
    C --> R["Rule engine<br/>zone_entry, phone, absence, inactivity"]
    F --> R
    R --> E["Candidate events<br/>and evidence clips"]
    E --> J["JSONL + manifest"]
    E --> DB[("SQLite or PostgreSQL")]
    DB --> A["FastAPI"]
    DB --> UI["Streamlit dashboard"]
    J --> EV["Offline evaluation"]
    DB --> EV
```

The pipeline is one camera per run. Detections, temporary tracks, keypoints, and features are
written next to the candidate events, so a reviewer can inspect the evidence without rerunning the
model. The API and dashboard read the same repository; the JSONL files remain the human-readable
source of truth.

## Quickstart

Local setup uses Python 3.11 or 3.12. The default Python 3.14 is not supported by the current ML
stack.

```powershell
uv venv --python 3.11
uv pip install -e ".[dev]"
.venv\Scripts\pytest.exe
.venv\Scripts\ruff.exe check .
```

### Current Phase 1 usage

M4 added a queryable run/event/clip store and a local FastAPI service. M5 adds a Streamlit review
dashboard over the same repository. M6 adds optional COCO-17 pose and per-track sliding-window
movement features. M7 adds the remaining Phase 1 candidates: `possible_phone_use`,
`unexpected_absence`, and the disabled-by-default `inactivity_candidate`. M8 adds offline
evaluation: COCO detection metrics, MOT tracking metrics, event interval metrics, runtime
measurements, and review-based precision. M9 adds CI, the architecture/CLI/privacy/rule docs, and a
final demo/evaluation pass. A0 adds named accuracy presets and an offline preset benchmark. A1 adds
`lumen camera check`, run-level global-motion reporting, and optional off-by-default preprocessing.
A2 adds opt-in class confidence overrides, person-plausibility filters, ignore regions, and
pose-assisted verification for low-confidence person boxes. A3 adds phone-only tiled and hand-ROI
passes, temporal confirmation, and size plausibility for `possible_phone_use`.
Completed runs are persisted when `output.write_db` is true (the default).

When `LUMEN_DEMO_MODE` is unset, Lumen defaults to `"public"` (read-only synthetic demonstration
mode) and refuses local pipeline runs, writes, and API startup. For local synthetic evaluation,
runs, and review, set `LUMEN_DEMO_MODE=normal` (on bash/zsh: `export LUMEN_DEMO_MODE=normal`) and
optionally point `LUMEN_DATABASE_URL` and `LUMEN_OUTPUT_DIR` at an isolated local directory.

Under `privacy_locked` mode (`LUMEN_DEPLOYMENT_PROFILE=production` or `container`, or `local` with
`LUMEN_ALLOW_HEAD_BLUR_DISABLE` locking blur), non-synthetic ingestion, raw uploads, calibration,
exports, pipeline `WorkerIdStage` tagging, `correct_event_worker` (after writability and
event-existence/scope checks), and external transfers are disabled pending owner decisions `D1`–`D5`
and `D10` (authorized worker-management operations remain possible in non-public writable
deployments, subject to the existing permission and storage checks; see
[docs/PRIVACY.md](docs/PRIVACY.md) and `D3`). In `privacy_locked` or
`pilot_candidate` mode, `run_ingestion` requires locally staged
model files for enabled stages with a configured `model` path whose resolved backend is `yolo` and
that do not receive an explicit backend override object (no automatic weight download; `fake`/non-YOLO
backends, disabled stages, `model: null`, and explicit override objects bypass that check). The
four isolated synthetic-development switches (`LUMEN_DEVELOPMENT_RAW_UPLOAD`,
`LUMEN_DEVELOPMENT_RECORDED_CALIBRATION`, `LUMEN_DEVELOPMENT_REVIEW_EXPORT`,
`LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER`) default to off and have no effect under `public`,
`production`, `container`, or blur-locked hosts.

Try the demo first. It needs no weights, network, GPU, or real footage:

```powershell
$env:LUMEN_DEMO_MODE = "normal"
lumen demo --output-dir outputs/demo --force
```

The demo generates a synthetic 640x360 video, runs the real pipeline with fake detector, tracker,
and pose backends, and prints the output paths. It produces three reviewable candidates: a
`zone_entry` for a worker who enters the assembly station, a `possible_phone_use` while the phone
is near the worker's visible wrist, and an `unexpected_absence` after the station stays empty. The
workstation profile declares a stationary task, so the worker standing still never produces an
`inactivity_candidate`. The demo also writes deterministic pose keypoints and movement feature
windows. This synthetic CLI demo writes evidence clips and keyframes with head blur. The demo run is also
persisted to the database.

Review the demo in a browser (`LUMEN_DEMO_MODE=normal` must remain set in the shell; for
unauthenticated loopback-only API testing without RBAC or API keys, also opt in explicitly with
`LUMEN_ALLOW_INSECURE_LOCAL_API=1`, or see [docs/AUTH.md](docs/AUTH.md) for per-user RBAC):

```powershell
$env:LUMEN_DEMO_MODE = "normal"
$env:LUMEN_ALLOW_INSECURE_LOCAL_API = "1"   # loopback-only local dev without API credentials
lumen serve --host 127.0.0.1 --port 8000
# interactive API docs: http://127.0.0.1:8000/docs

lumen dashboard --port 8501
# dashboard: http://127.0.0.1:8501
```

Both surfaces read the same local database. Open a candidate, inspect its clip and keyframes, then
choose Confirm, Dismiss, or Uncertain. Dashboard, API, and repository reviews require a rationale
of 1–2000 characters after trimming. Each accepted decision records the rationale and actor in the
append-only audit history. Events start as `pending` and require a human decision.

Run a recorded video with zones (**historical/isolated local development workflow only** —
factory recordings are not approved pending `D1`–`D5`, and non-synthetic `lumen run` and
`lumen camera check` are blocked when `privacy_locked`):

```powershell
lumen camera check --video data/raw/pilot.mp4
lumen validate-config configs/default.yaml
lumen export-schemas

# Optional wall-clock anchor; omit it to keep timestamp=null and use video-relative time.
lumen run `
  --video data/raw/pilot.mp4 `
  --camera-id cam01 `
  --config configs/default.yaml `
  --start-time 2026-01-01T08:00:00Z
```

Zones are camera-specific native-pixel polygons. Draw them on the first video frame (the interactive
window automatically scales oversized frames to fit your display while saving coordinates in true
native pixels) and save a YAML file, then reference it from the run config.
**Current enforced behavior:** CLI `lumen zones draw` is disabled in `public` mode and unless
`LUMEN_DEVELOPMENT_RECORDED_CALIBRATION=1` in unlocked `local` `normal` mode (synthetic lab clips
only; not approved for factory calibration pending `D1`–`D2`). The dashboard **Draw Zones** page is
stricter: recorded calibration there additionally requires `LUMEN_DEVELOPMENT_RAW_UPLOAD=1` and
unauthenticated `local_open` mode (`auth_method == "local_open"`):

```powershell
lumen zones draw --video data/raw/pilot.mp4 --camera-id cam01 --out configs/zones/cam01.yaml
```

```yaml
context:
  zones_file: zones/cam01.yaml
  workstation_files: ["workstations/cam01.yaml"]
```

See `configs/zones/example_cam01.yaml` and `configs/workstations/example_cam01.yaml` for the file
format. Editing a polygon changes which zone and workstation candidates are produced; the model is
unchanged. Zones are validated against the camera resolution, and a mismatch is an error rather
than a silent scale.

For a deterministic, offline run with no weights and no GPU, use the fake backends:

```powershell
lumen run `
  --video data/raw/pilot.mp4 `
  --camera-id cam01 `
  --config configs/fake.yaml
```

Outputs go to `outputs/<run_id>/`:

```text
config.yaml       config snapshot
frames.jsonl      one FrameResult per processed frame, with detections, keypoints, and stage timings
detections.jsonl  one flat DetectionRecord per detection with frame/timestamp context
features.jsonl    per-track movement windows (bounds, counts, keypoint metrics, posture)
events.jsonl      candidate events with lifecycle, rule params, confidence, and evidence refs
annotated.mp4     H.264 video with boxes, track IDs, time, and per-frame person count.
                  The profile controls head blur and compact overlays.
clips/            one H.264 evidence clip per event (pre-roll + event + post-roll;
                  uses the same box/zone overlays)
keyframes/        first, peak-confidence, and last active frame per event
manifest.json     git commit/dirty, config hash, models, FPS, start/end, device, timestamp source,
                  and sampled peak process RSS
```

The annotated video is encoded at the effective processing FPS, so a 30-second clip sampled at
5 FPS plays for 30 seconds with 150 frames. Evidence clips use the same effective FPS and include
the configured pre-roll and post-roll. YOLO detection and pose weights are downloaded on the first
real run; the fake path, the demo, and the test suite never download weights. Real videos stay in
`data/raw/` and outputs stay in `outputs/`; both are gitignored.

### Pose and movement features

`perception.pose` is enabled by default and uses `yolo11n-pose.pt`. Pose inference runs on the
native frame, and pose boxes are associated to tracked person boxes by greedy IoU, so keypoints
carry the same temporary track ID as the detection they describe. Keypoints follow COCO-17 order.
A missing or non-finite joint is stored as `x: null`, `y: null`, `visibility: 0.0`; it is never
interpolated or guessed.

`perception.features` controls sliding windows per temporary track:

```yaml
perception:
  pose:
    enabled: true
    backend: yolo          # fake for offline tests and the demo
    match_iou: 0.3
  features:
    enabled: true
    window_s: 2.0
    stride_s: 1.0
    min_frames: 3
    min_visibility: 0.5
    posture_min_visibility: 0.5
```

Each `features.jsonl` row records the window start/end frame and video time, frame count, pose frame
count, visibility coverage, normalized keypoint displacement, centroid speed (pixels/s and
normalized by median person height), and coarse posture (`standing`, `sitting`, or `unknown`).
Insufficient or low-visibility keypoints produce `null` metrics and `posture: unknown`. These are
observations about a temporary track, not worker scores, intent, or productivity measures.

Set `perception.pose.enabled: false` for a detector-only run. Movement windows can still be
produced from boxes; keypoint-derived fields stay `null` and posture stays `unknown`.

### Person detection quality

Class confidence overrides and person-plausibility filters are opt-in. With the defaults below,
the detection stream is unchanged. All thresholds are inclusive: a box exactly at a threshold is
kept.

```yaml
perception:
  detector:
    confidence: 0.25            # fallback for every class
    person_confidence: null     # e.g. 0.4; overrides confidence for person boxes
    phone_confidence: null      # e.g. 0.2; overrides confidence for cell phone boxes
    min_box_height_px: 0.0      # 0 disables; native pixels
    min_box_area_ratio: 0.0     # 0 disables; bbox area / frame area
    min_aspect_ratio: 0.0       # 0 disables; bbox width / bbox height
    max_aspect_ratio: 0.0       # 0 disables
    ignore_regions: []          # native-pixel polygons; foot point inside is dropped
```

The geometry filters apply only to `person` detections, after detector coordinates are mapped back
to native pixels and before tracking. A person foot point is `((x1 + x2) / 2, y2)`; a point on an
ignore-region boundary counts as inside, matching zone containment. `cell phone` and other classes
pass through unchanged. YOLO runs at the lowest configured class threshold so a lower person or
phone override can recover boxes, and the pipeline then applies the exact per-class threshold.

Pose verification is also off by default. It is a precision aid for low-confidence person boxes, not
proof that a box is false and not evidence that someone is absent:

```yaml
perception:
  pose:
    enabled: true
    verify_low_confidence: false
    verify_below_conf: 0.65        # strictly below this confidence is checked
    min_visible_keypoints: 4       # visibility >= min_keypoint_visibility
    min_keypoint_visibility: 0.4
```

When enabled, a person below `verify_below_conf` is kept only if the matched pose has enough visible
keypoints. Otherwise the person and its pose are dropped before frame/detection output, annotation,
features, and events, so a guess does not flow downstream. Partly occluded real people may be dropped;
lower `min_visible_keypoints` or disable verification if that trade-off is unacceptable. The demo and
existing outputs are unchanged unless a config or preset enables these filters.

### Tracking quality

The tracker is configurable per run and per preset. `bytetrack` remains the default. `botsort`
adds sparse optical-flow global motion compensation for moving cameras. ReID is forced off in
the adapter: no appearance embedding is computed, stored, or compared, and `with_reid` or `model`
values in a YAML cannot enable it.

```yaml
perception:
  tracker:
    backend: bytetrack          # bytetrack | botsort | fake
    tracker_yaml: configs/trackers/bytetrack_lumen.yaml
    stitching:
      enabled: false            # motion-only; off by default
      max_gap_s: 2.0
      max_dist_person_heights: 1.5
      min_size_similarity: 0.5
```

Stitching merges a newly assigned id into a recently lost id only when the video-time gap,
constant-velocity predicted position, and box size all fit. It uses no appearance features and
one stitcher instance is bound to one tracker/camera, so merges never cross cameras. Merged
detections keep the established id and record the replaced id in `stitched_from`. The annotated
HUD shows `People in frame: N` from that frame's person detections, and the benchmark reports
fragmentation before and after stitching. `configs/presets/fast.yaml` selects ByteTrack,
`balanced` selects BoT-SORT, and `accurate` selects BoT-SORT with stitching enabled.

### Phone detection passes

**Historical local Windows development profile (not approved for factory use):** On Windows,
Live Monitoring and Upload & Run's **Final config** option used `configs/final_config.yaml`, one
four-model profile for people, pose, phones, and PPE (`head_blur` off, `worker_id` on,
`training_frames: 3`, `write_db: true`). **Current enforced behavior:** `privacy_locked` rejects
`configs/final_config.yaml` and disables USB capture and unapproved collection. The synthetic-only
candidate profile pending owner approval is [`configs/pilot_candidate.yaml`](configs/pilot_candidate.yaml)
(`pilot_candidate: true`, `head_blur.enabled: true` with `kernel: 31`, `worker_id.enabled: false`,
`training_frames: 0`, `write_db: false` — pipeline-level restrictions only; media playback
authorization and withholding are controlled independently by deployment settings and route-level
policies).
**Phone candidates** counts unconfirmed phone detections on the current frame without drawing extra
boxes. A wrist-confirmed phone is outlined in orange and adds **Phone** to a person's label. A
person turns red with a filled label only while a rule event is open, such as **PHONE USE**. See the [Windows camera setup](docs/DEPLOYMENT.md#windows-camera-pilot-on-the-shared-platform).

Phone detection defaults to the existing full-frame detector path. Tiled and hand-ROI modes add a
phone-only pass after tracking (and after pose association for hand ROI). They target small or
partly occluded phones that a full-frame pass misses. Crops are held in memory only; no hand or
person crop is written to disk.

```yaml
perception:
  phone_detection:
    mode: full_frame           # full_frame | tiled | hand_roi | auto
    model: null                # optional dedicated phone-only checkpoint (e.g. models/fpi_phone_yolo11s.pt)
    backend: null              # optional override (yolo | fake); defaults to detector.backend
    imgsz: null                # optional inference size override for the dedicated phone model
    device: null               # optional device override; defaults to detector.device
    half: null                 # optional half-precision override; defaults to detector.half
    class_names: ["cell phone", "phone"]
    tile_size: 640             # native pixels
    overlap: 0.2
    every_n_frames: 1          # phone-only passes only
    roi_factor: 0.35           # square side / person bbox height
    hand_roi_confidence: 0.20  # lower threshold for wrist crops
    confirmation_hits: 3       # N of ...
    confirmation_window: 5     # ... the last M processed phone frames
    min_phone_height_ratio: 0.02
    max_phone_height_ratio: 0.40
    nms_iou: 0.5
```

- `full_frame` keeps the existing main-detector path when `model` is `null`; when a dedicated
  `phone_detection.model` is set, it runs an additional full-frame pass with that model and merges
  any main-pass phones with NMS.
- `tiled` covers the native frame with overlapping tiles, maps every box back to native pixels, and
  merges duplicates with cross-tile NMS. `every_n_frames` controls the cadence.
- `hand_roi` crops a square around each visible wrist sized `roi_factor` times the person bbox
  height, runs the phone-only pass at `hand_roi_confidence`, and maps boxes back. The detector
  resizes the crop to `imgsz`, so a small crop is effectively upscaled.
- `auto` uses `hand_roi` when pose is enabled and otherwise `tiled`. `hand_roi` requires pose.
- Both phone-only modes keep main-pass phone boxes and merge duplicates with the extra pass, so a
  clear full-frame phone is not lost when a tile or wrist crop misses it.
- A phone is confirmed only after a plausible hit in at least N of the last M processed phone
  frames, keyed by temporary person track and wrist side. A plausible phone height must fall inside
  the configured fraction of the associated person's bbox height. Losing the track or wrist resets
  the history.
- Confirmation is additive metadata on the raw `Detection`; class, bbox, and confidence are not
  relabeled. `possible_phone_use` ignores unconfirmed phones. When pose is unavailable there is no
  wrist key, so phones stay unconfirmed.
- A cadence above 1 skips the extra phone-only inference on those frames and leaves their main-pass
  phones unconfirmed. Keep `every_n_frames: 1` when phone-use persistence must accumulate on every
  frame.

When `phone_detection.model` is `null`, at least one `class_names` entry must also be in
`perception.detector.classes` for a phone-only mode. When a dedicated `phone_detection.model` is
configured, `perception.detector.classes` can stay `["person"]` while the phone model handles
`phone` or `cell phone` detections. COCO `cell phone` does not cover tablets; custom weights may
expose a `phone` class. Full-frame mode is the conservative default. Tiled and hand-ROI modes cost
extra inference calls, so benchmark them on the target clip before choosing a default.

### PPE detection (helmet and safety vest)

`perception.ppe` is opt-in (`enabled: false` by default) and runs on in-memory padded crops around
each tracked person (`never written to disk`), translating detections back to native pixels and
keeping the best head (`helmet` / `no_helmet`) and torso (`vest` / `no_vest`) observation per track:

```yaml
perception:
  ppe:
    enabled: false
    model: null                # e.g. models/ppe_yolo11s.pt
    confidence: 0.30
    imgsz: 512
    class_names: ["helmet", "no_helmet", "vest", "no_vest"]
    every_n_frames: 1
    pad_x: 0.15
    pad_top: 0.18
    pad_bottom: 0.05
    min_person_height_px: 48.0
```

When `output.draw_ppe_boxes` is `false` (the default), annotated videos keep faces unobstructed and
summarize detected status on each person label (for example `H:OK V:NO`) instead of drawing inner
helmet/vest sub-boxes.

### Detector edge-confidence filter

Partial people at a frame border often produce truncated, low-confidence person boxes. The edge
filter is opt-in and only affects `person` detections:

```yaml
perception:
  detector:
    edge_min_confidence: null   # off by default
    edge_margin_px: 8           # native pixels
```

When `edge_min_confidence` is set, a person box is dropped if any of its edges touches or lies
within `edge_margin_px` native pixels of the frame border and its confidence is below the
threshold. A box exactly at the threshold is kept. Non-person classes such as `cell phone` are
never filtered. The filter runs after detector coordinates are mapped back to native video pixels
and before tracking, so it changes which boxes are tracked but not the stored coordinate space.
For warehouse clips with partial people at the frame edge, `edge_min_confidence: 0.65` is a
starting point, not a tuned value; check the detections and evidence before relying on it.

### Camera check, motion, and preprocessing

Check a clip before tuning the detector. The command reports resolution, source FPS, duration,
Laplacian-variance blur, brightness, contrast, and global motion, then gives a `static`/`moving`
verdict:

```powershell
lumen camera check --video data/raw/pilot.mp4
lumen camera check --video data/raw/pilot.mp4 --target-fps 10 --json
```

Motion is measured between sampled frames in native pixels. The default threshold is `3.0` px per
sampled frame, matching the default `ingestion.target_fps: 5`. Recommendations are conservative;
they point to focus, lighting, capture FPS, resolution, mount stability, or stabilization rather
than claiming a model problem.

During `lumen run`, the same motion estimate is recorded in `manifest.json` as
`camera_motion`. With the default `camera.expected_static: true`, sustained motion over
`camera.motion_threshold_px` (at least two over-threshold comparisons and at least 10% of analyzed
frames; short clips need every comparison) logs one warning per run, and zone-scoped events get the
note `camera moved; zone geometry may be invalid`. Events are not suppressed.

```yaml
camera:
  id: cam01
  name: Assembly camera
  expected_static: true       # warn and annotate zone events when motion exceeds the threshold
  motion_threshold_px: 3.0    # native pixels per sampled frame
```

Optional preprocessing is off by default. Enable only the steps the clip needs:

```yaml
preprocess:
  stabilize: false            # feature-based affine alignment to the first frame
  enhance: false              # CLAHE on luminance
  denoise: false              # 3x3 median
  sharpen: false              # unsharp mask
  deinterlace: false          # vertical line blending
  clahe_clip_limit: 2.0
  sharpen_amount: 0.5
```

Stabilization keeps the source dimensions and writes every frame in the first frame's native
coordinate space. Zones drawn on that first frame remain valid. Detections and stored bboxes use
that same reference space; the pipeline does not silently rescale zones or detections. New schema
records are `schema_version: "1.5"`; readers still accept `1.0` through `1.4`.

### Presets and benchmarking

Named presets tune detector size, inference size, sampling rate, and tracker choice without
changing the camera, rules, privacy settings, or output policy:

| Preset | Detector | `imgsz` | `target_fps` | Tracker |
| --- | --- | --- | --- | --- |
| `fast` | `yolo11n.pt` | 640 | 5 | ByteTrack |
| `balanced` | `yolo11s.pt` | 960 | 10 | BoT-SORT |
| `accurate` | `yolo11m.pt` | 1280 | 10 | BoT-SORT + stitching |

Apply a preset to the default config or to an explicit `--config`:

```powershell
lumen run `
  --video data/raw/pilot.mp4 `
  --camera-id cam01 `
  --config configs/default.yaml `
  --preset balanced
```

`--config` selects the complete base configuration and `--preset` overlays only the preset's
tuning values. The effective configuration is validated again, included in the config hash, and
written to the run's `config.yaml`; values omitted from a preset keep the base value. Presets do
not change `configs/default.yaml` by themselves, and the fake backend ignores model filenames, so
`--preset` also works with `configs/fake.yaml` for offline checks.

Compare presets on one clip with the offline benchmark:

```powershell
lumen bench `
  --video data/raw/pilot.mp4 `
  --config configs/default.yaml `
  --presets fast,balanced,accurate `
  --coco-gt data/annotations/coco.json `
  --mot-gt data/annotations/gt.txt `
  --phone-gt data/annotations/phone.json `
  --phone-classes "cell phone,phone" `
  --out reports/bench.md
```

Each preset runs in a temporary directory with annotated video and database output disabled. The
report contains wall-clock FPS, p50/p95 per-frame latency, device, person precision/recall, phone
precision/recall by native-pixel width (`<24`, `24-48`, `>48`), unique tracked persons versus the
median per-frame person count, MOTA/IDF1/HOTA when MOT labels exist, and track fragmentation
`(unique predicted person ids / unique MOT person ids) - 1` both before and after motion-only
stitching. A Hardware table groups FPS by resolved device, and `--devices cpu,cuda` runs each
preset once per device to report the measured CPU-versus-GPU ratio. Missing labels are reported as
`not evaluated`; no score is synthesized. Phone labels should cover roughly 50-100 frames across
the expected sizes; see [docs/ANNOTATION_GUIDELINES.md](docs/ANNOTATION_GUIDELINES.md) for the
COCO format. Benchmark output is gitignored and no video, weights, or labels are uploaded.

### Hardware and CUDA

`device: auto` resolves to `cuda:0` when PyTorch reports an available CUDA device and to `cpu`
otherwise. `half: auto` (the default) uses half precision only on CUDA; CPU and MPS always stay
full precision. Set `half: true` to require CUDA half precision (it fails clearly on CPU) or
`half: false` to force full precision on every device.

```yaml
perception:
  detector:
    device: auto
    half: auto
```

Lumen never installs drivers, CUDA, or a CUDA build of PyTorch. On Windows, install a CUDA build
manually into the project virtual environment, which is managed by `uv`. The wheel index must
publish a build for the installed `torch` version; this repository currently resolves
`torch 2.15.0`, whose CUDA 13.2 wheels live under `cu132`. Check `uv pip list` and the
[PyTorch install selector](https://pytorch.org/get-started/locally/) if your versions differ.

```powershell
# Check the NVIDIA driver first; CUDA 13.x needs a recent driver.
nvidia-smi

# Install the CUDA build that matches torch 2.15.0 / torchvision 0.29.x.
uv pip install --index-url https://download.pytorch.org/whl/cu132 "torch==2.15.0+cu132" "torchvision==0.29.1+cu132"

# Verify: the version should end in +cu132 and is_available() should be True.
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA')"
```

Keep the CPU build if the check prints `False`; Lumen still runs. Compare CPU and GPU throughput on
the same clip with:

```powershell
lumen bench --video data/raw/pilot.mp4 --presets fast,balanced --devices cpu,cuda --out reports/bench-gpu.md
```

The report adds a Hardware table with resolved device, best FPS, and median FPS, plus the measured
CPU-versus-CUDA ratio. A requested CUDA device that PyTorch cannot see fails with a clear error
instead of falling back silently. CI stays CPU-only and does not need CUDA.

### Event rules

`events` configures the candidate rules:

```yaml
events:
  zone_entry:
    enabled: true
    debounce_frames: 3
    hysteresis_frames: 3
    cooldown_s: 10.0
  possible_phone_use:
    enabled: true
    persistence_s: 3.0
    wrist_distance_person_heights: 0.35
    min_wrist_visibility: 0.5
    cooldown_s: 30.0
    hysteresis_frames: 1
    debounce_gap_frames: 0
    upper_body_min_fraction: 0.15
    upper_body_max_fraction: 0.75
  unexpected_absence:
    enabled: true
    threshold_s: 30.0
  inactivity_candidate:
    enabled: false
    threshold_s: 60.0
    movement_threshold: 0.01
    cooldown_s: 60.0
    require_pose: true
  possible_missing_ppe:
    enabled: false
    required_items: ["helmet", "vest"]
    require_explicit_negative: true
    min_confidence: 0.35
    persistence_s: 2.0
    debounce_gap_frames: 2
    hysteresis_frames: 3
    cooldown_s: 30.0
    zones_only: false
```

- `possible_phone_use` requires a tracked person, a visible wrist, and a temporally confirmed phone
  detection whose center is in the person's upper-body band and whose distance to the wrist is at
  most `wrist_distance_person_heights` times the person height. It persists for `persistence_s`
  before a candidate opens. It is never a statement that the person used a phone.
- `unexpected_absence` is workstation-scoped. A workstation profile must declare
  `expected_occupancy`; the station must have no person foot point inside its zones for
  `threshold_s` while the trusted wall clock is inside a declared window. With a video-relative
  clock, no absence candidate is emitted. Confidence is null with basis `not_applicable`. Because
  the evidence ring buffer only holds the configured pre-roll, a long absence debounce can start
  the clip after the backdated event start; the evidence notes record the actual clip range.
- `inactivity_candidate` is off by default. It needs a workstation profile that does not set
  `stationary_task` or `allowed_wait`, a continuous window of at least `threshold_s` inside the
  station, normalized centroid speed below `movement_threshold`, and, when `require_pose` is true,
  pose visibility in at least half the window. Detection gaps and leaving the station reset the
  window. Confidence is null with basis `not_applicable`.
- `possible_missing_ppe` is off by default and requires `perception.ppe.enabled: true`. When
  `require_explicit_negative` is `true` (default), a candidate opens only after explicit `no_helmet`
  or `no_vest` detections persist for `persistence_s` so occluded workers are not flagged on absence
  alone. Set `zones_only: true` to evaluate only persons standing inside an enabled zone.

A profile can disable a rule for its own station with `rule_overrides`, for example
`rule_overrides: {inactivity_candidate: {enabled: false}}`. Rules without their prerequisites (no
zones, no eligible workstation, no pose for phone or inactivity) are not built, so a run does not
create empty evidence directories. These are 2D heuristics: perspective, occlusion, and missed
detections can still produce a candidate, which is why every event carries evidence and starts
`pending` for human review.

### Storage

SQLite is the default: completed runs, their events, clips, and review audit rows are written to
`lumen.db` (WAL mode, foreign keys on) when `output.write_db` is true. The JSONL and manifest files
remain the human-readable source of truth; the database is a queryable projection.

PostgreSQL is selected with `DATABASE_URL` or `LUMEN_DATABASE_URL`:

```powershell
uv pip install -e ".[dev,postgres]"
$env:DATABASE_URL = "postgresql+psycopg://lumen:secret@localhost:5432/lumen"
lumen run --video data/raw/pilot.mp4 --camera-id cam01 --config configs/default.yaml
```

The `LUMEN_DATABASE_URL` spelling takes precedence when both are set. Schema versions are tracked in
`schema_migrations` (`0001_core_tables` through `0005_worker_identity`); inspect or run upgrades
with `lumen db status` and `lumen db migrate` (historically early Phase 1 had no migration tool).
Back up the database before changing versions.

### Review API

```powershell
$env:LUMEN_DEMO_MODE = "normal"
lumen serve --host 127.0.0.1 --port 8000
```

Interactive documentation is at `http://127.0.0.1:8000/docs`. Endpoints:

- `GET /runs` - list persisted run manifests (`video_path` is redacted to `stream://redacted` for
  network URIs except valid `live://camera/<id>` identifiers matching
  `live://camera/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}`, which are preserved, and to
  `recording://withheld` for local files when `privacy_locked`).
- `POST /runs` - register an externally produced run manifest. Request bodies failing `RunManifest`
  schema validation (`src/lumen/schemas.py`, `LumenModel` with `extra="forbid"` to reject unknown
  fields) can return HTTP `422` before
  handler-level checks run. For a valid manifest, authentication and authorization
  (`require_permission(Permission.RUNS_WRITE)`, rejecting mapped live-worker keys) return `401` when
  unauthenticated or `403` when unauthorized. Inside the handler, `privacy_locked` returns `403`
  (`run registration is disabled pending media approval`); path validation then returns `400`
  (`run_id must stay within LUMEN_OUTPUT_DIR`) if the resolved target equals `LUMEN_OUTPUT_DIR`,
  escapes it, or falls inside a prohibited raw-upload root (`<output_dir>/uploads` or
  `*-raw-development`); and a duplicate `run_id` returns `409`. Not every invalid request follows
  the same status-code path.
- `GET /events` - filter by `date` (UTC), `camera_id`, `zone_id`, `event_type`, `review_status`,
  `run_id`, with `limit` and `offset`.
- `GET /events/{event_id}` - full candidate event with evidence references.
- `PATCH /events/{event_id}/review` - set `confirmed`, `dismissed`, or `uncertain` with a
  required string `note` of 1–2000 characters after trimming. An invalid note returns HTTP `422`.
  Each accepted decision appends an audit row with the trimmed note and actor.
- `GET /events/{event_id}/audit` - append-only review history for one event.
- `GET /clips/{clip_id}` - evidence clip. Auth (`events:read`, rejecting mapped live-worker keys)
  runs first (`401` unauthenticated, `403` unauthorized). Next, `privacy_locked` returns HTTP `404`
  (`clip unavailable pending provenance review`). Otherwise only files under the registered run
  output directory (and outside raw upload roots) are served with
  `Cache-Control: private, no-store`; missing clips, traversal, absolute paths, and raw upload roots
  return `404`.
- `GET /health` - liveness plus a database ping (returns generic `503` `database unavailable: [REDACTED]` on failure).

The API requires authentication by default: per-user bearer tokens (`LUMEN_AUTH_ENABLED=1` with
`LUMEN_AUTH_SECRET`) or static keys such as `LUMEN_API_KEY`. Mapped live-worker keys
(`LUMEN_LIVE_WORKER_CAMERA_KEYS`) are restricted to `/live/*` endpoints. When
`LUMEN_LIVE_INGESTION_ENABLED` is off at startup, the `/live` router is not mounted (`404` before
auth runs). When `/live` is mounted, authentication and worker-key checks run before route privacy
checks: unauthenticated calls return `401`, non-`runs:write` or unmapped/non-dedicated callers
return `403`, and valid mapped worker-key requests subsequently receive `404` when `privacy_locked`
or live ingestion is disabled. There is no implicit unauthenticated
ADMIN fallback. For loopback-only local development without credentials, opt in explicitly with
`LUMEN_ALLOW_INSECURE_LOCAL_API=1`; it is disabled by default and rejected in production/container
profiles, on non-loopback hosts or binds, and when proxy headers are trusted. `lumen serve` refuses a
non-loopback host such as `0.0.0.0` unless authentication is configured. The audit actor is `api`
for static-key access and the authenticated username for per-user sessions. `POST /runs` always
registers the run under `LUMEN_OUTPUT_DIR/<run_id>`; clients cannot choose another output root.

### Review dashboard

```powershell
lumen dashboard --port 8501
```

Open `http://127.0.0.1:8501`. The dashboard reads the same SQLite or PostgreSQL database directly
(D-007); loopback-only local development without credentials requires no API key when auth is not
enabled, whereas per-user RBAC is mandatory in `production`/`container` profiles (and whenever auth
is enabled or users exist). Under `privacy_locked`, recorded media playback is withheld pending
provenance review. It provides:

- a run selector and filters for event type, review status, and zone;
- a paginated candidate event queue and a detail view with the rule explanation, effective parameters,
  confidence basis, evidence clip, annotated run video, and keyframes;
- explicit Confirm, Dismiss, and Uncertain actions with a required non-empty note; each action appends an
  audit row and updates the same review state the API exposes;
- a Pending filter selected by default that advances to the next candidate after a saved review.
  Select All to revisit past decisions;
- audit history for the selected event;
- system health with database status, latest-run throughput, p50/p95 frame-processing latency from
  `frames.jsonl`, and review counts for the selected run.

Evidence paths are confined to the registered run directory, and null timestamps or confidences
are shown as `n/a`, never filled in. The dashboard does not display identity, intent, or worker
scores.

### Deploying the dashboard

To run the authenticated dashboard and API together on one host, see the
[Lumen Docker Compose guide](docs/DEPLOYMENT_COMPOSE.md).

The dashboard is a long-running Streamlit server, not a Vercel-compatible serverless app. The free
read-only public synthetic demo runs on Streamlit Community Cloud at
<https://lumen-demo.streamlit.app>. A CPU-only `Dockerfile`, a Render blueprint, and a Fly.io
configuration are included for the full review dashboard on Render/Fly/Railway. Authenticated
hosted deployments use per-user RBAC: set `LUMEN_AUTH_ENABLED=1` with a strong `LUMEN_AUTH_SECRET`,
and provision the first administrator via `LUMEN_BOOTSTRAP_ADMIN_USERNAME` plus a password/password
file (first start only) or `lumen auth bootstrap-admin`. The legacy shared
`LUMEN_DASHBOARD_PASSWORD` remains only for local compatibility. Durable runs and authored zones
also need a persistent volume for `/data`. Container and production deployments enforce
`privacy_locked` (`LUMEN_DEPLOYMENT_PROFILE=container`/`production`, and
`LUMEN_ALLOW_HEAD_BLUR_DISABLE=0` in `Dockerfile`), keeping raw uploads, calibration, exports,
live/recorded factory collection, external transfers, and recorded operational media disabled
pending owner approvals (`D1`–`D5`, `D10`). The public demo accepts no uploads, reviews, or zone
writes. See [docs/AUTH.md](docs/AUTH.md) and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

### Evaluation

`lumen eval report` reads a completed run directory and writes a deterministic Markdown report. It
is offline and read-only: it never downloads a dataset, changes a run, or fabricates a score for
missing labels.

```powershell
lumen eval report `
  --run-dir outputs/demo `
  --coco-gt data/annotations/coco.json `
  --mot-gt data/annotations/gt.txt `
  --events-gt data/annotations/demo_events.json `
  --out reports/eval_report.md

lumen eval reviews --run-id demo
```

- `--coco-gt` evaluates `detections.jsonl` with COCO annotations: AP/mAP at IoU 0.50:0.05:0.95,
  AP50, AP75, precision/recall/F1 at `--score-threshold`, and false-positive reasons.
- `--mot-gt` evaluates tracked person boxes with MOT `gt.txt`: MOTA, IDF1, ID switches, HOTA,
  DetA, and AssA at `--match-iou`.
- `--events-gt` matches candidate intervals against labeled video-time intervals, one-to-one per
  event type, with temporal IoU and optional zone/workstation scope. It reports per-type and
  overall precision/recall/F1, false alerts per camera-hour, and start delay.
- Runtime metrics always come from the manifest and `frames.jsonl`: wall-clock throughput,
  p50/p95 per-frame and per-stage latency, and peak process RSS.
- `--include-reviews` adds `confirmed / (confirmed + dismissed)` precision for the run.
  `pending` and `uncertain` are reported separately and excluded from the denominator.
  `lumen eval reviews` prints the same table without a run report.

Sections without ground truth are explicitly marked "not evaluated". The committed
[reports/eval_report.md](reports/eval_report.md) is a synthetic demo sample; it does not claim
field accuracy. See [docs/ANNOTATION_GUIDELINES.md](docs/ANNOTATION_GUIDELINES.md) for label
formats and matching rules.

### Retention for evidence and run files

```powershell
lumen purge --older-than-days 30 --dry-run
lumen purge --older-than-days 30
```

Purge removes old events and their clip/keyframe files, then writes one audit summary row. Events
with a wall-clock start use `start_timestamp`; video-relative events use their creation time. Runs
and review audit history are retained. A dry run reports counts without changing rows or files.

```powershell
lumen purge-run-artifacts --older-than-days 30 --dry-run
lumen purge-run-artifacts --older-than-days 30 --apply
```

`purge-run-artifacts` expires `annotated.mp4` and the frame, detection, feature, and event JSONL
exports from registered runs older than the cutoff, measured from completion time. Preview is
the default and lists the exact paths. Apply uses the matching on-disk manifest and skips files
modified after it. The database, event clips and keyframes, manifest, config snapshot, and source
video remain available. Run file-based evaluations before expiring their inputs.

## CLI reference

| Command | Purpose |
| --- | --- |
| `lumen demo --output-dir outputs/demo --force` | Generate a synthetic clip and run the full pipeline |
| `lumen run --video ... --camera-id ... --config ...` | Process one recorded video (blocked for non-synthetic input when `privacy_locked`) |
| `lumen run ... --preset balanced` | Apply a named tuning preset to the base config |
| `lumen stream --source ... --camera-id ...` | Process a bounded live RTSP/HTTP stream or multi-frame source (blocked when `privacy_locked`; native network decoding also requires `LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER=1`) |
| `lumen camera check --video ...` | Report camera quality, global motion, and recommendations (blocked when `privacy_locked`) |
| `lumen bench --video ... --presets fast,balanced,accurate` | Compare presets and write `reports/bench.md` |
| `lumen zones draw --video ... --camera-id ... --out ...` | Draw native-pixel zone polygons (requires `LUMEN_DEVELOPMENT_RECORDED_CALIBRATION=1` in unlocked `local` mode) |
| `lumen validate-config configs/default.yaml` | Validate YAML and print the config hash |
| `lumen validate-config configs/default.yaml --preset balanced` | Validate a base config with a preset |
| `lumen export-schemas` | Write `schemas/*.json` |
| `lumen data export-reviews` | Turn reviewed events into labelled training images (requires `LUMEN_DEVELOPMENT_REVIEW_EXPORT=1` in unlocked `local` mode, `LUMEN_REVIEW_EXPORT_API_KEY` with `reviews:export`, and audit logging) |
| `lumen train-from-reviews` | Train one model from reviews and compare it with the current one (same export gate as `data export-reviews`) |
| `lumen db status` / `lumen db migrate` | Inspect or apply schema migrations (`0001`–`0005`) |
| `lumen serve --host 127.0.0.1 --port 8000` | Start the review API |
| `lumen dashboard --port 8501` | Start the Streamlit review dashboard |
| `lumen eval report --run-dir ...` | Write a Markdown evaluation report |
| `lumen eval reviews --run-id ...` | Show review-based precision |
| `lumen purge --older-than-days 30 --dry-run` | Preview evidence retention |
| `lumen purge-run-artifacts --older-than-days 30` | Preview annotated videos and JSONL exports eligible for deletion |
| `lumen version` | Print the package version |

Run `lumen <command> --help` for every option. `lumen run` accepts `--start-time` for a trusted
wall clock; omit it to keep timestamps null and use video-relative time. `lumen eval report`
accepts COCO detection JSON, MOT `gt.txt`, and Lumen event annotations, and writes explicit
"not evaluated" sections for missing inputs.

## Limitations

- Phase 1 is offline, single-camera, and 2D. It has no activity recognition, 3D reconstruction,
  trajectory prediction, digital twin, or machine/safety integration.
- Events are candidates, not conclusions. Confidence values are detection/rule aggregates, not
  calibrated probabilities.
- Phone detection is limited by phone size, occlusion, and wrist visibility. The rule observes a
  temporally confirmed phone near a wrist, not use. COCO `cell phone` does not cover tablets, and
  hand-ROI mode only searches near visible wrists.
- Absence requires a trusted wall clock and an expected-occupancy window. A video-relative run
  never emits it.
- Inactivity is disabled by default, excludes stationary tasks and allowed waits, and still needs
  review when enabled.
- Track IDs are temporary and per-camera; ID switches can split or merge evidence intervals.
- Head blur reduces identifiability but is not anonymization; detector misses or occlusion can leave
  heads unblurred. Evidence is sensitive workplace data.
- SQLite is the default repository. Schema migrations `0001`–`0005` are managed via `lumen db migrate`
  (historically early Phase 1 had no migration tool). Retention is manual; there is no scheduler and
  no approved retention period (`D5` open).
- Factory collection, raw media access, USB/recorded calibration, exports, and external transfers
  are not currently approved and remain blocked under `privacy_locked` pending `D1`–`D11`.
- Runtime and accuracy depend on hardware, codecs, model files, camera geometry, and thresholds.
- Camera-check blur, brightness, contrast, and motion are heuristic measurements, not calibrated
  quality scores. Stabilization only corrects small global motion and cannot recover motion blur or
  fix an unstable mount by itself.
  Synthetic and fixture results are not field accuracy. A real pilot clip and independent labels
  are still required.
- Ultralytics YOLO is AGPL-3.0; the project has no `LICENSE` file yet. See
  [DECISIONS.md](DECISIONS.md) for the open licensing TODO.

## Privacy and safety

- Alerts are **pending candidates**, never confirmed violations or conclusions. Event names use
  words such as `possible_phone_use` and `inactivity_candidate`, and every candidate requires human
  review.
- No face recognition, no appearance-based cross-camera re-identification, and no audio.
- **Worker identity (historical/development feature vs current containment):** In unlocked local
  development (`configs/final_config.yaml`), registered workers could be identified by a printed tag
  (with names in the database and an erase function; see [Worker identity](docs/WORKER_IDENTITY.md)).
  **Current enforced behavior:** `privacy_locked` and `configs/pilot_candidate.yaml` disable
  `WorkerIdStage` and strip `worker_id` values from tracked detections; `correct_event_worker`
  checks repository writability (`ReadOnlyError`) and event existence/scope (`EventNotFoundError`)
  before rejecting with `StorageError` when `privacy_locked`. Authorized worker-management
  operations (`WorkerRegister`: `add`, `replace_tag`, `set_active`, `erase`) and the Workers page
  (`app_pages/workers.py`) do not check `privacy_locked`, so they remain possible in non-public
  writable deployments, subject to the existing permission (`workers:write`) and storage checks.
  This reflects current code only — it does not approve future worker-tag issuance or cross-camera
  identity while `D1`/`D3` remain open.
- **Head blur (historical/development behavior vs current containment):** Historically, the local
  Windows pilot profile (`configs/final_config.yaml`) left head blur off for live preview, new
  recordings, and evidence, and local uploads offered an opt-in. **Current enforced behavior:**
  `privacy_locked` (`production`/`container` profiles or `LUMEN_ALLOW_HEAD_BLUR_DISABLE=0`) and
  `configs/pilot_candidate.yaml` require effective head blur (odd `kernel >= 3`) on both annotated
  video and evidence clips and fail closed on blur errors. Separately from the pipeline profile,
  application/deployment settings (`Settings.privacy_locked`, `is_public_demo`, `is_raw_upload_path`)
  and route-level authorization govern whether dashboard and API media playback paths serve or
  withhold recorded media; selecting `pilot_candidate.yaml` alone does not disable every playback
  path.
- Movement features are aggregate observations about temporary tracks, never worker scores or
  productivity measures.
- Standing still is not treated as not working. Inactivity is disabled by default in
  `configs/default.yaml` and requires a workstation profile with explicit exceptions.
- No integration with machine control or safety systems.

See [docs/PRIVACY.md](docs/PRIVACY.md) for the data-flow, retention, head-blur, and access
guarantees, and [docs/RULES.md](docs/RULES.md) for rule semantics and workstation profiles.

## Licensing

Ultralytics YOLO detection and pose models are **AGPL-3.0** licensed. Lumen currently has no
`LICENSE` file; choosing a project license and reviewing the AGPL obligations is a TODO before any
distribution. Do not redistribute model weights or combine this code with incompatible terms
without a legal review. See [DECISIONS.md](DECISIONS.md).

## Repository layout

```text
configs/       YAML configuration, zones, workstation profiles
data/          local raw video and labels (gitignored); synthetic demo annotations are committed
models/        local model weights (gitignored)
outputs/       local runs, clips, videos, JSONL (gitignored)
reports/       committed Markdown sample reports; local JSON/HTML reports are gitignored
schemas/       exported JSON Schemas (committed)
src/lumen/     application package
tests/         deterministic, offline, CPU-only tests
docs/          contracts, rules, privacy, annotation guidance, extension guide
```

## Documentation

- [PLAN.md](PLAN.md) - milestone plan and acceptance criteria
- [DECISIONS.md](DECISIONS.md) - architecture decisions and assumptions
- [docs/PROJECT_BLUEPRINT.md](docs/PROJECT_BLUEPRINT.md) - aligned KAI Human Intelligence Engine blueprint, datasets, and DoD status
- [docs/CONTRACTS.md](docs/CONTRACTS.md) - module input/output contracts
- [docs/RULES.md](docs/RULES.md) - event rules, lifecycle, and workstation profiles
- [docs/PRIVACY.md](docs/PRIVACY.md) - privacy, retention, access, and safety limits
- [docs/AUTH.md](docs/AUTH.md) - authentication, RBAC, sessions, API keys, and security audit
- [docs/EXTENDING.md](docs/EXTENDING.md) - adding rules, profiles, and perception backends
- [docs/ANNOTATION_GUIDELINES.md](docs/ANNOTATION_GUIDELINES.md) - evaluation labels and matching
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) - free public demo and container deployment on Render/Fly/Railway
- [docs/DEPLOYMENT_COMPOSE.md](docs/DEPLOYMENT_COMPOSE.md) - single-host Docker Compose deployment
- [docs/LIVE_MONITORING.md](docs/LIVE_MONITORING.md) - live worker setup notes and December 2026 lab trials
- [docs/production/PRODUCTION_READINESS_AUDIT.md](docs/production/PRODUCTION_READINESS_AUDIT.md) - production readiness audit and risk register
- [docs/production/DECISIONS_REQUIRED.md](docs/production/DECISIONS_REQUIRED.md) - open owner decisions (`D1`–`D11`) and privacy release gates
- [reports/eval_report.md](reports/eval_report.md) - committed synthetic evaluation sample

### Offline assembly experiments

The pick-and-place and work-pause commands under `lumen eval` analyze recorded inputs. See
[work-pause replay](docs/ASSEMBLY_WORK_PAUSES.md) and
[pick-and-place annotation](docs/PICK_AND_PLACE_ANNOTATION.md). Assembly observations remain
outside the live safety event contract.
