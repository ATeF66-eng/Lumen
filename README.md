# Lumen - KAI Human Intelligence Engine, Phase 1

**Illuminating the shop floor: human-aware industrial perception with reviewable evidence.**

Lumen is an offline prototype that processes recorded video from industrial workplaces and
produces **reviewable candidate events** with short evidence clips. It detects people, keeps
temporary per-camera track IDs, applies configurable zones and workstation profiles, and lets a
manager confirm, dismiss, or mark an event as uncertain.

Lumen does not identify people, score workers, infer intent, or connect to machine or safety
systems. Track IDs are temporary and exist only inside one camera run.

## Status

Phase 1 is under construction. See [PLAN.md](PLAN.md) for milestones and acceptance criteria,
and [DECISIONS.md](DECISIONS.md) for the decisions log.

- [x] M0 - Setup
- [x] M1 - Schemas, ingestion, CLI skeleton
- [x] M2 - Detection and tracking
- [x] M3 - Zones, events, evidence, demo
- [ ] M4 - API and storage
- [ ] M5 - Dashboard
- [ ] M6 - Pose and movement cues
- [ ] M7 - Phone, absence, inactivity rules
- [ ] M8 - Evaluation
- [ ] M9 - Polish, CI, documentation

## Quickstart

Local setup uses Python 3.11 or 3.12. The default Python 3.14 is not supported by the current ML
stack.

```powershell
uv venv --python 3.11
uv pip install -e ".[dev]"
.venv\Scripts\pytest.exe
.venv\Scripts\ruff.exe check .
```

### Current M3 usage

M3 adds static zones, the `zone_entry` event rule, evidence clips, and a fully offline demo. It
still reads video, samples it at the configured target FPS, runs a YOLO person/cell-phone detector
and ByteTrack, writes schema-valid frame and detection records, renders an annotated H.264 video,
and records a run manifest.

Try the demo first. It needs no weights, network, GPU, or real footage:

```powershell
lumen demo --output-dir outputs/demo --force
```

The demo generates a synthetic 640x360 video, runs the real pipeline with fake perception
backends, and prints the output paths. It produces one reviewable `zone_entry` candidate for a
worker who enters the assembly station, a phone detection near the worker (phone events arrive in
M7), and an empty station afterward (absence events arrive in M7). Evidence clips and keyframes
are written with head blur applied.

Run a real recording with zones:

```powershell
lumen validate-config configs/default.yaml
lumen export-schemas

# Optional wall-clock anchor; omit it to keep timestamp=null and use video-relative time.
lumen run `
  --video data/raw/pilot.mp4 `
  --camera-id cam01 `
  --config configs/default.yaml `
  --start-time 2026-01-01T08:00:00Z
```

Zones are camera-specific native-pixel polygons. Draw them on the first video frame and save a
YAML file, then reference it from the run config:

```powershell
lumen zones draw --video data/raw/pilot.mp4 --camera-id cam01 --out configs/zones/cam01.yaml
```

```yaml
context:
  zones_file: zones/cam01.yaml
  workstation_files: ["workstations/cam01.yaml"]
```

See `configs/zones/example_cam01.yaml` and `configs/workstations/example_cam01.yaml` for the file
format. Editing a polygon changes which `zone_entry` events are produced; the model is unchanged.
Zones are validated against the camera resolution, and a mismatch is an error rather than a silent
scale.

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
frames.jsonl      one FrameResult per processed frame, with detections embedded
detections.jsonl  one flat DetectionRecord per detection with frame/timestamp context
events.jsonl      candidate events with lifecycle, rule params, confidence, and evidence refs
annotated.mp4     H.264 boxes, track IDs, confidence, and time (head blur on by default)
clips/            one H.264 evidence clip per event (pre-roll + event + post-roll)
keyframes/        first, peak-confidence, and last active frame per event
manifest.json     git commit/dirty, config hash, models, FPS, start/end, device, timestamp source
```

The annotated video is encoded at the effective processing FPS, so a 30-second clip sampled at
5 FPS plays for 30 seconds with 150 frames. Evidence clips use the same effective FPS and include
the configured pre-roll and post-roll. YOLO weights are downloaded on the first real run; the fake
path, the demo, and the test suite never download weights. Real videos stay in `data/raw/` and
outputs stay in `outputs/`; both are gitignored.

Once M5 lands, `lumen dashboard` will read these runs. Until then, review `events.jsonl` and open
the clips/keyframes directly.

## Privacy and safety

- Alerts are candidates, never conclusions. Event names use words such as
  `possible_phone_use` and `inactivity_candidate`.
- No face recognition, no cross-camera re-identification, no audio, and no identity storage.
- Head blur is on by default for rendered video and evidence clips.
- Standing still is not treated as not working. Inactivity is disabled by default and requires a
  workstation profile with explicit exceptions.
- No integration with machine control or safety systems.

See [docs/PRIVACY.md](docs/PRIVACY.md) and [docs/RULES.md](docs/RULES.md) when they land.

## Licensing

Ultralytics YOLO is **AGPL-3.0** licensed. Lumen currently has no `LICENSE` file; choosing a
project license and reviewing the AGPL obligations is a TODO before any distribution. Do not
redistribute model weights or combine this code with incompatible terms without a legal review.
See [DECISIONS.md](DECISIONS.md).

## Repository layout

```text
configs/       YAML configuration, zones, workstation profiles
data/          local raw video and labels (gitignored)
models/        local model weights (gitignored)
outputs/       local runs, clips, videos, JSONL (gitignored)
schemas/       exported JSON Schemas (committed)
src/lumen/     application package
tests/         deterministic, offline, CPU-only tests
docs/          contracts, rules, privacy, annotation guidance
```

## Documentation

- [PLAN.md](PLAN.md) - milestone plan and acceptance criteria
- [DECISIONS.md](DECISIONS.md) - architecture decisions and assumptions
- [docs/CONTRACTS.md](docs/CONTRACTS.md) - module input/output contracts
