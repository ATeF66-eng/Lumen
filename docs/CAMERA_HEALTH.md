# Camera health

`lumen.camera.health` measures running cameras: light, sharpness, arrival of pictures, and viewpoint.
`lumen.camera.observer` connects it to the cameras Lumen reads, `lumen.camera.history` keeps the summaries, and
**System Health** shows them. The first part of this page is about the core, the second about
[running cameras](#running-cameras).

## Use the core

```python
from lumen.camera.health import CameraHealthRegistry, FrameTiming

registry = CameraHealthRegistry()
monitor = registry.watch("cam01", "usb", expected_fps=30)      # one per camera and source

monitor.observe(image, FrameTiming(captured_at=at, aligned=True))  # for every picture
registry.tick()                                                # about once a second, also in silence

for health in registry.snapshots(camera_scope=context.camera_scope):
    if health.geometry.warning:
        print(health.camera_id, health.geometry.reason, health.geometry.trusted_until)
```

`snapshots` needs the camera scope of the signed-in person. Check the permission before calling it. Do not
connect the visitor camera: its pictures belong to people who are not part of the site.

`tests/fixtures/camera_health_snapshot.json` holds three snapshots for other modules: healthy, moved, and lost.
The contract is `CameraHealthSnapshot`, version `1.0`. It is not in `lumen.schemas` or `schemas/` yet.

## What the caller must know

- **`source_id` is a label.** Addresses are refused, because they can contain passwords.
- **`sequence` must come from the camera or driver.** The counter of `LatestFrameBuffer` does not count, because it
  cannot notice pictures that never arrived. The Windows camera has no such counter, and its `fps` filter repeats
  pictures, so missing pictures stay "unavailable" there.
- **`aligned=True` only for the monitor's own clock** (`time.monotonic`). Otherwise there is no delay, only a reason.
- Call `unwatch` when a camera is stopped on purpose. Otherwise it is reported as lost.

## Findings

A finding starts only after it lasted, and ends only after it was gone for a while.

| Condition | Starts | Ends | Severity |
|---|---|---|---|
| `stream_lost` | no picture for 5 s | pictures for 3 s | critical |
| `low_rate` | below 50% of the expected rate for 5 s | above 70% for 5 s | notice |
| `dark` | brightness below 50 for 5 s | above 60 for 5 s | warning |
| `overexposed` | brightness above 205 for 5 s | below 195 for 5 s | warning |
| `soft` | less than half the detail of the reference, and below 100 | 20% above the limit for 5 s | notice |
| `suspected_obstruction` | 35% of the view lost its detail for 5 s | below 20% for 5 s | warning |
| `possible_freeze` | identical pictures for 10 s | the next different picture | warning |
| `shaking` | the view keeps moving for 3 s | still for 5 s | notice |
| `view_changed` | settled more than 1% of the width away for 10 s | back within 0.5% for 5 s | warning |

Unclear cases are `unknown`, with a reason:

- In the dark or in glare, nobody can judge sharpness or obstruction.
- Detail lost everywhere can be fog, focus, or a covered lens, so only `soft` is reported.
- Identical pictures that the camera keeps counting can be a still scene.
- A low rate needs an expected rate.

## Viewpoint

After 10 seconds of a still, clear view, one small gray picture stays in memory as the reference (`session`). Later
pictures are compared with it, not with the picture before. A shift counts only when moving the reference by it
reproduces the picture.

- `steady`, `unsteady` (for now or shaking), `moved`, `unverified` (cannot be compared), `no_reference`, or
  `not_applicable` for cameras that are meant to move.
- `trusted_from` and `trusted_until` are the last stretch in which the view was proven to match.
- A new position is never accepted automatically, also not after a reconnect. `set_reference` is the only way, and
  its caller decides who may approve.
- A `session` reference proves only that the camera did not move **since watching began**. It says nothing about
  zones drawn earlier. Approving a reference together with its zones is a later task.

All of this is advice. It never hides, delays, or changes a safety event. `lumen camera check` and the motion check
of recorded runs (D-039) are unchanged. `lumen.camera.quality` repeats the formulas and limits of the camera check,
and a test compares the results of both.

## Cost and memory

Measured on 2026-12-26 on the reference laptop with synthetic pictures, one measurement per second:

| Picture | Time per measurement, median / 95% | Processor time per measurement |
|---|---|---|
| 960×540 | 16 / 17 ms | 34 ms |
| 1280×720 | 19 / 20 ms | 27 ms |
| 1920×1080 | 29 / 31 ms | 117 ms |
| 3840×2160 | 32 / 33 ms | 98 ms |

Processor time covers all cores and is coarse on Windows. Pictures in between are only counted, in about 1 µs. One
camera keeps about 290 KB.

**Slow devices.** Measuring stays below 5% of the calling thread's time, so it happens less often where it takes longer: every
4 seconds at 0.2 s, every 20 seconds at 1 s. The usual time of the last five measurements decides. A single slow one, such as
the very first, changes nothing.

- **Darkness and glare** are found after 8 to 9 seconds on every device. Between two measurements the light is still looked at
  once a second, from every eighth pixel, which takes about 0.1 ms.
- **Everything else** needs its number of measurements. In a simulation, a moved view was reported after 16 seconds at 0.02 s
  for one measurement, 24 at 0.2 s, 40 at 0.6 s, and 80 at 1 s.
- Findings become unknown after 15 seconds without a measurement, or after three pauses if this device needs longer ones.

## Tried on recordings

Six fixed cameras, public recordings of 3 to 8 seconds played back and forth for 75 seconds: no finding on the
originals, and all six moves were reported 16 seconds after the picture was shifted by 43 to 97 pixels. The measured
distance was within 0.5 pixels. The shifts were made by cutting the picture, so a real push, which also turns the
camera, still needs a test on site. The limits are starting values, not values proven for a factory.

## Running cameras

| Source | Connected in | Known limits |
|---|---|---|
| Windows USB camera | `dashboard/usb_camera.py` | no camera counter, so missing pictures are unavailable |
| Linux camera worker (V4L2) | `live_worker.py` | the rate is judged only when `camera.fps` is set |
| Network stream (`lumen run` with an address) | `ingestion/stream.py` | pictures are read as fast as they are analyzed, so the rate is not judged |

The observer reads the buffer that detection already uses. It opens no camera and runs no model. Two threads of
its own measure and write, and any error is logged and stays there. Files, uploads, camera tests in Draw Zones, and
visitor cameras are not watched.

**Settings:** `LUMEN_CAMERA_HEALTH_MONITORING` (default on), `LUMEN_CAMERA_HEALTH_PANEL` (default on; hides only the
panel), and `LUMEN_CAMERA_HEALTH_RETENTION_DAYS` (default 30). They need a restart.

**Storage:** `<output>/camera-health/health.db`, a SQLite file apart from the main database. It holds states, changes,
watched stretches, and one median per minute. There are no pictures, detections, or stream addresses. Old rows are
deleted when a camera starts and once an hour. *Clear Database* and `lumen purge` do not touch the file. It can be
deleted while no camera runs.

**A worker on another computer** answers `GET /camera-health?hours=24` with the same token as its video. The
dashboard asks for the last 24 hours only.

### Read it from another module

```python
from lumen.dashboard.camera_health import authorized_health_reader

reader = authorized_health_reader(context)          # from a freshly checked account, for every request
for item in reader.intervals(since, until, kind="camera"):
    print(item.camera_id, item.state, item.seconds)  # "arriving" or "not_arriving"
for warning in reader.geometry_warnings():
    print(warning.camera_id, warning.status, warning.trusted_until, warning.live)
```

- `current()`: newest state of each camera. Only `is_live` describes the present.
- `intervals()`: `camera`, `analysis` (AI results), and `geometry`, cut to the asked time.
- `transitions()`: every change, not joined. `samples()`: one measurement over time.
- The reader refuses Guests and the public demo, and holds only the cameras of the account.

**What the words mean**

- *Not watched any more*: no value for 20 seconds without a stop by a person. The camera may work or not.
- *Stopped by a person*: somebody ended live detection.
- Time without a `camera` interval was not watched. Never count it as working or as broken.
- Lumen has no timetable of planned pauses. A report must not call a stop "planned".

### Turn off or remove

Set `LUMEN_CAMERA_HEALTH_MONITORING=false` and restart. To remove the code, revert the change and delete
`<output>/camera-health/`. The main database has no migration for this.
