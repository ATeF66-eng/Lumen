# Camera health core

`lumen.camera.health` watches running cameras: light, sharpness, arrival of pictures, and viewpoint. It is a
library only. No page, alert, report, run, or live camera uses it yet, and nothing is stored.

## Use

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
camera keeps about 290 KB. If measuring becomes slow, it happens less often and stays below 5% of the calling
thread's time.

## Tried on recordings

Six fixed cameras, public recordings of 3 to 8 seconds played back and forth for 75 seconds: no finding on the
originals, and all six moves were reported 16 seconds after the picture was shifted by 43 to 97 pixels. The measured
distance was within 0.5 pixels. The shifts were made by cutting the picture, so a real push, which also turns the
camera, still needs a test on site. The limits are starting values, not values proven for a factory.

## Remove

Nothing uses the module. Delete `health.py`, `viewpoint.py`, `quality.py`, their test, and the fixture.
