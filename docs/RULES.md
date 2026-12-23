# Lumen rules

Lumen produces **candidate events**, not conclusions. A rule observes one processed frame and
reports `Observation` records. The shared event engine owns debounce, hysteresis, cooldown,
merging, event export, and review state. A rule never decides intent, identity, productivity, or
whether a worker is doing their job.

This document describes the four Phase 1 rules and the workstation context they use. For the
public record shapes, see [CONTRACTS.md](CONTRACTS.md). For evaluation labels, see
[ANNOTATION_GUIDELINES.md](ANNOTATION_GUIDELINES.md).

## 1. Shared lifecycle

All rules use the same lifecycle policy:

- **Debounce** — an event opens only after the observation is present for
  `debounce_frames` consecutive processed frames.
- **Hysteresis** — an open event closes only after the observation is absent for
  `hysteresis_frames` consecutive processed frames. A short detection gap does not split the event.
- **Cooldown** — after an event closes, the same event key cannot open again until `cooldown_s`
  video seconds have elapsed.
- **Merge** — observations with the same event key extend the open event instead of creating a new
  one. The key is `(rule_id, camera_id, track_id, zone_id/workstation_id)` as applicable.
- **Open at end** — an event still active when the video ends is exported with
  `event_status: open_at_end`, not silently closed as if the condition ended.

Event start is the first active frame of the debounce streak, not the frame where the event opened.
Event end is the last active frame. Confidence is the mean of per-frame observation confidences
when the rule provides them; absence and inactivity always use `confidence: null` with
`confidence_basis: not_applicable`.

Rules are built by `lumen.events.factory.build_rules`. A rule whose prerequisites are absent is
omitted, so a run does not create empty evidence directories for it:

- `zone_entry` requires zones with `emit_entry: true`.
- `restricted_zone_entry` requires at least one enabled zone with `kind: restricted`.
- `possible_phone_use` requires pose keypoints and at least one configured phone class.
- `unexpected_absence` requires zones plus a workstation profile with `expected_occupancy`.
- `inactivity_candidate` requires zones, an eligible workstation profile, and pose unless
  `require_pose: false`.

## 2. Configuration

All four rules live under `events` in the run YAML:

```yaml
events:
  zone_entry:
    enabled: true
    debounce_frames: 3
    hysteresis_frames: 3
    cooldown_s: 10.0
  restricted_zone_entry:
    enabled: true
    debounce_frames: 2
    hysteresis_frames: 2
    cooldown_s: 10.0
  possible_phone_use:
    enabled: true
    persistence_s: 3.0
    wrist_distance_person_heights: 0.35
    min_wrist_visibility: 0.5
    cooldown_s: 30.0
  unexpected_absence:
    enabled: true
    threshold_s: 30.0
  inactivity_candidate:
    enabled: false
    threshold_s: 60.0
    movement_threshold: 0.01
    cooldown_s: 60.0
    require_pose: true
```

Unknown keys are rejected. Durations are in seconds; frame counts refer to processed frames at the
effective FPS, not source frames.

Phone detection has its own perception block. It is unrelated to the event timing settings above:

```yaml
perception:
  phone_detection:
    mode: full_frame           # full_frame | tiled | hand_roi | auto
    class_names: ["cell phone", "phone"]
    tile_size: 640
    overlap: 0.2
    every_n_frames: 1
    roi_factor: 0.35
    hand_roi_confidence: 0.20
    confirmation_hits: 3
    confirmation_window: 5
    owner_memory_frames: 30
    min_phone_height_ratio: 0.02
    max_phone_height_ratio: 0.40
    nms_iou: 0.5
```

At least one `class_names` entry must also appear in `perception.detector.classes` when a
phone-only mode is selected. `hand_roi` requires `perception.pose.enabled: true`; `auto` chooses it
only when pose is enabled.

## 3. `zone_entry`

**Observes:** a tracked person whose bbox bottom-center foot point is inside an enabled zone with
`emit_entry: true`.

- Scope: one event per temporary track and zone.
- Confidence: mean person-detection confidence, basis
  `mean_person_detection_confidence`.
- Evidence: the event carries the zone id/name/kind and a person bbox.
- Defaults: 3-frame debounce, 3-frame hysteresis, 10 s cooldown.

Use it for entry into a station or walkway. It is informational: being in a zone is not a
violation. Perspective, occlusion, and foot-point ambiguity can still produce a candidate. Draw
zones in native pixels on the actual camera view; never rescale a zone silently.

## 3a. `restricted_zone_entry`

**Observes:** a tracked person whose bbox bottom-center foot point is inside an enabled zone with
`kind: restricted` (even if `emit_entry: false`). When `restricted_zone_entry.enabled` is `true`,
`zone_entry` automatically omits `kind: restricted` zones so entry produces a single event.

- Scope: one event per temporary track and restricted zone.
- Confidence: mean person-detection confidence, basis
  `mean_person_detection_confidence`.
- Defaults: 2-frame debounce, 2-frame hysteresis, 10 s cooldown.
- Visual overlay: idle restricted polygons draw in amber and occupied ones in red with a
  `[RESTRICTED]` suffix.

Like all Lumen rules, this produces a reviewable candidate only and never triggers automated
machine control or safety interlocks.

## 4. `possible_phone_use`

**Observes:** a tracked person with a visible wrist and a temporally confirmed phone detection
whose center is in the person's upper-body band and whose shortest distance to a visible wrist or
elbow is at most `wrist_distance_person_heights` times the person height. The confirmation must
belong to the same person track; elbows are additional distance anchors.

- Scope: one event per temporary person track.
- Confidence: mean of the per-frame minimum of person and phone detection confidence, basis
  `mean_min_person_phone_detection_confidence`.
- Persistence: the condition must last `persistence_s`; the rule converts that to a frame streak.
- Defaults: 3.0 s persistence, 0.35 person heights, 0.5 wrist visibility, 30 s cooldown,
  `gap_tolerance_s: 1.0`, upper-body band `0.15`–`0.75`.
- Gaps: misses up to `gap_tolerance_s` neither restart the persistence timer nor close an open event.
  Missed frames do not count toward persistence. An explicit `debounce_gap_frames` or
  `hysteresis_frames` overrides the time-based value.
- Prerequisites: pose keypoints and a phone class in the detector configuration.

A phone is confirmed only when the same person track and wrist side produced a plausible phone in at
least N of the last M processed phone frames (`phone_detection.confirmation_hits` /
`confirmation_window`, default 3 of 5). Confirmation is keyed by temporary track and wrist side;
losing the track or wrist resets it. Raw phone boxes keep their class, bbox, and confidence; the
confirmation is additional metadata. The rule ignores unconfirmed phones.

When several people are within reach of one phone, the first owner is the person with the nearest
wrist. The phone then stays with that person while it is within 0.15 person heights of their wrist
(about a hand's length). Someone else takes over only when they are nearer and the phone has left the
owner's hand for `confirmation_window` consecutive sightings. An undetected phone keeps its owner for `owner_memory_frames` processed phone frames; `0` turns this off.

The phone pass is selected by `perception.phone_detection.mode`:

| Mode | Behavior |
| --- | --- |
| `full_frame` | Existing detector path; confirmation only. Conservative default. |
| `tiled` | Overlapping phone-only tiles, native mapping, cross-tile NMS, `every_n_frames`. |
| `hand_roi` | In-memory wrist crops of `roi_factor * person height` (merged when overlapping), phone-only pass. |
| `person_upper` | In-memory upper-body crops (`upper_body_height_fraction` torso + padded arms), phone-only pass. |
| `auto` | `hand_roi` when pose is enabled, otherwise `tiled`. |

Phone-only passes run after tracking and, for hand ROI, after pose association. `every_n_frames`
applies only to those passes. Hand/ROI crops are never written to disk. When pose is unavailable
there is no wrist key, so phones stay unconfirmed and cannot produce this event.

The phone height must be between `min_phone_height_ratio` and `max_phone_height_ratio` of the
associated person's bbox height. The event params record the mode, hits/window, confirmation wrist,
phone height and height/person ratio, distance, anchor keypoint, phone bbox, and confidence so a
reviewer can judge the evidence. COCO `cell phone` does not cover tablets; custom weights may expose
a `phone` class, either through `detector.classes` + `phone_detection.class_names` or via a
dedicated `phone_detection.model`.

The name is deliberately cautious. The rule does **not** decide that a person is using a phone,
is distracted, or is unproductive. A phone on a table, in a pocket, or too small to detect is not
a candidate. Arm posture alone is not enough.

## 5. `unexpected_absence`

**Observes:** a workstation profile with `expected_occupancy` that has no person foot point inside
its zones during an active occupancy window, continuously for `threshold_s`.

- Scope: one event per workstation.
- Confidence: `null`, basis `not_applicable`.
- Default threshold: 30.0 s.
- Prerequisites: a trusted wall clock (`cli`, `container_metadata`, or `synthetic` timestamp
  source) and a workstation profile with at least one enabled zone.
- Cooldown: none; the rule opens a new candidate after the previous one closes if the station is
  still empty.

A video-relative run never emits this event. Do not infer absence from a missing detection alone:
the rule requires an active expected-occupancy window and an empty station. Normal breaks, shift
changes, and unstaffed stations outside their window are not candidates. If a long debounce starts
the evidence clip after the event start, the clip notes record the actual clip range; the event
keeps its true start.

## 6. `inactivity_candidate`

**Observes:** a tracked person who stays inside an eligible workstation zone for at least
`threshold_s`, whose normalized centroid speed stays below `movement_threshold`, and whose pose is
visible in at least half the window when `require_pose` is true.

- Scope: one event per temporary track and workstation.
- Confidence: `null`, basis `not_applicable`.
- Defaults: disabled, 60.0 s threshold, 0.01 person-heights/s, 60 s cooldown, pose required.
- Exclusions: the profile must not set `stationary_task: true` or `allowed_wait: true`, and must not
  disable the rule through `rule_overrides`. When `context.machine_telemetry_file` reports a
  timestamped wait state (`waiting`, `idle`, `maintenance`, `fault`, `off`) for that workstation, the
  window resets and inactivity is suppressed until telemetry returns to `running`.
- Reset: a detection gap longer than 1.5 frame intervals or leaving the station restarts the
  window.

Standing still is not evidence of not working. This rule is off by default and is intended only for
stations whose profile explicitly says that low movement is meaningful. Even then, the output is a
candidate for review, never a productivity measure.

## 7. `possible_missing_ppe`

**Observes:** a tracked person whose in-memory person-crop PPE detections indicate a missing
required `helmet` or `vest` continuously for `persistence_s`.

- Scope: one event per temporary person track.
- Confidence: mean confidence of detected negative PPE items (`mean_negative_ppe_confidence`), or
  person detection confidence when `require_explicit_negative: false` and no negative item box is
  present.
- Defaults: disabled, `required_items: ["helmet", "vest"]`, `require_explicit_negative: true`,
  `min_confidence: 0.35`, `persistence_s: 2.0`, `debounce_gap_frames: 2`, `hysteresis_frames: 3`,
  `cooldown_s: 30.0`, `zones_only: false`.
- Prerequisites: `perception.ppe.enabled: true` (and an enabled zones file when `zones_only: true`).

With `require_explicit_negative: true`, the rule requires an explicit `no_helmet` or `no_vest`
detection rather than flagging an occluded worker whose head or torso is hidden. This event is a
reviewable candidate only and never triggers automated enforcement or safety interlocks.

## 8. Workstation profiles

A workstation profile supplies task context for absence and inactivity:

```yaml
schema_version: "1.0"
id: station_1
name: "Assembly station 1"
camera_id: cam01
zone_ids: ["assembly_station"]
expected_occupancy:
  - days: ["mon", "tue", "wed", "thu", "fri"]
    start_time: "08:00"
    end_time: "17:00"
    timezone: "UTC"
stationary_task: false
allowed_wait: false
rule_overrides: {}
notes: "Replace the window with the site's actual shift."
```

- `id` must be unique across workstation files.
- `zone_ids` must reference zones in the camera's zones file. Profiles with no enabled zone are
  ignored by the factory.
- `expected_occupancy` windows use lowercase day names, `HH:MM` times, and an IANA timezone.
  Windows cannot cross midnight in Phase 1; split a night shift into two windows.
- `stationary_task: true` excludes the profile from `inactivity_candidate`.
- `allowed_wait: true` excludes the profile from `inactivity_candidate`.
- `rule_overrides` can disable a rule for this profile, for example
  `{inactivity_candidate: {enabled: false}}`. Unknown rule ids are rejected.

Reference workstation files from the run config:

```yaml
context:
  zones_file: zones/cam01.yaml
  workstation_files: ["workstations/cam01.yaml"]
```

A profile is not a performance target or a worker score. It describes the station's expected
occupancy and whether stillness is allowed.

## 9. Adding a rule

1. Add a config model in `src/lumen/config.py` with explicit defaults and validation.
2. Implement the `Rule` Protocol in `src/lumen/events/rules/`: set `rule_id` and `rule_version`,
   and return `Observation` records from `observe(frame_result)`.
3. Reuse `LifecyclePolicy` for debounce, hysteresis, and cooldown; do not implement a second
   lifecycle in the rule.
4. Add the rule to `build_rules` only when its run-level prerequisites exist.
5. Add the event type to `EventType` only if it is a new public candidate type; otherwise reuse an
   existing type and a distinct `rule_id`.
6. Add unit tests for observations, lifecycle behavior, prerequisite omission, and false-positive
   guards.
7. Add evaluation labels and matching behavior if the event has a time interval.
8. Update `docs/CONTRACTS.md`, `docs/ANNOTATION_GUIDELINES.md`, and the schema export if public
   records change.

Rules must be observation-only and must not depend on who the worker is. If a proposed rule needs
identity, face recognition, audio, cross-camera re-identification, worker scores, or machine/safety integration, it is out of scope
for Phase 1.

## 10. Evaluation and tuning

Event evaluation matches labeled intervals by temporal IoU and optional zone/workstation scope.
Thresholds in this document are untuned starting points; changing them changes which candidates
are produced. Record the config hash and run id with any comparison. A synthetic or demo run is
not evidence of field accuracy. See [ANNOTATION_GUIDELINES.md](ANNOTATION_GUIDELINES.md) and
`reports/eval_report.md`.
