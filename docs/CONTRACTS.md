# Lumen Contracts

This document defines the boundaries between modules. If a change affects one of these contracts,
update the schemas, this document, and the tests together.

## 1. Schema version and provenance

Phase 1 emits `schema_version: "1.5"` records. Readers accept `"1.0"` through `"1.5"`; the bumps
are additive. Public contracts live in `src/lumen/schemas.py` and are exported
to `schemas/*.json` by `lumen export-schemas`. The `1.1` additions are camera motion fields on
`CameraMetadata` and the optional `camera_motion` statistics object on `RunManifest`. The `1.2`
addition is the optional `phone_confirmation` object on `Detection` and `DetectionRecord`; the raw
class name, bbox, and confidence are unchanged. The `1.3` addition is the optional `stitched_from`
id on `Detection` and `DetectionRecord`; it records a motion-only tracklet merge and is never an
appearance embedding. The `1.4` additions are the optional `worker_id` on `Detection` and
`DetectionRecord` and the optional `worker` object on `Event`; both come only from printed tags, and
`null` means unknown. `phone_confirmation.contested` marks a phone somebody else may be holding. The `1.5` additions are
`evidence.training_frames` and the optional `dismissal_reason` on `Event`. Current readers accept manifests written before these additions. Older
strict readers reject fields they do not recognize. The optional `rule_coverage` object on
`RunManifest` has its own schema version, independent of the outer manifest version.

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
  `scale_x`/`scale_y` as inference/native ratios. Detectors return boxes in the pixel space of the
  frame they receive; the pipeline divides by those ratios, clamps to the native frame, and drops
  degenerate boxes before tracking. Stored coordinates are always native.
- Class confidence: `perception.detector.person_confidence` and `phone_confidence` override
  `detector.confidence` for those classes. Comparisons are inclusive. The YOLO backend runs at the
  lowest configured class threshold and the pipeline applies the exact per-class threshold after
  native mapping and before tracking.
- Person plausibility filters: `min_box_height_px`, `min_box_area_ratio`, `min_aspect_ratio`, and
  `max_aspect_ratio` are opt-in and default to `0.0` (disabled). Aspect ratio is bbox width divided
  by bbox height. `ignore_regions` are native-pixel polygons; a person is dropped when its foot
  point lies inside one, including the boundary. The filters run after native mapping and before
  tracking, affect only `person`, and never change other classes.
- Double boxes: `perception.detector.merge_nested_persons` is opt-in. Before tracking, it keeps the
  larger of two person boxes that start at the same head, are about equally wide, and are nested.
- Person check: `perception.person_check` is opt-in. After pose association, a new track is withheld
  from storage, annotation, phone, PPE, and event processing until pose or an independent detector
  supports it. Partly hidden or very distant real people can be withheld. Confirmation lasts for the
  life of the track, and crops are memory-only. Confirmed people then get consecutive `track_id`
  values from 1 in order of appearance, used in every artifact and event of the run.
- Detector edge filter: `perception.detector.edge_min_confidence` is opt-in (default `null`). When
  set, person boxes that touch or lie within `edge_margin_px` native pixels of a border are dropped
  below the threshold. The filter runs after native mapping and before tracking, and non-person
  detections are unaffected.
- Phone-only passes: `perception.phone_detection.mode` selects `full_frame` (default), `tiled`,
  `hand_roi`, or `auto`. Tiled and hand-ROI crops are taken from the native frame after
  preprocessing/stabilization, so their boxes are mapped back into the same native reference space
  as every other detection. Crop-local boxes are translated by the crop origin and clipped to the
  crop; stored coordinates are always native. Crops exist only in memory and are never written.
- Temporal confirmation: a raw phone detection is confirmed when the same temporary person track and
  wrist side had a plausible phone in at least `confirmation_hits` of the last
  `confirmation_window` processed phone frames. Confirmation is metadata on `Detection` and
  `DetectionRecord`; the raw class, bbox, and confidence are not relabeled. When pose is unavailable,
  no wrist key exists, so phones remain raw and unconfirmed.
- Pose verification: `perception.pose.verify_low_confidence` is opt-in (default `false`). When
  enabled, a person strictly below `verify_below_conf` is kept only if its matched pose has at least
  `min_visible_keypoints` with visibility at least `min_keypoint_visibility`. Unverified persons and
  their keypoints are dropped after pose association and before frame/detection output, annotation,
  features, and events. This may drop partly occluded real people; it is a precision aid, not proof
  that a detection is false or that a person is absent.
- Foot point for zone containment and ignore regions: `((x1 + x2) / 2, y2)`.
- Preprocessing: source dimensions never change. With `preprocess.stabilize` enabled, each frame is
  warped into the first accepted frame's native reference space before it is resized for inference.
  Detections, keypoints, zones, annotated video, and evidence therefore share that reference space.
  Stabilization is an alignment, not a rescale: zones drawn on the first frame remain valid.
- Camera motion: estimated between consecutive processed frames in source/native pixels before
  preprocessing. `camera.motion_threshold_px` is per sampled frame. Motion never changes detection
  coordinates or suppresses events.

A camera/zone resolution mismatch is a configuration error. Do not scale zones silently.

## 4. Modules

### `lumen.schemas`

Input: Python values from modules. Output: validated Pydantic v2 models and JSON Schemas.

Public models: `Detection`, `PhoneConfirmation`, `DetectionRecord`, `Keypoints`, `FrameResult`,
`MovementFeatures`, `Event`, `Zone`, `ZonesFile`, `WorkstationProfile`, `RunManifest`,
`CameraMetadata`, `CameraMotionStats`, `ModelInfo`, `EventEvidence`, `AuditEntry`.

Invariants include: finite bboxes with positive area, confidence in `[0, 1]`, COCO-17 keypoint
order, consistent timestamps, event end >= start, review timestamps for reviewed events, and
run-relative evidence paths without `..`.

### `lumen.config`

Input: a YAML path, optional environment variables (`LUMEN_*`). Output: `LoadedConfig` containing
an `AppConfig`, resolved zone/workstation files, and a deterministic SHA-256 `config_hash`.

Unknown YAML keys are rejected. Referenced files are resolved relative to the config file, then
the current working directory. Cross-file checks: camera ids match, zone/workstation resolutions
match the camera, workstation zone ids exist, and workstation ids are unique.

Named presets in `configs/presets/*.yaml` are partial tuning overlays, not standalone run
configurations. `load_config(path, preset=...)` applies only explicitly set preset fields to the
validated base config, validates the merged result again, recomputes the content hash, and supplies
the effective YAML as `LoadedConfig.config_text` for the run snapshot. Presets can change ingestion
sampling and detector/tracker/pose/phone-detection tuning settings; they cannot change the camera,
context files, rules, evidence policy, output policy, or logging.

`events.required_rules` is an opt-in list and defaults to `[]`. For example:

```yaml
events:
  required_rules:
    - restricted_zone_entry
    - possible_missing_ppe
  possible_missing_ppe:
    enabled: true
```

Supported IDs are `zone_entry`, `restricted_zone_entry`, `possible_phone_use`,
`unexpected_absence`, `inactivity_candidate`, and `possible_missing_ppe`. Validation rejects
duplicates, unknown IDs, and required rules whose event configuration has `enabled: false`,
including rules that default to disabled. Enabled rules outside the list are optional. The field
does not change rule switches or resolve runtime prerequisites such as zone availability or a
PPE backend. Presets preserve the list, and effective configuration overrides validate it again.
Effective YAML and the configuration hash include the list when it contains rule IDs. Omitted
and explicitly empty lists produce the same YAML snapshot and hash as before this addition.

`camera.expected_static` and `camera.motion_threshold_px` control the one-warning motion check.
`preprocess` is a sibling block with every step off by default; it is not part of a preset overlay.

Environment settings (`lumen.config.Settings`): `DATABASE_URL` (fallback for
`LUMEN_DATABASE_URL`), `LUMEN_API_KEY`, `LUMEN_OUTPUT_DIR`, `LUMEN_HOST`, `LUMEN_PORT`,
`LUMEN_DASHBOARD_PORT`, `LUMEN_LOG_LEVEL`, `LUMEN_LOG_FORMAT`. No secret is committed.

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

### `lumen.camera`

Input: a video or decoded frame pair, plus optional `preprocess` settings. Output:
`CameraCheckResult` for `lumen camera check`, per-frame `MotionEstimate` values, aggregate
`MotionSummary`/`CameraMotionStats`, and optionally a preprocessed native frame.

`check_video` samples at a requested FPS (capped by the source), reports Laplacian-variance blur,
mean brightness, contrast, and global motion in native pixels, then returns a `static`/`moving`
verdict and conservative recommendations. `MotionMonitor` keeps only the previous grayscale frame.
Feature tracking uses sparse corners plus a RANSAC partial-affine fit; phase correlation is the
fallback. `Preprocessor` is off by default; enabled steps run in a fixed order (deinterlace,
denoise, CLAHE, sharpen, stabilize) so tests are deterministic. The stabilizer never changes frame
size and only accepts plausible transforms.

### `lumen.pipeline.writers`

Input: Pydantic records or dictionaries. Output: UTF-8 JSONL with LF newlines, or indented JSON.

### `lumen.pipeline.manifest`

Input: run identity, loaded config, video metadata, timestamp anchor, outputs, counts, status, and
optional camera-motion statistics. Output: `RunManifest` with git commit, `git_dirty`, config hash,
model identities, FPS, start/end, device, seed, Python/platform, output paths, and
`camera_motion`.

Model versions are `null` until a backend reports them. A YOLO checkpoint reports
`sha256:<12 hex>` of the local weight file as its content identity; ByteTrack and BoT-SORT have no
weight version and report `null`. A pose model appears only when `perception.pose.enabled` is true,
so the manifest never claims output that was not produced.

Manifest counts are run summaries: `frames` and `detections` are totals, `tracked_persons` counts
distinct temporary person track ids after optional stitching (not per-frame detections), `phones`
counts detections whose class is in the configured phone-class list, `poses` counts frame-level
keypoint records, and `feature_windows` counts emitted movement feature rows.

#### Safety rule coverage

`RunManifest.rule_coverage` can carry a `RunRuleCoverage` object with
`schema_version: "1.0"`, an `outcome`, and a `rules` list. Its `config_hash` must match
the manifest. It supports an optional `profile_id`, an effective `context_hash` (SHA-256),
the processed `processing_interval` in seconds relative to the start of the video, and a
`termination_reason` when available. A verified source end, a reached frame limit, or a reached
interval limit can complete the declared input scope. Premature decode failure, decode exceptions,
cancellation, evaluation errors, processing errors, and unknown termination leave it incomplete.

Each rule appears once and records its `rule_id`, `rule_version`, `intent` (`required`,
`optional`, or `disabled`), and coverage measurement. A target carries the same measurement
fields with a `scope` of `camera`, `zone`, `workstation`, or `ppe_item`, and a `target_id`.
A PPE item may include a `zone_id` to distinguish the same item in different zones. Targets
have unique identities within a rule. An evaluated rule with targets must have at least one
evaluated target. Other targets must be evaluated, verified as inapplicable, or explicitly
skipped when the rule is optional.

| Field | States and meaning |
| --- | --- |
| Readiness | `pending` means prerequisites are unresolved. `ready` means they are met. `skipped` means the scope was disabled or optional and unavailable. `blocked` means a required prerequisite failed. |
| Evaluation | `evaluated` means the applicable scope was covered. `partial` means evaluation left part of that scope uncovered. `not_applicable` means the prerequisites were met and evidence established there were no applicable opportunities. `not_started` means evaluation has yet to begin or could not begin. |
| Outcome | `complete` means all enabled rule records were evaluated or verified as inapplicable. `complete_with_skips` also allows unavailable optional rules. `blocked` means a required rule was blocked. `incomplete` means processing was interrupted or an enabled rule's evaluation remained unfinished. `unknown` means no overall conclusion is available. |

Skipped, blocked, partial, and inapplicable measurements require stable `reason_codes`.
Examples include `disabled_by_config`, `missing_context`, `missing_backend`, `untrusted_clock`,
`no_applicable_opportunities`, and `processing_interrupted`. Disabled rule records use
`skipped` and `disabled_by_config` and do not count toward skips in the outcome.

`candidate_count`, `applicable_opportunities`, and `evaluated_opportunities` are measured
nonnegative integers or `null` when unavailable. A measured candidate count of zero with
`evaluation: evaluated` means the rule evaluated its applicable scope and emitted no candidates.
Rule construction, empty observations, and a zero candidate count alone establish no evaluation.

The pipeline enforces required-rule readiness before inference and finalizes coverage from
run-local observations. Target `runtime_counts` distinguish rule frames, valid primary inference
frames, subject opportunities, rule-specific decisions, and unavailable inputs. Zone entry uses
valid foot-point checks per frame, including frames without eligible tracks. Phone and PPE use
person-level opportunities. Absence measures occupancy samples inside scheduled intervals and
checks for covered decision windows. Inactivity measures completed movement windows and records
configured or telemetry-based exclusions.

`video_evidence` includes decoded, sampled, processed, and valid inference frame counts and
the last decoded and processed indices. `reported_source_frame_count` comes from the container
or reader and `source_frame_count` is populated when sequential decoding reaches its declared
end. Presentation timing is checked against the nominal sampling clock when the decoder exposes
it. Divergent timing leaves coverage incomplete. Absence and inactivity also require verified
timing. `processing_interval` gives the first and last successfully processed sample times
when available. Read `video_evidence.timing` alongside this interval.

`finalized_candidates` attributes each finalized event ID and rule version to its resolved
targets. One PPE candidate can cover several items and zones over its lifetime. Each event
contributes once to its rule and once to each attributable target. Unattributed events have an
explicit reason. `provenance` records declared synthetic input separately from initialized
perception backend identity. Coverage describes execution of the configured evaluation path.
Model accuracy and real-model pilot acceptance require separate evidence.

Historical manifests with absent coverage remain valid and are understood as unknown. An
explicit `null` is accepted and serialized as an omitted field, preserving existing manifest
output when coverage is absent. Coverage is never inferred from historical models, configuration,
candidates, or counts.

### `lumen.perception.base`

Input: decoded frames. Output: `Detection` records, the same records with temporary track ids, and
optional COCO-17 `Keypoints` associated to those tracks.

`Detector`, `Tracker`, and `PoseEstimator` are Protocols. A detector returns boxes in the pixel
space of the frame it receives and exposes `model_info`. A tracker preserves non-person detections
unchanged, assigns per-camera ids only to person detections, and can be reset at run boundaries. A
pose estimator receives tracked detections, returns keypoints for tracked persons only, and omits
people without a usable pose. Keypoints that are not visible stay null with visibility `0.0`.
`Tracker.update` also receives the frame's `video_time_s`; backends that do not need time may
ignore it, while motion-only stitching uses it to enforce a maximum gap.

`PhoneDetector` is an optional Protocol for the tiled and hand-ROI passes. It receives a crop (or a
full-frame tile) and a phone-only class list, plus the crop's native `region`; it returns boxes in
the crop's pixel space. Backends that do not implement it can still run `full_frame` mode but fail
with a clear `PerceptionError` when another mode is selected.

### `lumen.perception.detector` and `lumen.perception.tracker`

`YoloDetector` lazily imports Ultralytics, resolves `device: auto` to a real device, and resolves
`half: auto` to half precision only when the device is CUDA. CPU and MPS stay full precision;
`half: true` requires CUDA and fails clearly otherwise, while `half: false` forces full precision.
It resolves configured class names against the checkpoint's class map. It runs at the lowest
configured class threshold; exact per-class thresholds are applied by the pipeline.
`detect_phones` runs a phone-only pass on a tile or wrist crop with an explicit confidence, class
list, and inference size. COCO `cell phone` does not cover tablets; custom weights may expose a
`phone` class instead. `ByteTrackTracker` adapts Ultralytics' built-in ByteTrack; only persons are
tracked. `BotSortTracker` adapts Ultralytics' BoT-SORT with `with_reid` forced to `false` and
`gmc_method` forced to `sparseOptFlow`, so no appearance embedding is computed, stored, or compared
even if a YAML requests one. Tracker YAMLs live under `configs/trackers/`; bare names still resolve
to Ultralytics' packaged configuration. Unsupported tracker backends fail with a clear
`PerceptionError` instead of silently falling back.

### `lumen.perception.stitching`

`TrackStitcher` wraps a tracker when `perception.tracker.stitching.enabled` is true. It merges a
newly assigned person id into a recently lost id only when the elapsed video time is at most
`max_gap_s`, the constant-velocity predicted centre is within `max_dist_person_heights` person
heights, and the width/height similarity is at least `min_size_similarity`. It uses no appearance
features and holds state per tracker instance, so merges never cross cameras. Merged detections keep
the established id and carry the replaced id in `stitched_from`. Stitching is off by default and
requires `video_time_s`; it raises `PerceptionError` rather than guessing time. `reset` clears both
stitching state and the wrapped tracker.

### `lumen.perception.pose`

`YoloPoseEstimator` lazily loads the configured pose checkpoint and runs it on the native frame.
Pose-model boxes are matched to tracked person boxes by greedy IoU (`match_iou`); each detection
and pose matches at most once, and unmatched poses are ignored because they have no temporary
track identity. Keypoint confidence becomes visibility. Non-finite or zero-confidence coordinates
become explicit nulls with visibility `0.0`.

### `lumen.perception.filters`

Input: native detections, pose keypoints, and validated detector/pose config. Output: filtered
detections and keypoints. `filter_class_confidences` applies class-specific thresholds,
`PersonFilter` applies the opt-in person geometry and ignore-region checks before tracking, and
`verify_low_confidence_persons` applies the opt-in pose check after pose association. With every
option at its default, the functions return the input stream unchanged. They never remove
non-person detections through the person geometry path and never convert a dropped detection into
an event conclusion.

### `lumen.perception.fake`

`FakeDetector`, `FakeTracker`, and `FakePose` are deterministic, weight-free, and CPU-only. They
are used by tests and the offline demo. The fake detector returns one moving person box by default
or an explicit per-frame script. `phone_targets` supplies native-frame phone boxes for
`detect_phones`; the fake clips them to the requested tile/wrist region and translates them into
crop pixels. The fake pose estimator returns a deterministic standing COCO-17 pose for each tracked
person, or an explicit per-frame script.

### `lumen.perception.phone`

Input: native frame, tracked person detections, optional keypoints, and validated
`PhoneDetectionConfig`. Output: detections with optional confirmation metadata and, for phone-only
passes, the phone-pass duration.

`full_frame` keeps the existing main detector path and only attaches confirmation metadata.
`tiled` and `hand_roi` keep main-pass phones, add phone-only pass results after tracking/pose,
merge duplicates with native-space NMS, and apply `every_n_frames` to the extra pass. `tiled`
covers the native frame with overlapping `tile_size` tiles (the final row/column is flush with the
edge), runs the phone-only pass at the configured confidence, maps boxes back, and applies greedy
cross-tile NMS at `nms_iou`. `hand_roi` crops an in-memory square around each visible wrist with
side `roi_factor * person bbox height`, clipped to the frame, and runs the phone-only pass at
`hand_roi_confidence`; the backend resizes the crop to its `imgsz`, so a small crop is effectively
upscaled. `auto` resolves to `hand_roi` when pose is enabled and `tiled` otherwise.
`every_n_frames` applies only to the phone-only passes; skipped frames keep their main-pass phones
unchanged and unconfirmed.

Each phone is associated to the nearest visible wrist of a tracked person within
`events.possible_phone_use.wrist_distance_person_heights`, and its height relative to that person's
bbox height must be inside `[min_phone_height_ratio, max_phone_height_ratio]` (inclusive). Plausible
detections feed a bounded hit/miss history keyed by `(person track id, wrist side)`. A key confirms
at `confirmation_hits` hits in the last `confirmation_window` processed frames; a missing phone on a
processed frame records a miss, and losing the track or wrist resets the history. Confirmed phones
receive `PhoneConfirmation(mode, person_track_id, wrist, hits, window)`; the raw class, bbox, and
confidence stay unchanged. Unconfirmed and unassociated phones remain raw. If pose is unavailable,
no key exists and phones stay unconfirmed.

### `lumen.pipeline.annotate`

Input: native frame, `FrameResult`, head-blur config. Output: rendered native frame or H.264 MP4.

When enabled, head blur uses visible face keypoints when pose is available and otherwise falls
back to the top fraction of each person box. It runs before boxes and labels are drawn. Labels show temporary
track id, class, and detector confidence; the HUD shows camera, video time, the wall-clock
timestamp or an explicit "unavailable" line, and `People in frame: N` from that frame's person
detections. Annotated video is encoded at the effective processing FPS, so playback duration
matches the sampled run.

### `lumen.pipeline.run`

Input: video path, camera id, `LoadedConfig`, optional start time or synthetic timestamp anchor,
output dir, max frames, run id, and optional detector/tracker/pose overrides for tests. Output: run
directory containing `config.yaml`, `frames.jsonl`, `detections.jsonl`, `features.jsonl`,
`events.jsonl`, `annotated.mp4` when enabled, `clips/` and `keyframes/` when zones produce events,
and `manifest.json`.

`frames.jsonl` contains one `FrameResult` per processed frame with detections and keypoints
embedded. `detections.jsonl` contains one flat `DetectionRecord` per detection, repeating frame
and timestamp context for filtering and evaluation; it carries the same optional phone
confirmation and `stitched_from` metadata while the raw class, bbox, and confidence stay unchanged.
`features.jsonl` contains one
`MovementFeatures` row per completed track window when `perception.features.enabled` is true.
`events.jsonl` is written whenever JSONL output is enabled, even when no zones are configured or
no events are produced. A failure after the video opens still writes a `failed` manifest.
`frames.jsonl`, `detections.jsonl`, and `features.jsonl` are not written when
`output.write_jsonl` is false; annotated video is skipped when `output.annotated_video` is false.
`config.yaml` is a copy of the base file, or the validated effective YAML when a preset was
applied. Manifest outputs add `features`, `events`, `clips`, and `keyframes` when those artifacts
are produced, and counts include `poses`, `feature_windows`, `events`, `evidence_clips`, `keyframes`,
and the pre/post-roll frame counts. The run config, including the configured
`perception.phone_detection.mode`, is part of the run provenance.

The pipeline estimates global motion before preprocessing and records it in
`manifest.camera_motion` (`expected_static`, `threshold_px`, analyzed/moving frame counts, median,
p95, max, and `exceeded`). If `camera.expected_static` is true and motion exceeds
`camera.motion_threshold_px`, the run logs one warning. Zone-scoped events receive the evidence note
`camera moved; zone geometry may be invalid`; they are still exported. When preprocessing is
enabled, `stage_timings_ms` includes a `preprocess` entry and all downstream coordinates stay in the
stabilized first-frame reference space. When a tiled or hand-ROI phone pass runs, `stage_timings_ms`
also includes a `phone` entry; skipped cadence frames and `full_frame` mode omit it.

### `lumen.eval`

Input: a completed run directory, optional COCO detection JSON, MOT `gt.txt`, Lumen event
annotation JSON, and a repository for review precision. Output: `EvaluationResult`, a deterministic
Markdown report, or a review table.

The evaluator never changes run artifacts. Detection AP uses 101-point interpolation at
IoU 0.50:0.05:0.95 and reports precision/recall/F1 at one score threshold. Tracking uses
single-class CLEAR MOT (MOTA, IDSW) and a compact HOTA over IoU 0.05:0.05:0.95; the global IDF1
assignment maximizes matched detection counts. Event matching is one-to-one per event type by
temporal IoU, with an optional zone/workstation scope, and delay is candidate start minus labeled
start. Predictions outside the ground-truth frames or category list are counted and excluded
rather than matched. Review precision is `confirmed / (confirmed + dismissed)`; `pending` and
`uncertain` are reported but excluded from the denominator. The preset benchmark reports track
fragmentation both before and after motion-only stitching by recovering replaced ids from
`stitched_from`; it never invents accuracy when labels are missing. Missing ground truth yields an
explicit "not evaluated" section, never a fabricated score. `--devices` overrides the detector and
pose device for every preset and runs each preset once per listed device; the report adds a
Hardware table with resolved device, best/median FPS, and a CPU-versus-CUDA ratio when both are
present. An empty `--devices` keeps each preset's configured device.

### `lumen.context.zones`

Input: zones YAML or `ZonesFile`. Output: validated `Zone` records and a prepared `ZoneIndex`.

Validation checks finite coordinates, at least three points, positive area, no self-intersection,
and containment within the declared camera resolution. `ZoneIndex.containing(x, y)` returns enabled
zones whose polygon covers the point; boundary points count as inside. Zones with
`emit_entry: false` stay available for other rules but are skipped by the zone-entry rule.
`write_zones_file` writes stable, human-editable YAML.

### `lumen.events.lifecycle`

Input: a list of `Observation` records per processed frame plus the video time. Output:
`EngineUpdate` with opened events, closed events, and the ids active on this frame.

The engine applies debounce, hysteresis, cooldown, and merge per event key
`(rule_id, camera_id, track_id, zone_id/workstation_id)`. Event start is the first active frame of
the streak, event end is the last active frame, and events still open at EOF are finalized as
`open_at_end`. Every exported event validates against the `Event` schema with
`review_status: pending`.

### `lumen.events.rules.zone_entry`

Input: a `FrameResult` and a `ZoneIndex`. Output: one `Observation` per person track whose bbox
foot point is inside an enabled zone with `emit_entry: true` (excluding `kind: restricted` zones
when `RestrictedZoneEntryRule` is active).

The rule never tracks phones, never uses the bbox center, and never infers activity. Its
`params` record the zone id/name/kind and the effective lifecycle settings.

`RestrictedZoneEntryRule` shares the same geometry and produces `restricted_zone_entry`
observations for any enabled zone with `kind: restricted`. Like all Phase 1 rules, it emits
reviewable candidates only and never interfaces with safety interlocks.

### `lumen.events.rules.phone_use`

Input: a `FrameResult` with tracked person detections, optional pose keypoints, and raw phone
detections carrying optional `PhoneConfirmation` metadata. Output: one `Observation` per person
track with a confirmed phone near a visible wrist.

Only confirmed phones whose `person_track_id` matches the current person track are considered. The
phone must have a center inside the person's upper-body band and must lie within
`wrist_distance_person_heights` person heights of a visible wrist (an elbow can refine the anchor,
but at least one wrist must be visible). Persistence is converted to a debounce streak, and a
cooldown prevents immediate repeats. The observation confidence is the minimum of the person and
phone detection confidence per frame; the exported event confidence is the mean of those values.
`params` record the mode, confirmation hits/window, confirmation wrist, phone height and
height/person ratio, distance in pixels and person heights, anchor keypoint, phone bbox, and phone
confidence. The rule never tracks phones, never claims the person used the phone, and never infers
distraction or intent. Unconfirmed raw phones are ignored.

### `lumen.events.rules.absence`

Input: a `FrameResult`, a `ZoneIndex`, and workstation profiles with `expected_occupancy`. Output:
one `Observation` per expected workstation that has no person foot point inside its zones.

The rule requires a wall-clock timestamp from a trusted source (`cli`, `container_metadata`, or
`synthetic`) and an active weekly occupancy window in the profile's timezone. Windows are same-day
and half-open at the end. Without a trusted clock it emits nothing. The observation has
`confidence: null` and `confidence_basis: not_applicable`; the event carries the workstation id,
the effective threshold, and the occupancy windows used. A profile without expected occupancy is
ignored.

### `lumen.events.rules.inactivity`

Input: a `FrameResult`, a `ZoneIndex`, and eligible workstation profiles. Output: at most one
`Observation` per track/workstation pair when a continuous low-movement window is present.

Inactivity is disabled by default and is workstation-scoped. Profiles with `stationary_task` or
`allowed_wait` are ineligible, as are profiles whose `rule_overrides` disable the rule. The rule
accumulates centroid samples only while the person's foot point is inside the station, resets on a
detection gap or when the person leaves, and requires at least `threshold_s` of continuous
evidence. Normalized centroid speed must stay below `movement_threshold`; when `require_pose` is
true, at least half of the window samples must carry visible pose. Insufficient evidence produces
no observation. Confidence is null with basis `not_applicable`, and the event is a candidate for
human review, never a productivity judgement.

### `lumen.events.factory`

Input: event config, zones, workstation profiles, effective FPS, and whether pose is enabled.
Output: the rule instances that can produce observations in this run.

Rules without prerequisites are omitted: zone rules need a zones file, phone rules need pose and at
least one configured phone class, absence rules need expected-occupancy profiles in enabled zones,
and inactivity rules need an enabled config plus an eligible profile (and pose when required). This
keeps evidence directories and logs aligned with what the run can actually emit.

### `lumen.features.movement`

Input: `FrameResult` records with tracked person detections and optional keypoints, plus the
feature window/stride/minimum settings. Output: `MovementFeatures` records.

The extractor buffers samples per temporary track and emits one window when enough video time has
elapsed, then one trailing window at end of stream. Window start/end bounds describe the samples
actually used. `frame_count` and `pose_frame_count` make sparse or pose-free windows visible.
`visibility_coverage` is the mean keypoint visibility over pose samples. Normalized keypoint
displacement and centroid speed are divided by median person height when available. Posture is
`standing`, `sitting`, or `unknown`; low-visibility or ambiguous leg keypoints produce `unknown`
and no guessed keypoint values. These records are observations about a track, not worker scores,
intent, or productivity measures.

### `lumen.evidence`

Input: raw native frames, `FrameResult` records, opened/active event ids, and a render callback.
Output: H.264 clips, JPEG keyframes, and `EventEvidence` metadata.

A ring buffer keeps the configured pre-roll. Clips are rendered through the supplied callback
(configured head blur and boxes) and include post-roll after the event closes. Keyframes are the first,
peak-confidence, and last active frames, deduplicated by time. `finalize()` and `close()` are
idempotent; events still open at EOF still get a clip. Evidence paths are run-relative and reject
`..`. The buffer covers only the configured pre-roll: when a rule's debounce is longer than the
pre-roll (for example a 30 s absence threshold), the clip begins later than the backdated event
start, and the evidence notes record the actual clip range.

### `lumen.storage`

Input: a `RunManifest`, `Event` records, review decisions, and a database URL. Output: persisted
rows plus `StoredRun`, `StoredClip`, `AuditEntry`, and `PurgeResult` views.

`Repository` is the single write/read path for the pipeline, API, and dashboard. Tables are
`runs`, `events`, `clips`, and `audit_log`. Full manifest/event JSON is stored next to indexed
filter columns, so the database is a projection over the JSON artifacts rather than a second source
of truth. SQLite is the default and enables WAL, foreign keys, and a busy timeout. PostgreSQL is
selected with `DATABASE_URL` or `LUMEN_DATABASE_URL`; the `postgres` extra installs psycopg 3.
Tables are created on startup; Phase 1 has no migrations.

Saving a run is atomic. A duplicate run id raises `DuplicateRunError` unless the caller explicitly
requests replacement, which deletes the old run/events/clips. Review changes update the event row
and append an audit row in the same transaction. Purge deletes events and their evidence files, but
keeps runs and audit history (`audit_log.event_id` becomes `null`).

### `lumen.api`

Input: HTTP requests, a `Settings` object, and a `Repository`. Output: JSON contracts, evidence
files, and audit rows.

`create_app(settings=..., repository=...)` builds the FastAPI application and is the test seam.
`/health` is always open; every data endpoint requires `X-API-Key` when `LUMEN_API_KEY` is set.
`lumen serve` refuses a non-loopback host without a key. `POST /runs` registers manifests under
`LUMEN_OUTPUT_DIR/<run_id>` and rejects a `run_id` that resolves outside that root. `GET /events`
applies UTC-date, camera, zone, event-type, review-status, and run filters before limit/offset.
`PATCH /events/{id}/review` accepts `confirmed`, `dismissed`, or `uncertain`; `pending` is rejected
because only initial pipeline output may be pending. Clip responses are resolved under the
registered run output directory and reject absolute or traversal paths.

### `lumen.dashboard`

Input: a `Repository` and the run/event data it reads. Output: a Streamlit review page.

The dashboard binds to loopback and reads the shared database directly. It shows a run selector,
event filters, candidate details, rule explanation and parameters, confidence basis, evidence
clip, annotated video, keyframes, review buttons, audit history, and run health. Review actions
use `Repository.review_event` with actor `local`; the dashboard has no other write path. Evidence
paths use the same run-root confinement as the API. Throughput is processed frames divided by the
manifest's wall-clock duration; p50/p95 latency comes from valid `processing_ms` values in
`frames.jsonl`. Missing values are displayed as `n/a`.

### `lumen.demo`

Input: demo YAML, output directory, and `--force`. Output: a synthetic source video, a full run
directory, and a `DemoResult`.

The demo is deterministic, offline, and weight-free. It uses fake detector, tracker, and pose
backends with an explicit synthetic timestamp anchor. The scenario emits `zone_entry`,
`possible_phone_use`, and `unexpected_absence` candidates; the workstation profile declares a
stationary task, so the still worker emits no `inactivity_candidate`. M6 also writes deterministic
pose keypoints and movement feature windows.

### `lumen.cli`

Input: command-line arguments. Output: files, exit codes, user-facing summaries, structured logs.

Commands implemented through M7: `run` (perception, pose, features, events, evidence, optional DB
persistence),
`serve` (FastAPI), `dashboard` (Streamlit review UI), `purge` (old evidence cleanup), `demo`
(offline synthetic scenario), `zones draw` (OpenCV polygon authoring), `export-schemas`,
`validate-config`, `version`. Commands reserved for later milestones fail with exit code 2 and a
milestone message. The default `configs/default.yaml` and `configs/demo.yaml` paths are resolved
from the repository root, so commands work outside the repository directory; `--config` overrides
them.

## 5. Event lifecycle contract (M3+)

- A rule evaluates observations and asks the shared lifecycle manager to open/update/close an
  event keyed by `(rule_id, camera_id, track_id, zone_id/workstation_id)`.
- Debounce: N consecutive active frames before opening; the event starts at the first active frame
  of the streak.
- Hysteresis: M consecutive inactive frames before closing; the event ends at the last active
  frame.
- Cooldown: no new event for the same key for a configured period after close.
- Merge: one open event absorbs consecutive active hits; do not emit one event per frame.
- Export closed events. Events still open at EOF are marked `open_at_end`.
- Every event starts `review_status: pending`; only a human review changes it.
- Rules record effective params and a human-readable observation-only explanation.
- The engine reports the event ids active on the current frame so evidence updates keyframes only
  on observed frames and never on a stale event.
- Evidence closes after the configured post-roll; if the post-roll window has already elapsed when
  the event closes, the clip is finalized immediately. Finalization is idempotent.
- Phone candidates key on the temporary person track; absence candidates key on the workstation;
  inactivity candidates key on both. Track ids are never reused across runs.
- Phone, absence, and inactivity observations carry the effective rule params and a human-readable
  explanation. Absence and inactivity always use `confidence: null` and
  `confidence_basis: not_applicable`; phone confidence is a detection-confidence aggregate.
- A rule may be omitted entirely when its prerequisites are missing; absence is not evaluated with
  a video-relative clock, and inactivity is not evaluated for stationary-task or allowed-wait
  profiles.

## 6. Perception interfaces (M2+)

```text
Detector.detect(frame, *, frame_index, camera_id) -> list[Detection]
PhoneDetector.detect_phones(frame, *, confidence, class_names, region, frame_index, camera_id)
    -> list[Detection]  # optional; boxes in crop pixels
Tracker.update(detections, *, frame=None, video_time_s=None) -> list[Detection]
    # track_id populated; video_time_s required only by motion-only stitching
PoseEstimator.estimate(frame, *, detections, frame_index, camera_id) -> list[Keypoints]
```

Backends must be swappable (YOLO/ByteTrack/BoT-SORT now; RT-DETR/RTMPose later). Tests use
`FakeDetector`/`FakeTracker`/`FakePose` and never require weights, network, or a GPU. ByteTrack and
BoT-SORT require the small `lap` dependency; it is declared in `pyproject.toml`.

## 7. Movement feature contract (M6+)

- One row per temporary track and window, never one row per person identity.
- Window bounds, frame count, and pose frame count are always present.
- Keypoint-derived metrics are null when there are not enough visible keypoints.
- Posture is `unknown` unless visible hip-knee-ankle geometry supports `standing` or `sitting`.
- Box-only centroid speed may be present when pose is disabled; keypoint fields stay null.
- Model metadata lists the detector, tracker, and pose model when enabled.
- No field is a worker score, productivity measure, or intent prediction.

## 8. Storage/API contracts (M4+)

- `runs` stores the full `RunManifest` JSON plus indexed run id, camera, status, timestamps, output
  root, and frame count. The optional coverage object uses the existing `manifest_json` field
  and requires no database migration.
- `POST /runs` accepts a structurally valid coverage object along with the rest of the caller's
  manifest. The repository stores it and `GET /runs` returns it. Caller authentication and schema
  validation do not establish how the coverage was produced. Treat imported reports as unverified.
  Any future operational use needs recorded producer provenance and verification at the trust
  boundary before treating imported coverage as pipeline evidence.
- Deploy updated readers before any writer emits coverage, including external API clients that
  register manifests. A prior strict reader rejects `rule_coverage` on API responses, manifest
  files, or stored rows it attempts to parse. A prior API rejects it on incoming manifests.
- `events` stores the full `Event` JSON plus indexed camera, type, zone, workstation, start time,
  rule, and review fields.
- `clips` stores one evidence clip per event: run-relative path, frame range, frame count, bbox,
  and evidence notes. Clip ids equal event ids in Phase 1.
- `audit_log` is append-only for review changes: timestamp, action, previous value, new value, note,
  actor. Review audit rows survive event purge with a `null` event id; purge appends a summary row.
- `GET /events` filters are combined with AND: UTC `date` on `start_timestamp`, `camera_id`,
  `zone_id`, `event_type`, `review_status`, and `run_id`, then `limit`/`offset`. The response
  carries the total count before paging.
- Human review moves an event from `pending` to `confirmed`, `dismissed`, or `uncertain`, and
  can correct a reviewed state. Each new decision requires a string rationale of 1–2000 characters
  after trimming. The audit row records the trimmed note and the actor resolved by the caller's
  authentication mode. Historical rows can still have a null note.
- A dismissal can carry a `dismissal_reason` from the list for its event type
  (`DISMISSAL_REASONS`). Any other combination is rejected, and a later review replaces the reason.
  The dashboard requires a reason; the API leaves it optional.
- `evidence.training_frames: N` in the run configuration keeps up to `N` unannotated frames per event
  next to its keyframes. None are kept while evidence is blurred or events are sent to the live API.
- `lumen data export-reviews` turns those frames into YOLO crops and labels, one folder per model. It
  leaves out any frame whose correct labels the review does not settle. Split by `run_id` in
  `samples.csv`, so frames from one recording never appear in both training and test data.
- `lumen train-from-reviews --model phone|ppe|person` trains in `outputs/review-training/jobs/`, keeps
  the split in `outputs/review-training/split.json`, and writes `status.json` with the comparison. A
  better checkpoint is copied to `models/`. The dashboard maps configured checkpoints to replacements
  through `models/replacements.json`; the command line `lumen run` uses the configured ones.
- `GET /clips/{id}` serves only files under the registered run output root; absolute paths,
  `..` traversal, and missing files return `404`.
- Optional API key auth uses `LUMEN_API_KEY` and the `X-API-Key` header. `/health` stays open. When
  the key is unset, the API logs a warning and treats the actor as `local`.
- `lumen purge --older-than-days N` selects events by `start_timestamp` (or `created_at` when the
  timestamp is null), deletes their clip/keyframe files and event rows, keeps runs and review audit
  history, and appends one purge audit row. `--dry-run` reports the same counts without writing.

The dashboard reads the same repository. It does not bypass review/audit logic.

## 9. Evaluation contract (M8+)

- Detection ground truth is COCO JSON. Image `id` is the run frame index unless an integer
  `frame_index` field is present. Category names must match detector class names; crowd annotations
  are counted and ignored. Predictions on images absent from the ground truth are counted as
  out-of-scope and excluded. AP is 101-point interpolated; the report also gives AP50, AP75,
  precision/recall/F1 at the configured score threshold, and false-positive reasons
  (`background`, `classification`, `duplicate`, `localization`).
- Tracking ground truth is MOT `gt.txt`: `frame,id,x,y,width,height,conf,class,visibility`.
  Frames are 1-based and mapped to 0-based `frame_index`. Rows with `conf < 1`, another class, or
  visibility below the configured minimum are ignored. MOTA, IDF1, ID switches, HOTA, DetA, and
  AssA are single-class and person-only. Temporary run track ids are never compared with MOT ids
  directly; assignment is by IoU.
- Event ground truth is a Lumen JSON document with `schema_version: "1.0"`, `camera_id`, and
  labeled `event_type`/`start_video_time_s`/`end_video_time_s` intervals. Optional `zone_id` and
  `workstation_id` must match the candidate's scope when declared. Matching is one-to-one per event
  type with a minimum temporal IoU (default 0.30); delay is candidate start minus labeled start.
  Track ids are not required for an event match. False alerts per camera-hour use the run's video
  duration.
- Runtime metrics read `frames.jsonl` `processing_ms` and `stage_timings_ms`, plus manifest
  wall-clock and `peak_rss_mb`. Wall-clock FPS includes model loading and evidence encoding;
  per-frame latency covers perception only. Missing values stay `null` and render as `n/a`.
- Review precision comes from the repository's current review states. `confirmed` counts as a
  confirmation, `dismissed` as a rejection, and `uncertain` is reported separately and excluded.
  Audit history remains the record of how each state changed.

## 10. Privacy and safety invariants

- No face recognition, face embeddings, face crops, audio, or appearance-based re-identification.
- Track IDs are temporary, per-camera, and reset per run. Worker IDs are permanent, come only from a
  printed tag, and are `null` whenever the worker is not certain. Names never appear in artifacts.
- Head blur follows the profile and deployment. The standard CLI profile enables it. The local
  Windows pilot and local dashboard uploads default to clear footage. Hosted dashboard deployments
  enforce head blur for operational video produced by the dashboard. See [Privacy and safety](PRIVACY.md#4-evidence-and-head-blur).
- Movement features describe temporary tracks, not people; they are not worker scores,
  productivity metrics, or intent inference.
- No worker scoring, productivity metrics, intent inference, or machine/safety integration.
- No restricted dataset downloads; only user-provided and synthetic data.

## 11. Failure behavior

- Invalid config: `ConfigError`, CLI exit 1, no partial success message.
- Unreadable video: `VideoError`, CLI exit 1.
- Unavailable or invalid perception backend: `PerceptionError`, CLI exit 1.
- Pipeline exception after video open: failed manifest with error text, then re-raise.
- Database unavailable at startup: `StorageError`, CLI exit 1; the API fails to start. A runtime
  health-check failure returns `503`.
- Duplicate run registration: `409`; unknown event/clip: `404`; invalid review transition: `400`;
  request-schema violation: `422`; missing/wrong API key: `401`.
- Purge path outside the run root: skipped and counted as unsafe; missing files are counted without
  aborting the purge.
- Evaluation: missing run directory or manifest, non-completed run, malformed ground truth,
  duplicate COCO image/frame mappings, duplicate MOT track ids, camera mismatch, or a manifest
  output path that escapes the run directory raises `EvalError`; the CLI exits 1 without writing a
  report.
- Insufficient evidence: internal diagnostic, no event.
- Missing model version/device: explicit `null` or `n/a`, never a fabricated value.
