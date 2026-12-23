# Lumen annotation guidelines

This document describes the labels used by `lumen eval`. It is written for a reviewer who watches
a recorded clip and marks what is visible. The goal is a reproducible measurement of candidate
events, not a judgment about a worker.

## 1. Scope and privacy

- Annotate recorded video from a single camera. Do not use another camera to resolve an ambiguity.
- Do not record names, faces, badges, worker IDs, employee numbers, or any other identity. Use the temporary
  track id only when it is already visible in the run artifacts.
- Describe visible behavior and context. Do not label intent, distraction, productivity, skill,
  fatigue, or "not working".
- Keep real annotation files and real pilot reports local. Only the synthetic demo annotation is
  committed; `.gitignore` excludes the rest of `data/annotations/`.
- If a label would require guessing about an occluded person or an unseen area, leave it out and
  write a note in the annotation file.

## 2. Time base

All event intervals use **video-relative seconds**, measured from the first processed frame of the
run (`video_time_s = frame_index / effective_fps`). Do not use wall-clock time in event labels:
the run may have no trusted clock, and a wall-clock anchor can change without changing the video.

An interval starts at the first frame where the labeled condition is visible and ends at the last
frame where it is visible. If the condition continues to the end of the clip, end the interval at
the run duration. Do not pad an interval to make matching easier.

## 3. Event annotation file

Create one JSON document per camera run:

```json
{
  "schema_version": "1.0",
  "camera_id": "cam01",
  "events": [
    {
      "event_type": "zone_entry",
      "start_video_time_s": 3.4,
      "end_video_time_s": 16.0,
      "zone_id": "assembly_station",
      "notes": "Worker's foot point is inside the zone for the whole interval."
    },
    {
      "event_type": "possible_phone_use",
      "start_video_time_s": 8.0,
      "end_video_time_s": 11.8,
      "notes": "Phone is visible near the worker's wrist."
    },
    {
      "event_type": "unexpected_absence",
      "start_video_time_s": 16.2,
      "end_video_time_s": 23.8,
      "workstation_id": "station_a",
      "notes": "Station is inside its expected-occupancy window and no foot point is inside."
    }
  ]
}
```

Required fields are `event_type`, `start_video_time_s`, and `end_video_time_s`. `zone_id` and
`workstation_id` are optional, but when present they must match the candidate's scope. `track_id`
is accepted for reference and is deliberately not required for a match; tracker ids are temporary
and may change within one clip. `notes` is free text for the reviewer.

The evaluator matches one candidate to one label per event type using temporal IoU. The default
minimum is 0.30. A match is not proof of the same cause; it only means the intervals overlap enough
under the documented rule. Report precision, recall, F1, false alerts per camera-hour, and delay
(candidate start minus labeled start) with that limitation.

## 4. Event definitions

### `zone_entry`

Label the interval in which a tracked person's foot point (bbox bottom center) is inside the
declared zone. Include the debounce interval only if the run's candidate also includes it; the
label should describe the visible condition, not the rule's internal counter. Set `zone_id`.

### `possible_phone_use`

Label the interval in which a phone is visibly held or positioned near a person's upper body or
wrist. The label means "possible phone use", never "the person used a phone". If the phone is in a
pocket, on a table, or too small to identify, do not label it. Do not infer use from arm posture
alone. No zone is required.

### `unexpected_absence`

Label an interval only when the workstation is inside a declared expected-occupancy window and no
person's foot point is inside the station's zones. The run must have a trusted wall clock; a
video-relative run cannot produce this candidate. Set `workstation_id`. Do not label normal breaks,
shift changes, or an unstaffed station outside its window.

### `inactivity_candidate`

Label an interval only when a person is continuously inside a workstation, the profile does not
declare a stationary task or allowed wait, and visible movement is low. Standing still at a
station that is allowed to be stationary is **not** inactivity. If the profile has an exception,
do not label the interval. This rule is disabled by default; most evaluation sets will have no
labels for it.

## 5. Detection ground truth (COCO)

Use COCO JSON with `images`, `categories`, and `annotations`. `categories[].name` must match the
detector class names in the run (`person`, `cell phone`, and any other configured class).

- `images[].id` is the run frame index by default. If ids are arbitrary, add an integer
  `frame_index` field to each image. Two images must not map to the same frame.
- `annotations[].bbox` is `[x, y, width, height]` in native pixels.
- Mark `iscrowd: 1` for a crowd region that cannot be separated into individuals. Crowd
  annotations are counted and excluded from matching.
- Label every visible instance in every annotated frame. A frame that is not in `images` is outside
  the ground-truth scope; predictions there are counted and excluded.
- Do not label a person from another camera or a reflection as a separate worker.

### Phone ground truth for `lumen bench`

`lumen bench --phone-gt FILE` accepts a COCO-compatible file that may contain only a phone
category. The benchmark uses it to report phone precision and recall overall and by object width.
A minimal file looks like this:

```json
{
  "images": [
    { "id": 1, "frame_index": 40 },
    { "id": 2, "frame_index": 41 }
  ],
  "categories": [
    { "id": 1, "name": "cell phone" }
  ],
  "annotations": [
    { "id": 1, "image_id": 1, "category_id": 1, "bbox": [612, 240, 22, 38] },
    { "id": 2, "image_id": 2, "category_id": 1, "bbox": [640, 236, 48, 70] }
  ]
}
```

- Use the same `images[].id` and `frame_index` mapping as detection ground truth. Each annotated
  image must map to exactly one run frame.
- `bbox` is `[x, y, width, height]` in native pixels. Do not rescale boxes from the inference image.
- Use the category name the detector emits: `cell phone` for the COCO class, or `phone` for a
  fine-tuned checkpoint that defines that class. Do not mix names for the same object. `lumen bench`
  treats `cell phone` and `phone` as phone classes by default; pass `--phone-classes` when a custom
  checkpoint uses another name.
- Label every visible cell phone, including one resting on a surface. Do not label a tablet,
  monitor, reflection, or an object too small to identify. COCO `cell phone` does not cover
  tablets.
- Include frames with no phone when the phone is absent. Those frames are valid negatives and keep
  precision meaningful.
- Aim for roughly 50-100 labeled frames on one clip, spread across lighting, occlusion, distance,
  and hand position. A handful of boxes is a smoke test, not a stable estimate.
- Width buckets are measured from `bbox` width in native pixels: `<24`, `24-48`, and `>48`.
  Include examples in every bucket the camera can produce; a clip where every phone is 50 px wide
  cannot show small-phone recall.

`lumen bench` matches phone boxes one-to-one per frame across bucket boundaries. A true positive is
counted in the recall bucket of the labeled width and the precision bucket of the predicted width.
An unmatched prediction is a false positive in its predicted bucket; an unmatched label is a false
negative in its labeled bucket. Predictions on frames that are not in `images` are outside the
ground-truth scope and are not matched.

## 6. Tracking ground truth (MOT)

Use MOT `gt.txt` rows:

```text
frame,id,x,y,width,height,conf,class,visibility
1,1,120,40,32,80,1,1,0.95
```

- `frame` is 1-based; the evaluator maps it to the run's 0-based `frame_index`.
- `id` is an annotation-only track id. It does not need to match the run's temporary track id.
- `conf < 1`, a class other than the configured person class, or visibility below the configured
  minimum is ignored.
- Keep one row per annotated track per frame. Duplicate ids in a frame are rejected.
- Label only frames that the run processed. Use the run's effective FPS to align frame numbers.

## 7. Review labels

`lumen eval reviews` reads the repository, not a separate label file. A human review is one of:

- `confirmed`: the candidate is supported by the evidence.
- `dismissed`: the candidate is not supported by the evidence.
- `uncertain`: the evidence is insufficient or ambiguous.

Review precision is `confirmed / (confirmed + dismissed)`. `uncertain` and `pending` are shown
separately and excluded from the denominator. Do not mark a candidate `confirmed` merely because
the rule fired; inspect the clip and keyframes. Audit history records every transition.

## 8. Quality checks

Before running evaluation:

1. Use the same camera id as the run manifest.
2. Use video-relative seconds, not wall-clock timestamps.
3. Check that intervals are ordered (`end >= start`) and do not extend past the run duration.
4. Confirm that every declared zone/workstation id exists in the run config.
5. For COCO, confirm every image maps to a unique frame and every category name matches.
6. For MOT, confirm frames are 1-based and there is one row per track per frame.
7. Run the evaluator on a small fixture first and compare with a hand count.

## 9. Running evaluation

```powershell
lumen eval report `
  --run-dir outputs/demo `
  --coco-gt data/annotations/coco.json `
  --mot-gt data/annotations/gt.txt `
  --events-gt data/annotations/events.json `
  --out reports/eval_report.md

lumen eval reviews --run-id demo
```

To compare tuning presets on one clip, including the phone width buckets:

```powershell
lumen bench `
  --video data/raw/pilot.mp4 `
  --presets fast,balanced,accurate `
  --coco-gt data/annotations/coco.json `
  --mot-gt data/annotations/gt.txt `
  --phone-gt data/annotations/phone.json `
  --phone-classes "cell phone,phone" `
  --out reports/bench.md
```

The report marks any section without ground truth as "not evaluated". A synthetic or demo result
is not evidence of field accuracy. Record the run id, config hash, git commit, model versions, and
ground-truth paths so the result can be reproduced.

The benchmark runs each preset in a temporary directory and writes only the Markdown report. It
marks person, phone, and tracking metrics as not evaluated when the corresponding labels are
missing. It does not substitute a synthetic score or infer a label from detector output.

## 10. Reporting

State the data source, camera, run id, label author, and whether labels were independent of the
system output. Report per-type event metrics and false alerts per camera-hour, not only an overall
average. Call out classes or event types with no labels. Keep the limitations section intact: these
metrics describe candidate events over temporary tracks, never worker performance.


## Local dataset manifest

Use one local root for the videos and their labels. `LUMEN_DATA_ROOT` defaults to `data/`.
Each filename is relative to the root. The manifest itself defaults to `manifest.yaml` within
that root. This example inventories one labeled recording and the committed demo fixture.

```yaml
recordings:
  assembly-cam-a:
    video: raw/assembly-cam-a.mp4
    coco: labels/assembly-cam-a-person.json
    mot: labels/assembly-cam-a-gt.txt
    events: labels/assembly-cam-a-events.json
    phones: labels/assembly-cam-a-phone.json
    ppe: labels/assembly-cam-a-ppe.json
  offline-demo:
    synthetic_annotations: annotations/demo_events.json
```

Include only the files present for a recording. `lumen data check` verifies that referenced
files exist below the root and rejects traversal or symlinks escaping it. The evaluation
commands validate each annotation format when they read it. Keep local manifests and pilot
files private. The committed demo annotations keep their existing path.

## Versioned evaluation splits

Keep a local manifest version and one `split_lock` per sample. The asset SHA-256
covers the image or video bytes. Assign source, factory, camera, session and
near-duplicate IDs consistently across the corpus, including crops and alternate
exports. Use globally scoped IDs, for example `plant-a:camera-02`. Keep the full
source in a single split. Omit inapplicable IDs for independent still images.

```yaml
version: phone-001
recordings:
  aisle-sample:
    video: pilot/aisle-001.mp4
    phones: pilot/aisle-001-coco.json
    split_lock:
      split: development
      asset_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
      source: plant-a:original-001
      factory: plant-a
      camera: plant-a:camera-02
      session: plant-a:2026-12-16-am
      near_duplicate: plant-a:aisle-arrival-03
      prior_development_use: true
```

`lumen data check` verifies the asset hashes and rejects overlap across
`train`, `development` and `test` for these IDs. It also rejects explicitly marked
prior development use in the test split. The dataset curator identifies
near-duplicates, records source rights, verifies freshness against earlier work
and freezes label hashes separately. Keep the final test manifest and assets
under restricted access. Mark generated or staged data in the provenance register.
Only verified real capture is eligible for the factory acceptance set.

### Phone annotation review

Draw tight boxes around visible phone pixels, including visible portions of
partially occluded devices. Preserve the native pixel size and mark the smallest
size range separately. During initial annotation, route boxes under 8 native
pixels on their shorter side to ignore review. Record occlusion, lighting, camera
angle, source frame and context. Mark unresolved objects and regions as ignore.
Keep them out of YOLO training unless they can be adjudicated or safely excluded
from the crop. Require a second reviewer for ambiguous devices and disputed
negatives. Mark tablets, gloves, reflective clothing, tools and industrial
equipment as hard negatives only after reviewing the entire crop for phones.
Annotate phone presence and observable handset use independently. Record
video-relative intervals and the temporary in-recording track for use events.
