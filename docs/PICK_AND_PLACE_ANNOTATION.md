# Phase 2 pick-and-place annotation guide

Use one fixed camera at one assembly workstation. Select a view where the source area, component,
operator's hand, and destination are visible. The source or destination can be a defined area of a workbench.
Follow one component and one operator through
the clip. Use authorized footage, identify clips by their camera and workstation IDs, and keep real
recordings and labels in access-controlled local storage.

## Label the visible action

| Action | Start frame | End frame |
| --- | --- | --- |
| `pick` | First visible contact in the grasp that lifts the component from the source area. | First frame where the component is clear of the source and visibly moves with the hand. |
| `place` | First frame where the held component enters the destination area. | First frame where the hand releases the component in the destination. Confirm that the component stays there through the next usable sample. |

Review the frames before and after each boundary. Label the contact that leads to the lift and the
release that leaves the component in the destination. A reach that ends with the component still in the
source area, waiting at the station, and ordinary movement outside the interaction are examples of visible
background. Record a clear pick even if its later place is unscorable. This first replay scope ties
each place to a visible pick and a continuous transfer of the same component.

Mark the affected span `unscored` when blur, occlusion, a clip boundary, or competing hands prevent
you from establishing a required cue. Use the reason to describe what was obscured. Treat time
with a clear view and no labeled activity as background. Keep this distinction when evaluating
future predictions so obscured footage does not count as a known negative.

## Record the labels

Use video-relative seconds from the first frame of the clip. Record the actual visible boundaries
without padding for playback. Single-frame unscored spans have equal start and end times. Keep
the original labels when replaying a downsampled clip and compare them on the same time base.

Write one JSON file per clip using the format in the
[real-video reference labels](../tests/fixtures/phase2/assembly_labels.json). The file has
`schema_version`, `clip_id`, `camera_id`, `workstation_id`, `activities`, and `unscored` fields. Each
activity has `action`, `start_video_time_s`, and `end_video_time_s`. Each unscored span has the same
time fields and a short `reason`. Use empty arrays when there are no entries. This format is for
Phase 2 replay labels. The Phase 1 `lumen eval report --events-gt` input remains the format in the
[event annotation guide](ANNOTATION_GUIDELINES.md).

When preparing a pilot split, keep every clip from the same recording session in one split. Have
a second reviewer check a sample of positive and background intervals, then reconcile differences
in action and boundary labels before scoring.

## Run the offline replay

```powershell
lumen eval pick-and-place `
  --observations tests/fixtures/phase2/assembly_observations.json `
  --labels tests/fixtures/phase2/assembly_labels.json
.venv\Scripts\python.exe -m pytest -q tests/test_pick_and_place_replay.py
```

The file replays [observations annotated from footage](../tests/fixtures/phase2/assembly_observations.json)
at 5 FPS. Each sample records the component region (`source`, `transfer`, or `fixture`, which means
the destination area) and visible hand contact. Supply one row per sample, with `null` for an
unobservable field and strictly increasing `video_time_s`. The command matches candidates to
labels of the same action one-to-one by temporal intersection over union. Its default threshold is
0.30. Candidates wholly inside an unscored span are reported separately.

## First real-data benchmark

The source is `03_noglove_cam2_720.mp4` (1280 × 720, 60 FPS) from Jiayun Zhang, Petr Byvshev, and
Yu Xiao, [A video dataset for wooden box assembly](https://doi.org/10.5281/zenodo.4047982), v2,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). MD5 `0f594fe9cebc2e45f454aa9bc65b7aff`.
The recording stays in `data/external/phase2/wooden-box/`. The publisher's CSV labels nine workflow
steps. Lumen's files add a manual 10 FPS boundary review and a 5 FPS hand-contact and component-region
trace for one panel transfer within step 2, from 46.0 to 50.6 seconds on the source video timeline.

| Action | Manual reference | Replay result |
| --- | --- | --- |
| Pick | 46.50–46.90 s | 46.60–47.00 s |
| Place | 48.40–49.90 s | 48.40–50.00 s |

Both actions matched. This measures replay timing on manually supplied observations from one cycle.
Camera-level detection and generalization require a separate evaluation.

For factory coverage, [CarDA](https://doi.org/10.5281/zenodo.14644367) supplies RGB videos of car-door
assembly and timed workflow subgoals. The WS30 subset A archive is in `data/external/phase2/carda/`.
In the two views inspected for take `xsens_002`, the door and operator occluded contact during much
of the assembly, and some reaches went outside the frame. Use those views to test abstention.
Confirm contact visibility from the camera before selecting a production workstation view.

## Track the panel from video

The single-box experiment uses SAM 2.1 Tiny with one manual box on the first frame of the
46.0–50.6 second window. Supply a compatible local checkpoint such as `sam2.1_t.pt`. The command
emits per-frame boxes in native pixels and keeps source-video timestamps. See the
[SAM 2 video tracking documentation](https://docs.ultralytics.com/models/sam-2/#segment-video-and-track-objects).

```powershell
lumen eval track-component `
  --video data/external/phase2/wooden-box/03_noglove_cam2_720.mp4 `
  --weights models/sam2.1_t.pt --bbox 650 432 794 520 `
  --start 46 --end 50.6 --fps 10 --device 0
```

SAM returned a panel box on all 47 samples. Visual checks of nine masks covered the resting
panel, rotation during transfer, and rest at the destination. An OpenCV MIL tracker initialized
near the same panel stayed near the source after the panel moved. Lumen's existing YOLO pose
checkpoint returned both wrist keypoints above 0.50 confidence on all 47 samples. Wrist confidence
measures the model's keypoint estimate. Release and physical contact still use manual observations
in the scored replay.

## Automatic detection trial across sessions

Use `--pose-weights` to add the distance from the nearest visible wrist to the SAM mask contour.
Use `--outline` to save mask polygons for visual review. `detect-pick-and-place` infers pickup from
movement away from the first tracked position while a wrist is near. It infers placement when the
part reaches the configured destination, stays there, and wrist distance increases. These cues are
proxies for physical contact and release. Each run covers one prompted panel in a bounded window
with a manually chosen first-frame prompt and destination rectangle.

The two development recordings were `03_noglove_cam2_720.mp4` and `04_glove_cam2_720.mp4`.
The first held-out test used `01_glove_cam2_720.mp4` with a box prompt. The second held-out test used
`05_glove_cam2_720.mp4` with a box and foreground/background points chosen on the first frame.
Both reference files were labeled from RGB before their test runs. Detection thresholds stayed
fixed for those tests. The same dataset and license above cover all four recordings.

| Recording | Pick | Place | What happened |
| --- | --- | --- | --- |
| 03, development | Matched | Matched | Panel remained visible from pickup through release. |
| 04, development | Pickup unscored because of blur | Missed | Mask disappeared near release when the panel was partly outside the frame. |
| 01, held out, box only | Matched | Missed | SAM switched from the panel to a hand. |
| 05, held out, box and points | Missed | Missed | The mask followed the workbench surface after the panel was lifted. A zero-length pickup candidate counted as a false positive. |

A diagnostic rerun on `01` with a panel point and a glove exclusion point recovered the place
match. Its release was 0.70 s early and its pick missed the temporal IoU threshold. Keep the
diagnostic separate from the two held-out results. Mask counts are not an identity check. Session
`01` returned masks on all 51 samples even when tracking the wrong object.

Reproduce the original `01` test on the verified release video:

```powershell
lumen eval track-component `
  --video data/external/phase2/wooden-box/01_glove_cam2_720.mp4 `
  --weights models/sam2.1_t.pt --pose-weights yolo11n-pose.pt --outline `
  --bbox 744 405 870 477 --start 58 --end 63 --fps 10 --device 0 `
  | Set-Content -Encoding utf8 data/external/phase2/wooden-box/01-panel-track.json
lumen eval detect-pick-and-place `
  --track data/external/phase2/wooden-box/01-panel-track.json `
  --destination 670 615 955 720 `
  --labels tests/fixtures/phase2/assembly_01_holdout_labels.json
```

To reproduce the diagnostic, add `--foreground 802 447 --background 837 422` to the tracking
command and save the result to a different file. The offline tests replay compact versions of
the original `01` and `03` tracks. Full SAM outlines and source recordings stay in
`data/external/phase2/wooden-box/`.

The local `data/labels/phase2/assembly-panel-coco.json` export contains 10 visually checked SAM
outlines and their corresponding RGB frames. Seven come from development recordings `03` and `04`.
Three come from the `01` diagnostic and are marked `holdout_diagnostic` to keep them out of training.

## Trained panel detector

Train a single-class YOLO11n segmentation model from the reviewed development masks in recordings
`03` and `04`. The dataset builder takes the seven development COCO masks first and uses the
reviewed SAM outlines for additional frames. The training split has 70 panel images, including
alternate crops, 11 glove crops, and 13 bare tabletop crops. The hard negatives have empty labels.
Five other frames from the same two recordings serve as development validation. Recordings `01`,
`05`, `08`, and `09` stay outside both splits. The clips come from the same
[wooden box assembly dataset](https://doi.org/10.5281/zenodo.4047982).

With the development recordings, their SAM track JSON files with outlines, the COCO file, and a
local YOLO11n segmentation checkpoint in place, run the following from the repository root.
The preparation command expects a new or empty output directory. The reported run used
Ultralytics 8.4.220 and CUDA.

```powershell
.venv\Scripts\python.exe scripts/prepare_panel_training.py --output data/labels/phase2/panel-detector-v1
$train = Join-Path $PWD outputs/phase2-panel-training
.venv\Scripts\yolo.exe segment train model=models/yolo11n-seg.pt `
  data=data/labels/phase2/panel-detector-v1/dataset.yaml epochs=35 batch=6 imgsz=640 `
  device=0 workers=0 amp=False seed=17 mosaic=0.25 close_mosaic=8 mixup=0.0 `
  fliplr=0.5 patience=0 project=$train name=panel-v1 plots=False
Copy-Item (Join-Path $train panel-v1/weights/last.pt) models/phase2-panel-v1.pt
```

`track-panel` runs the trained detector on each sampled frame. Give it the source region in native
pixels to acquire the panel. It follows nearby detections and emits an empty row when the panel is
missing. The event scorer uses the destination rectangle, panel motion, and wrist-to-mask distance.
For a learned track it can also use a sustained increase from the recent wrist distance as a
release cue. Add `--absolute-release` to replay the original wrist cutoff.

Reproduce the fresh session `08` evaluation using the local epoch-35 checkpoint and the labels
written from the source video before inference.

```powershell
lumen eval track-panel `
  --video data/external/phase2/wooden-box/08_noglove_cam2_720.mp4 `
  --weights models/phase2-panel-v1.pt --pose-weights yolo11n-pose.pt --outline `
  --source 395 550 645 720 --start 0.2 --end 3.8 --fps 10 --device 0 `
  | Set-Content -Encoding utf8 outputs/phase2-panel-training/panel-v1-holdout08-track.json
lumen eval detect-pick-and-place `
  --track outputs/phase2-panel-training/panel-v1-holdout08-track.json `
  --destination 600 460 790 590 `
  --labels tests/fixtures/phase2/assembly_08_holdout_labels.json
```

| Recording and run | Pick | Place | Observation |
| --- | --- | --- | --- |
| `09`, first held-out check with original release cutoff | Matched at 10.50–10.80 s | Missed | The mask followed the panel through release. The wrist stayed within the fixed distance cutoff. |
| `09`, diagnostic replay after adjusting the release cue | Matched at 10.50–10.80 s | Matched at 11.80–12.90 s | Place ended at the reference release and started 0.10 s late. |
| `08`, fresh held-out check with the updated release cue | Missed reference 0.80–1.50 s | Missed reference 1.90–3.00 s | One of the two empty samples fell at lift-off. The scorer emitted a zero-length pick at 1.60 s. At release the panel mask extended beyond the visible panel, and the wrist-distance cue stayed below the release threshold. |
| `01`, repeat of the earlier gloved failure | Missed | Missed | The detector found the panel during transfer but stopped returning it by release. |

Matches use the 0.30 temporal IoU threshold. These checks each cover one annotated transfer on the
same physical bench, with a configured source, destination, and time window.
In a diagnostic pass on the same sampled `08` frames, the candidate at lift-off scored 0.081,
below the 0.25 confidence cutoff used in the held-out run.
