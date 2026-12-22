# Recorded safety-rule validation

## Judges rehearsal on recorded footage

With the pilot database and output environment configured, run
`python scripts/run_judges_rehearsal.py --footage-root D:\lumen`. Open the two resulting runs in
**Events & Review** and use the event-type filter to choose an evidence clip.

- `data/workingzone/full.mp4` demonstrates normal entry and a visible vacancy. The source has no
  verified recording clock, so the replay uses an illustrative 60-second shift schedule and a
  five-second absence threshold. Present the vacancy under that configured schedule.
- `data/raw/mendeley/safe/4_tr6.mp4` demonstrates entry into a polygon designated as restricted
  for the rehearsal and low movement at the seated operator's workstation. The four-second
  motion window uses a threshold of 0.03 person-heights per second for this demonstration.
  Show the event as a low-movement observation for human review.

## Four-model Windows check

The full safety configuration processed the 40-second `data/workingzone/full.mp4` recording on
CUDA using the existing `cam01` polygon and the two intervals in
`data/annotations/cam01_workingzone_events.json`. Both zone-entry candidates matched their labels
at a minimum temporal intersection over union of 0.30. Both had evidence references. This
recording supplies one camera and two positive zone-entry labels. Site-wide precision, missed
events, false alerts per camera-hour, and sustained multi-camera throughput require separate
measurements from representative labeled shifts.

## Shared-platform review catalog

The authenticated review catalog inspected on December 17, 2026 contained five completed runs.

| Run | Provenance | Candidates |
| --- | --- | ---: |
| `demo` | Illustrative animation, fake detector, tracker, and pose | 3 |
| `run_20261216T042617Z_a4072486` | Fake-backend smoke test | 0 |
| `run_20261216T043232Z_b859b45f` | Fake-backend webcam test | 0 |
| `run_20261216T064412Z_45e92464` | YOLO11, ByteTrack, and YOLO11 pose on recorded video | 0 |
| `run_20261216T070220Z_d81753a2` | YOLO11, ByteTrack, and YOLO11 pose on recorded video | 0 |

All four `cam01` runs had zero candidates. Two used the real models. Their saved configuration had no zone polygons or workstation profiles, so both entry rules and the absence rule skipped evaluation for missing context. Inactivity and PPE were disabled. Phone-use evaluation ran with partial coverage and yielded zero usable phone detections, zero wrist associations, and zero matches in both runs. The earlier real-model run also recorded divergent video timing. Zero candidates do not establish complete safety-rule coverage.

## Reproduce an entry-rule evaluation with recorded footage

Use an approved recording in an isolated local workspace. This procedure processes the video and writes a new artifact directory. It was documented without executing a new analysis on the review data.

1. Use the source for one of the real-model runs above. The shorter source is the original uploaded clip ending in `6921181-hd_1280_720_24fps.mp4`. Use its native 1280×720 frame. In Draw Zones, define an enabled zone for `cam01` where a visible, consistently tracked person actually crosses into the area and remains inside for at least three sampled frames. Enable entry observations for the zone. Save its validated YAML in the isolated workspace as `zones.yaml`. Do not use the repository's sample polygons as site geometry.
2. Copy `configs/default.yaml` to `profile.yaml` in that workspace. For this controlled entry-rule check, retain real YOLO11 person detection, ByteTrack, YOLO11 pose, and the profile's head blur to exercise the renderer. Head blur is outside the local Windows MVP acceptance criteria. Apply the following settings to the copy. Keep the checked-in entry debounce and sampling rate. Resolve the detector and pose weights to the locally approved checkpoints.

   ```yaml
   context:
     zones_file: zones.yaml
     workstation_files: []
   output:
     write_db: false
     write_jsonl: true
   events:
     zone_entry:
       enabled: true
       debounce_frames: 3
     restricted_zone_entry:
       enabled: false
     possible_phone_use:
       enabled: false
     unexpected_absence:
       enabled: false
     inactivity_candidate:
       enabled: false
     possible_missing_ppe:
       enabled: false
   ```

3. With `source_video` and `validation_dir` set to absolute local paths, run these commands from the repository. Use a new path for `recorded-entry-check`.

   ```bash
   LUMEN_DEMO_MODE=normal .venv/bin/lumen validate-config "$validation_dir/profile.yaml"
   LUMEN_DEMO_MODE=normal .venv/bin/lumen run \
     --video "$source_video" --camera-id cam01 \
     --config "$validation_dir/profile.yaml" \
     --output-dir "$validation_dir/recorded-entry-check"
   ```

4. Inspect the output. In `manifest.json`, check the model backends and the zone-entry rule's readiness, evaluation, and candidate count. Compare any `events.jsonl` entries and evidence against the original crossing. If the run emits zero candidates, inspect whether the same temporary track reached the polygon for the required consecutive samples. Keep all emitted candidates subject to human review.

## Reproduce the existing CUDA verification

Use the 640×360 `solutions_ci_demo.mp4` test recording and a local directory containing the YOLO11 detection and pose checkpoints. This test uses a temporary repository and a test-only polygon. It checks tracked detections, head blur, finalized entry candidates, and evidence delivery.

```bash
LUMEN_TEST_LIVE_CUDA_VIDEO="/absolute/path/to/solutions_ci_demo.mp4" \
LUMEN_TEST_LIVE_WEIGHTS="/absolute/path/to/local-model-weights" \
.venv/bin/pytest -q tests/test_live_cuda_integration.py
```

See the prerequisites in [Live AI detection](LIVE_MONITORING.md) and the assertions in [the CUDA integration test](../tests/test_live_cuda_integration.py). Qualifying crossings in the two review recordings remain to be validated.
