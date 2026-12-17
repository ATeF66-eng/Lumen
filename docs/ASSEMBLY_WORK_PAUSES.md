# Assembly workstation pause pilot

## Run all visible person tracks with Phase 1

In **Upload & Run**, choose the Phase 1 YAML and set **Worker activity** to **Enabled**.
For `gm3.mp4`, use `configs/gm3_combined.yaml` and keep its zones and workstation.
**Latest Run Results** and **Detection & Tracking** show the sampled motion states of every
track. In **Events & Review**, select **Work pause** to inspect the candidate intervals and
evidence clips from the same run.

Enable `events.work_pause` with pose and a target sampling rate of at least 4 FPS. The same
`lumen run` invocation detects people and phones. It checks every temporary person track from
Phase 1 with motion cues from the body, both wrists, and the image around each wrist. The combined
mode uses a local hand area for each person, so it can run without a shared work-surface polygon.
Phone candidates use Phase 1's existing confirmation independently of the pause rule.

On the annotated video, amber marks low motion and shows its duration. A pause candidate is
labeled when the track reaches the configured threshold. Blue marks a phone associated by Phase
1, and raw detections are labeled “Possible phone.” Motion can be unknown when the tracking or
wrist evidence is insufficient, or when the fixed-camera check fails. Known allowed waits in
configured workstations suppress pause candidates.

```powershell
$out = Join-Path $PWD outputs/gm3-all-features
$env:LUMEN_DATABASE_URL = "sqlite:///$($out.Replace('\', '/'))/lumen.db"
.venv\Scripts\lumen.exe run --video data/workers/gm3.mp4 --camera-id gm3 `
  --config configs/gm3_combined.yaml --output-dir $out
```

Review the candidates in **Events & Review** using the run's local database. The run
directory contains `annotated.mp4`, `events.jsonl`, and `work_pauses.jsonl`. The latter records
motion and pause status for each observed track, including tracks with zero candidates.

The GM3 configuration also enables helmet and vest detection, normal and restricted zones,
workstation monitoring, and the original prolonged-inactivity rule. The two GM3 polygons are
image-space estimates for recorded-video review. Set a verified site occupancy schedule and
recording clock before evaluating unexpected absence. Use a longer clip with an eligible
60-second low-movement interval to verify a positive prolonged-inactivity event.

## Single-workstation replay

Use a fixed camera at one bench with one operator in view. Mark the work surface with a polygon
and mark the area where the operator's shoulders appear with a rectangle. Use native video
coordinates. The pilot samples the wrists and changes on the work surface roughly half a second
apart. Motion near the work surface or enough change on the surface counts as visible activity.
Both wrists must be visible in the compared frames before low motion can count toward a pause.
When the view is ambiguous, the sample is unknown. A short unknown gap can be bridged, but its
time does not count toward the minimum observed pause.

Limit the replay to a window where work is expected. Add known break or machine-wait intervals to
`allowed_waits` in the bench configuration using source-video seconds. Each interval has
`start_s`, `end_s`, and an optional `note`. An allowed wait resets the candidate timer. Reference
labels are used only for scoring and the comparison video. They never suppress detections.

## Label and score a recording

Label the observable interval from when handling stops to when it resumes. Treat pressing a part,
using a tool, and other visible work as active even if the wrists barely move. Mark known expected
waits in `normal_waits` and obstructed intervals in `unscored`. Pause candidates fully within an
unscored span are omitted from the match counts. Use separate recordings for calibration and
testing, label the test video before inference, and match each candidate to at most one labeled
pause using 0.30 temporal intersection over union.

The pilot used session `03` for calibration and a 66-second window of separate session `02` for the
test. Both were filmed at the same wooden-box bench. The wrist threshold was 22 native pixels,
the work-surface threshold was 6% changed pixels, and the minimum observed pause was two seconds.
The bench polygons were configured for each framing. The publisher's workflow timestamps help
locate stages and the manual pause labels come from direct review of the footage.
[Zhang, Byvshev, and Xiao, A video dataset for wooden box assembly, CC BY 4.0](https://doi.org/10.5281/zenodo.4047982)

Session `02` matched its one labeled pause and produced seven false positives. The reference pause
was 661.85–667.25 s. The detector reported 662.00–667.00 s and crossed its alert threshold at
664.00 s. Low-motion work, including holding pressure on the lid and fine work with a small tool,
caused false alerts. The recording supplies no machine-wait or break log. The result measures
visible pauses on one clip and does not establish the cause of the pause.

## Run the pilot and review events

From the repository root, place the recording in `data/external/phase2/wooden-box/` and a local
COCO pose checkpoint at `yolo11n-pose.pt`. The verified MD5 of the source recording is
`8ee53ccc9c4d92f48f1bdc1af1c2e533`.

```powershell
.venv\Scripts\lumen.exe eval work-pauses `
  --video data/external/phase2/wooden-box/02_noglove_cam2_720.mp4 `
  --config tests/fixtures/phase2/assembly_pause_bench_02.json `
  --pose-weights yolo11n-pose.pt --start 613 --end 679 --fps 6 --device 0 `
  --labels tests/fixtures/phase2/assembly_pause_02_holdout_labels.json `
  --report outputs/phase2-work-pauses/02-final-report.json `
  --review-video outputs/phase2-work-pauses/02-assembly-pauses.mp4 `
  --review-dir outputs/phase2-work-pauses/local-review
```

The video shows source time, the work surface, wrist points, detected pauses in amber, and manual
pause labels in green. A white dot on the amber lane marks when each alert threshold was reached.
The JSON records motion and visibility per sample and the event matches.

`--review-dir` creates an isolated SQLite review database and evidence clips for the candidates.
Each clip uses source times and includes surrounding context. To open the saved run in
**Events & Review**, start the dashboard with that database and select the run printed by the CLI.

```powershell
$reviewDb = (Resolve-Path outputs/phase2-work-pauses/local-review/lumen.db).Path.Replace('\', '/')
$env:LUMEN_DATABASE_URL = "sqlite:///$reviewDb"
.venv\Scripts\lumen.exe dashboard
```
