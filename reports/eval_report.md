# Lumen evaluation report

This report is generated from local run artifacts. It is a measurement aid, not a claim that the system is safe or accurate in production.

## Run

| Field | Value |
| --- | --- |
| Run id | demo |
| Run directory | outputs/demo |
| Camera | demo-cam |
| Video | source.mp4 |
| Status | completed |
| Started | 2026-11-29T16:44:08.551650+00:00 |
| Finished | 2026-11-29T16:44:09.033688+00:00 |
| Duration | 24.00 s |
| Processed frames | 120 |
| Target FPS | 5.00 |
| Source FPS | 10.00 |
| Timestamp source | synthetic |
| Config hash | 76075042be5e595741155d8c938fd5be9d85654f8d1a8e008e6266dea12819cc |
| Git commit | 7347aca361453ea71a7d0e9c6ce86ba03c31384e |
| Lumen version | 0.1.0 |
| Device | cpu |
| Models | fake-detector 1.0 (fake); fake-tracker 1.0 (fake); fake-pose 1.0 (fake) |

## Evaluation inputs

| Input | Path |
| --- | --- |
| COCO detection ground truth | n/a |
| MOT tracking ground truth | n/a |
| Event ground truth | data/annotations/demo_events.json |
| Frames | frames.jsonl |
| Detections | detections.jsonl |
| Events | events.jsonl |

## Detection

Not evaluated: no COCO ground truth was supplied. Pass `--coco-gt` to evaluate `detections.jsonl`.

## Tracking

Not evaluated: no MOT ground truth was supplied. Pass `--mot-gt` to evaluate tracked person boxes.

## Events

One-to-one greedy matching per event type by temporal IoU, with zone/workstation scope when the label declares it (minimum IoU 0.30). Delay is candidate start minus labeled start; positive means late.

| Event type | GT | Pred | TP | FP | FN | Precision | Recall | F1 | FP/hour | Mean delay s | Max delay s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zone_entry | 1 | 1 | 1 | 0 | 0 | 100.0% | 100.0% | 1.000 | 0.00 | 0.00 | 0.00 |
| possible_phone_use | 1 | 1 | 1 | 0 | 0 | 100.0% | 100.0% | 1.000 | 0.00 | 0.00 | 0.00 |
| unexpected_absence | 1 | 1 | 1 | 0 | 0 | 100.0% | 100.0% | 1.000 | 0.00 | 0.00 | 0.00 |
| inactivity_candidate | 0 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0.00 | n/a | n/a |
| all | 3 | 3 | 3 | 0 | 0 | 100.0% | 100.0% | 1.000 | 0.00 | 0.00 | 0.00 |

## Runtime

Wall-clock throughput includes model loading and evidence encoding; per-frame latency covers perception work only.

| Metric | Value |
| --- | --- |
| Processed frames | 120 |
| Wall-clock duration | 0.48 s |
| Processing FPS | 248.94 |
| Frame processing latency | p50 0.11 ms / p95 0.19 ms (120 samples) |
| Peak process RSS | 151.8 MB |
| detector latency | p50 0.04 ms / p95 0.06 ms (120 samples) |
| pose latency | p50 0.05 ms / p95 0.10 ms (120 samples) |
| tracker latency | p50 0.02 ms / p95 0.03 ms (120 samples) |

## Review precision

Not requested. Run `lumen eval reviews` or pass `--include-reviews` to include confirmed/dismissed precision for this run.

## Limitations

- Synthetic, fixture, or demo data is not evidence of field accuracy. A real pilot clip and independent labels are still required.
- Detection AP is a compact 101-point evaluator, not pycocotools; tracking uses compact CLEAR MOT and HOTA, not TrackEval or motmetrics.
- Event matching is temporal and scope-based. It does not prove that a candidate has the same cause as a labeled interval.
- Confidence values are detection/rule aggregates, not calibrated probabilities.
- Runtime numbers depend on hardware, model files, codecs, and background load.
- These metrics describe temporary tracks and candidate events. They are never worker scores, intent, or productivity measures.

## Reproduce

```powershell
lumen eval report --run-dir outputs/demo --events-gt data/annotations/demo_events.json --out reports/eval_report.md
lumen eval reviews --run-id demo
```
