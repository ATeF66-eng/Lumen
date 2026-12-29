# Live AI detection

> **Current enforced status (commit `cb4ada6`, pending owner decisions `D1`–`D11`):**
> **Factory live capture is not approved.** Under `Settings.privacy_locked`
> (`LUMEN_DEPLOYMENT_PROFILE=production`/`container`, or `local` with
> `LUMEN_ALLOW_HEAD_BLUR_DISABLE` locking blur):
> - `CameraCapture` (V4L2), `UsbCapture` (DirectShow), `StreamReader` (RTSP/file), and
>   `live_worker` preflight refuse non-synthetic capture before opening the device/stream.
> - API `/live/*` returns `404` before auth when `LUMEN_LIVE_INGESTION_ENABLED` is off at startup
>   (router not mounted); when mounted, authentication and worker-key validation run before privacy
>   checks (`401` unauthenticated, `403` unauthorized/non-mapped key, then `404` when
>   `privacy_locked` or live ingestion is disabled). Recorded operational playback is withheld by
>   `evidence_media`.
> - `live_worker --api-url` HTTP persistence, dashboard `live_media` proxying, and native network
>   decoding additionally require `LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER=1` in unlocked `local`
>   `normal` mode (never active under `production`, `container`, `public`, or blur-locked hosts).
>
> **How to read this document:** The setup instructions and December 16, 2026 engineering report /
> rate experiment below preserve **historical local/lab development behavior** prior to `cb4ada6`.
> Hybrid V4L2 + Compose live monitoring with bounded spool quotas and interval coverage records
> remains a **proposed future pilot capability** (M2–M6), contingent on signed approvals `D1`–`D11`.
> In particular, `D11` requires selecting the exact release SHA (for example, resolving any
> comparison against `dashboard-primary` before crediting unmerged changes) and rerunning the
> applicable acceptance gates on that selected SHA. No factory approval is implied.

The host worker architecture reads one V4L2 camera on CUDA and sends annotated MJPEG to the HTTPS Dashboard. Live Monitoring uses the same detector, tracker, pose pipeline, safety rules, and privacy settings as recorded ingestion. The worker keeps one capture frame and one rendered JPEG in memory for streaming. Live run segments cap the lifetime of rule, motion, and track state, and track IDs may change at a segment boundary.

This guide covers the V4L2 worker. The [local Windows USB pilot](DEPLOYMENT.md#windows-camera-pilot-on-the-shared-platform)
(historical local development profile, rejected under `privacy_locked`) used DirectShow, loaded the dedicated phone and PPE models alongside people and pose, and showed
unconfirmed phone detections as **Phone candidates**. Earlier MVP notes left head blur off in that local pilot;
current locked deployments (`Settings.privacy_locked`) and pipeline profile [`configs/pilot_candidate.yaml`](../configs/pilot_candidate.yaml) enforce head blur on both annotated video and evidence (media playback withholding is controlled independently by deployment/application settings and route-level policies, not by selecting the candidate profile alone). The V4L2 setup below uses the standard CLI profile,
which enables head blur.

## Local setup (historical / unlocked local lab only)

1. Stage YOLO weights outside the checkout. For local review, copy `/app/yolo11n.pt` and `/app/yolo11n-pose.pt` from the Dashboard container with `docker cp` and compare the host and container SHA-256 hashes.
2. Leave scrcpy running as the V4L2 producer. Stop any other capture client before starting the worker. Use an HTTPS review origin and a private host interface reachable by the Dashboard container.
3. In unlocked `local` `normal` mode only, set `LUMEN_DASHBOARD_LIVE_STREAM_ENABLED=true`, `LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER=1`, and `LUMEN_LIVE_STREAM_UPSTREAM_URL` on the Dashboard. Provide the same random `LUMEN_LIVE_STREAM_UPSTREAM_TOKEN` to the Dashboard and worker from protected local configuration. Open **Live Monitoring** using an account with `runs:read`.
4. Start the worker with the host environment and local weights (blocked when `privacy_locked` or `LUMEN_ALLOW_HEAD_BLUR_DISABLE=0`).

   ```bash
   LUMEN_DEMO_MODE=normal .venv/bin/python -m lumen.live_worker \
     --config configs/default.yaml --camera /dev/video10 --bind <private-host-ip>
   ```

5. To persist runs and evidence in unlocked `local` lab testing, set `LUMEN_LIVE_INGESTION_ENABLED=true` on the API and worker, set `LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER=1` on the worker, pass the authenticated HTTPS origin with `--api-url`, and supply a scoped user API key through `LUMEN_LIVE_WORKER_API_KEY`. Issue that key to a dedicated service user with only `runs:write`. On the API, set `LUMEN_LIVE_WORKER_CAMERA_KEYS` to a JSON object mapping each authorized key ID to its camera ID (mapped keys are restricted exclusively to `/live/*` and denied elsewhere with `403`; on mounted `/live/*` routes, auth and worker-key checks run before `404` privacy/ingestion checks). Use `--api-ca` for a privately issued HTTPS certificate. SIGINT closes the segment and releases the camera.

### Live ingestion HTTP status codes (`/live/runs/{id}/start`, `/events`, `/finish`)

- `401` / `403` / `404`: Missing/invalid credentials (`401`), unauthorized or non-mapped worker key (`403`), or unmounted router / `privacy_locked` / live ingestion disabled (`404`).
- `408` / `413` / `409`: Body read timeout (`408`), payload over size limit (`413`: 2 MiB manifest, 32 MiB event), or symlinked/conflicting run ID or worker key (`409`).
- `422`: Invalid run ID, manifest, event schema, unsupported MP4/JPEG, or invalid/corrupt media content.
- `503` (transient/infrastructure unavailability, distinct from `422`): Returned on `/live/runs/{id}/events` for missing or unavailable `ffprobe`/`ffmpeg`, validation `subprocess.TimeoutExpired`, staging/storage `OSError`, and a busy validation concurrency slot (`_upload_slots`, capacity 2), and on `/start`, `/events`, and `/finish` (including ownership lookups) for database persistence unavailability (`SQLAlchemyError`/`StorageError`).

For a controlled live rate trial, add `--live-target-fps 6`, `--live-target-fps 10`, or `--live-target-fps 12` to the worker command. Restart the worker without the flag to return to the rate in its YAML profile. Use the same camera profile and weights throughout a comparison.

Engine candidates start pending human review. Camera context and rule settings determine which candidates can be emitted. Calibrate zone polygons at the native capture resolution before enabling zone rules. The worker keeps pending deliveries in a per-device spool next to the configured weights directory and resumes them after a restart.

Live Monitoring refreshes the latest eight persisted candidates every ten seconds and links each one to Events & Review. An alert appears after its rule closes and evidence finishes encoding, or when the worker finalizes the segment. Review updates appear in the same row. Live alerts are delivered in-app. Camera viewing and applicable rule evaluation can continue with persistence off.

One background delivery thread retries failed uploads with backoff and removes a segment after the API acknowledges its final manifest. Keep the spool on persistent, access-controlled storage with enough capacity for an outage. The live pipeline limits concurrent clip recording to two. A candidate can arrive without a clip when both recorders are occupied.

## Live metrics

Add `--live-metrics` at a controlled worker restart. The worker logs a `live_metrics` JSON record about every 10 seconds, including across segment boundaries and during camera outages. On shutdown it emits a final partial window if it has observations. The flag defaults to off.

| Counters | Meaning |
| --- | --- |
| `camera_reads_ok`, `camera_reads_failed`, `camera_open_failures` | Successful and failed read attempts, plus attempts with a closed device or invalid reported FPS before any read. |
| `sampled_frames`, `jpeg_publications` | Frame samples received by the pipeline and JPEGs published to the worker buffer. Divide each count by `window_s` to get its rate. |
| `detector_calls`, `detector_inference_calls`, `usable_detections` | Primary detector invocations, completed calls that ran YOLO, and boxes retained after geometry, confidence, person and edge filtering before tracking. A valid empty result contributes zero boxes. |
| `pose_estimator_calls`, `pose_inference_calls` | Pose estimator invocations and completed invocations that ran the pose model. |

Timing summaries use wall-clock milliseconds. `yolo_detector` and `pose_estimator` cover calls that executed the corresponding model, including backend pre- and postprocessing. `pose_estimator_skipped` measures calls that returned without running pose. `tracking` includes the tracker update and tracking bookkeeping. `phone` and `ppe` report their existing stage timers when those stages run.

`rule_evidence` covers per-frame rule evaluation and synchronous evidence handling, including the time to offer a candidate to the delivery queue. `rule_evidence_finalize` covers segment-end rule and evidence finalization. `annotation` includes the configured privacy blur. `jpeg_resize` and `jpeg_encode` measure the output resize and OpenCV encoding separately. `capture_to_jpeg` runs from the host timestamp immediately after a camera read to publication in the worker's JPEG buffer.

Each timing includes the sample count, P50 (median), mean and maximum. P95 uses nearest rank and requires at least 20 samples. Unavailable statistics are `null`. Each stage keeps at most 2,048 durations per window and reports any evictions as `dropped`. If evictions occur, the timing summary describes the retained samples. Counters and timings are attributed when recorded, so a stage in flight can span adjacent windows.

### Controlled comparison at 10 FPS

1. Keep scrcpy running. Stop the existing worker before starting any trial worker. Use the Galaxy A15, `/dev/video10`, RTX 4060 Laptop GPU, and the audited worker command and configuration at 10 FPS.
2. Run consecutive trials with metrics off and on. After warm-up, collect at least 125 seconds per trial to cover multiple segments. Use the same scene, viewer load and evidence configuration for each pair. Include a matched pair with a consistently tracked person to exercise pose.
3. Compare annotated JPEG FPS, worker CPU as a percentage of one logical core, and mean RSS with the verified audit baseline of 10.03 FPS, 48.2%, and 2.46 GiB. Use the off/on pair to estimate instrumentation overhead. Compare publication gaps and the existing capture-to-JPEG mean in both trials. In the enabled trial, use stage P50 and P95 with their sample counts, plus capture-to-JPEG P95 and max, to locate the slow path.

These logs do not measure sensor or scrcpy transport delay before the host read, GPU-only kernel time, background evidence upload latency, or viewer delivery, decode, and display latency.

## December 16, 2026 engineering report

| Stage | Files and decisions | Commands and observed results |
| --- | --- | --- |
| Repository and runtime | Preserved the existing working tree, review volume, accounts, and fixtures. | `git status`, `docker inspect`, `fuser`, and `nvidia-smi` confirmed the review services, scrcpy producer, previous reader, and RTX 4060 Laptop GPU. |
| Weights | Staged the two review-container weights under `~/.cache/lumen/models/`. | `docker cp` and `sha256sum -c` verified both files. Warm inference on `cuda:0` measured 2.23 ms for YOLO11n and 2.71 ms for YOLO11n-pose on the smoke frame. |
| Capture and inference | `ingestion/live.py`, `live_worker.py`, `live_stream.py`, `pipeline/run.py`, and `evidence/clips.py` implement one reader, monotonic timing, bounded frames, segmented runs, and recorder cleanup. | The default profile sustained approximately 5.00 FPS. A local profile matched the 2336×1080 camera and measured 6.00 FPS after warm-up. Most ten-second capture-to-JPEG means were 46–60 ms. At 5 FPS, RSS settled around 2.30 GiB across multiple segments during a 4-minute 40-second run. These latency measurements exclude browser delivery. |
| Authenticated Dashboard | `dashboard/live_media.py`, `camera_wall_media.py`, `compose_app.py`, `registry.py`, and `app_pages/live_monitoring.py` add a session-checked same-origin route and preserve recorded playback. | Chromium showed 1280×592 annotated MJPEG after a proof exchange. Unauthenticated media returned HTTP 401. The external Caddy raw proxy was removed after verification. Its backup is `Caddyfile.before-authenticated-live-stream` beside the external Caddyfile. |
| Incremental storage | `api/live.py`, `api/app.py`, `storage/repository.py`, `config.py`, `compose.yaml`, `deploy/Caddyfile`, `.env.example`, and `pyproject.toml` provide opt-in write authorization, bounded media validation, and idempotent event and run updates. | The isolated HTTPS API observed running and completed states. A CUDA replay generated 14 zone-entry candidates with playable evidence in Events & Review. The review instance streamed with persistence disabled during that initial verification. Existing review volume and fixture runs were preserved. |
| Automated regressions | `test_live_camera.py`, `test_live_cuda_integration.py`, `test_evidence.py`, and `test_compose_deployment.py` cover the new contracts. | Run `.venv/bin/pytest -q` for the general suite. For CUDA, set `LUMEN_TEST_LIVE_CUDA_VIDEO` to the Ultralytics sample and run `.venv/bin/pytest -q tests/test_live_cuda_integration.py`. The initial full sweep reported 1,057 passed and 34 skipped. Its sole failure was the default-off Dashboard copy and passed on retest after the text was restored. The CUDA replay test passed separately with a temporary database and output directory. |
| Physical acceptance | The raw bridge was stopped. scrcpy and the review worker are running as user services. | After a 14-second scrcpy outage, Chromium resumed updating the image on the same authenticated connection. Chromium also decoded existing recorded playback after cutover. The isolated worker exited cleanly on SIGINT and finalized its run. The camera scene was too dark to visually confirm a person box, its track label, or head blur in the physical feed. Temporary IDs and pixel-level blur were verified on the separate CUDA replay. |

The CUDA integration fixture uses real footage and a test-only zone. [Ultralytics sample footage](https://academy.ultralytics.com/courses/train-your-first-yolo/video-inference)

## December 16, 2026 live rate experiment

Each warmed measurement covered 125 seconds on the physical phone camera through scrcpy, the RTX 4060 Laptop GPU, and the existing authenticated HTTPS Dashboard. The live override changed only the inference target in the review profile. The detector and Pose weights, settings, and CUDA FP16 configuration stayed fixed. ByteTrack received one update per analyzed frame. The camera producer and buffered capture path were shared across the trials, and the worker restarted between rates.

| Target | Captured FPS | Inference / JPEG FPS | Capture to JPEG P50 / P95 | Captures skipped for inference | Worker CPU P50 / P95 | Worker RSS P50 / P95 | GPU utilization P50 / P95 | Device VRAM P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 FPS | 30.00 | 6.01 / 6.01 | 33.54 / 56.63 ms | 2,999 | 30.3% / 33.3% | 2,225 / 2,238 MiB | 2% / 3% | 243 MiB |
| 10 FPS | 29.12 | 10.01 / 10.01 | 34.14 / 58.94 ms | 2,389 | 43.1% / 48.3% | 2,382 / 2,434 MiB | 2% / 3% | 243 MiB |
| 12 FPS | 27.24 | 12.01 / 12.01 | 38.73 / 73.12 ms | 1,904 | 58.7% / 64.5% | 2,610 / 2,617 MiB | 4% / 7% | 249 MiB |

CPU percentages use one logical CPU as 100%. Median CPU for scrcpy was 8.8%, 8.8%, and 24.4% in target order. Dashboard CPU was 1.0%, 1.0%, and 4.9%, and Caddy CPU was 0.0%, 0.0%, and 1.0%. Median RSS was 127.2 MiB for scrcpy, 256.4–257.1 MiB for the Dashboard, and 30.2–31.6 MiB for Caddy.

The latest-frame sampler bypassed the captures listed above. Every completed inference published a JPEG. Maximum publication gaps were 181, 233, and 208 ms. Capture age at the sample handoff had P95s of 42, 44, and 58 ms. Worker RSS rose about 14, 6, and 24 MiB between the first and last quarters at the three rates. No camera reconnect occurred within a trial.

The 10 FPS trial improved JPEG throughput by 67% with a 2.31 ms increase in P95. The 12 FPS trial exceeded the 15 ms tail-latency allowance, with a 16.49 ms increase. The physical scene changed during the 12 FPS trial, which included 947 tracked-person frames and 938 frames with Pose results. Both earlier trials had zero tracked-person frames. The 12 FPS timing therefore combines rate and scene changes. All three windows produced zero candidates. The physical profile had no configured zone or workstation context and live persistence was off.

At 600 frames per segment, tracker and rule state reset about every 100, 60, and 50 seconds at the tested rates. ByteTrack's 30-update lost-track buffer spans about 5, 3, and 2.5 seconds. Timestamp-based cooldowns use capture time. Several duration-based rules convert seconds into a nominal-FPS observation streak, so irregular input can change the real time needed to satisfy the streak. Frame-based debounce and hysteresis preserve their configured sample counts. The review worker was restored to 6 FPS after the trials. The higher rates remain opt-in.

An isolated CUDA replay used the same model configuration and two bursts of the same 640×360 person footage around a 34-second vacancy, with a test zone and workstation. Raw YOLO detections matched on every source frame shared by a pair of rates (87 for 6/10, 259 for 6/12, and 174 for 10/12). YOLO and Pose used FP16 at each rate. The replay verified tracked people, Pose results, pixel changes in the blurred head regions, and finalized evidence clips at each rate. The vacancy candidate opened 30.00 seconds after the first vacant sample in each replay. Zone-entry candidates numbered 21, 28, and 28. The first opened after 0.333, 0.200, and 0.167 seconds, respectively. The different sampling timelines produced different candidate streams even with identical detector output on the shared frames. The focused suite, including the isolated live CUDA integration test, passed all 346 tests.

### Browser acceptance

| Target | JPEG parts received per second | Visible pixel changes per second | Browser arrival interval P95 | Host capture to browser JPEG arrival P50 / P95 |
| --- | ---: | ---: | ---: | ---: |
| 6 FPS | 6.02 | 3.30 | 170.2 ms | 35.60 / 57.49 ms |
| 10 FPS | 10.01 | 4.52 | 103.3 ms | 36.85 / 62.52 ms |
| 12 FPS | 12.01 | 12.01 | 89.0 ms | 42.80 / 77.76 ms |

The Dashboard presented 1280×592 MJPEG and returned HTTP 401 without authorization. A render-cycle probe counted changes in the decoded image. Identical-looking frames in the dim 6 and 10 FPS scene reduce that count, and the scene changed at 12 FPS. A second authenticated request counted complete JPEG parts and matched uniquely occurring JPEG digests to host capture timestamps. The arrival percentiles use 503, 668, and 1,502 matches. Capture timestamps start after the host read completes. Browser arrival measures receipt of a complete JPEG. Sensor delay, browser paint, and display scanout were outside these measurements.

In two additional 65-second physical-camera windows, every analyzed frame had a person track and Pose results. A browser probe decoded the independently fetched parts through an HTML image element, then matched those pixels to changes sampled from the Dashboard image during `requestAnimationFrame`.

| Target | JPEG publication FPS | Visible pixel changes per second | Host capture to JPEG P50 / P95 | Host capture to first decoded image observed P50 / P95 |
| --- | ---: | ---: | ---: | ---: |
| 6 FPS | 6.00 | 6.00 | 46.54 / 59.81 ms | 230.89 / 242.53 ms (390 matches) |
| 10 FPS | 10.01 | 10.01 | 47.73 / 61.87 ms | 162.29 / 175.75 ms (651 matches) |

Visible-change interval P95 dropped from 167.1 to 100.5 ms. Median worker CPU rose from 34.3% to 51.8%, and median RSS from 2,371 to 2,518 MiB. Device GPU utilization was 4% at the median for both windows, and device VRAM was 249 MiB. The timing endpoint was a decoded-image observation during a browser rendering callback. Measuring the sensor and screen would require an optical reference.

## Camera-native preview investigation

The V4L2 capture thread already runs independently and owns one latest-frame slot. The live reader samples that slot and uses the host monotonic timestamp taken after each successful camera read. The renderer uses detections and head masks computed for that same frame, then publishes one JPEG to a separate latest-frame slot. This keeps the capture-to-annotation relationship intact even when viewers skip JPEGs.

For a deployment that requires head blur, a camera-native preview would need a rendering decision
for every frame it sends, including frames between full AI samples. A face can enter on an
intermediate frame and move outside the previous mask. A bounded delay could allow interpolation
between known samples. New arrivals and occlusions would still require current-frame redaction or
conservative masking. The current route publishes the rendered output from the same AI sample.
