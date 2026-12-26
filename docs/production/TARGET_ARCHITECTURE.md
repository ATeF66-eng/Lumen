# Lumen at one supervised site

Baseline [caf1985](https://github.com/ATeF66-eng/Lumen/tree/caf19853554c8c58e4814ae008eda4ed69527df3). The proposed pilot keeps a modular Python application and one independently supervised process per active V4L2 device. No service split or schema change is required by this audit.

## Current paths

| Entry | Capture and processing | Durability and consumer |
|---|---|---|
| Streamlit Upload & Run | dashboard/upload_runner.py persists validated input, prepares presets, models and zones, then calls run_ingestion synchronously. Progress and optional alerts run in this path. | Run directory plus SQLAlchemy save_run. Dashboard reads the repository directly. POST /runs only registers metadata. |
| Windows USB | ingestion/usb_camera.py and dashboard/usb_session.py coordinate capture and preview. dashboard/usb_camera.py warms models, calls the pipeline and publishes annotated JPEGs. | Local recording and DB route. Calibration can expose native frames separately. |
| Linux live | live_worker.py requires CUDA and V4L2, opens one device under a lock, reuses models across bounded segments and serves token-protected MJPEG. Latest frames overwrite stale ones. | With HTTPS API configured, EventDelivery journals finalized observations and transfers evidence. Without it the temporary segment is discarded. Dashboard live_media proxies the configured origin. |
| CLI stream | ingestion/stream.py opens files or URIs through OpenCV, retries URI reads and uses a thread pool for multiple specs. | Calls the same pipeline with configured output. Frame index divided by nominal FPS cannot measure an outage. This route has no worker delivery callback by default. |

Paths above are relative to src/lumen. The static landing page is a separate entry surface. Public Streamlit demo mode has separate guards and synthetic assets. Neither the landing page nor the demo is a factory access boundary.

## Frame and observation contracts

1. FrameSample carries native pixels, inference image, scale and video time. TimestampMapper applies the time anchor. LiveReader uses capture monotonic time and ends a timeline on generation change. Preserve native geometry for zones, track overlays and blur.
2. pipeline/run.py combines preflight, context coverage, sampling, preprocessing, model calls, filtering, association, features, rule lifecycle, rendering, callbacks and final SQL writes. ModelInfo, FrameResult and RunManifest in schemas.py are shared contracts. Optional adapters and fake backends already support isolated replay.
3. In configs/final_config.yaml the target is 15 FPS with inference width capped at 1280. YOLO person_yolo11s_v2.pt uses image size 1024, confidence 0.25 and person override 0.24. ByteTrack plus short stitching, a yolo11s.pt person check and yolo11n-pose.pt at 640 support association. The upper-person fpi_phone_yolo11s_v7.pt stage at 512 uses 8 hits in 15 and owner memory. The phone rule adds wrist/proximity and 1.5 s persistence. ppe_yolo11s.pt at 512 checks helmet and vest, with explicit negative evidence and 2 s persistence. These are configuration values. Checkpoint internals, provenance and accuracy remain unverified.
4. Zone entry, absence and inactivity depend on configured context. Required phone/PPE rules and runtime coverage must be inspected before interpreting silence. Event lifecycle closes candidates. EvidenceManager buffers pre/post frames, renders clips and keyframes and may omit a clip under pressure. Alerts on opening can precede durable closure. Preserve pending status until authorized review.
5. The worker uses PUT /live/runs/{run_id}/start, /events and /finish with a mapped runs:write key. Successful calls return 204. Run ownership, camera, event identity, pending state, file names, sizes, media decoding and receipt digests are checked. API handlers offload event persistence to a thread. A matching receipt allows replay. A conflicting digest or writer requires investigation.
6. GET /events and /clips/{clip_id} use camera-scoped repository reads. PATCH /events/{event_id}/review uses a transactional audit hook. Streamlit Events & Review accesses storage through its own authenticated path. Test both when changing permissions. Human decisions are scoped observations, never a basis for automated disciplinary action.

## Coupling and contracts

A static scan of 178 source modules found no cycle among top-level absolute from-imports. That check excludes dynamic and deferred imports. For example, ingestion/stream.py defers the pipeline import and cli.py:1398 imports a training job from the dashboard. Move training orchestration behind a shared service when the training policy is agreed. Keep model loading, use and cleanup in the owning process. Track actual residency, restart memory and warmup after configuration changes.

Pose association in perception/pose.py greedily assigns a tracked box at most once by IoU. Native-space filtering, tracking, person confirmation and phone ownership can each change the available rule inputs. Reproduce a missing candidate by checking decoded frame coverage, detections, track IDs and keypoints, then observation streaks, rule closure, evidence and API receipts in that order.

## Design choices and boundaries

- Keep one writer contract in storage/repository.py for API and dashboard. SQLite on one local volume has WAL, foreign keys and a 5 s busy timeout. Runs and events have primary keys and camera indexes. Review pagination, query plans, lock waits, WAL growth and concurrent writes under representative load before adding composite indexes or selecting PostgreSQL. Migrations 0001–0005 include auth, deletion outbox, live receipts and worker identity. Rehearse upgrades on a copy.
- Keep the local event spool and deletion outbox. Bound storage, preserve terminal failures for inspection, reconcile files against receipts, and record coverage even when no observation closes. A broker adds operations without solving the local crash window.
- Separate capture health, inference coverage, delivery acknowledgments and reviewer visibility. Keep preview lossy. Require an explicit signal when evidence or coverage is incomplete. Carry run, camera, segment, event, model digest and config hash through telemetry. Exclude tokens, paths containing credentials and personal identifiers.
- Reuse the existing renderer and shared policy guard. Isolate approved raw collection from rendered output and UI. Do not make training depend on disabling operational blur. Disable permanent tags in pilot profiles and keep tracks camera-local. No cross-camera linkage, face matching, audio, worker ranking or productivity scoring.
- The UI and worker have different checkpoint resolution and sampling behavior. dashboard/pipeline_config.py rescales frame settings for slower sources and consults replacements.json. The host worker binds staged weights and can override target FPS. Verify effective hashes, tracker YAML and elapsed confirmation times in paired replays. perception/tensorrt.py keys optional FP16 engines by checkpoint and shape and falls back to PyTorch on load failure. Record actual backend and VRAM for each stage.
- Keep orchestration in one process per camera until measurements justify batching. The long pipeline and duplicate dashboard/API authorization paths are maintenance costs. Extract pure stage contracts behind existing callbacks as tests mature. Avoid dependencies from config or storage into Streamlit.

## Deployment recommendation pending owner decision

| Option | Fit and operating cost |
|---|---|
| Native Linux services | Direct devices and GPU, easy diagnostics. Pin Python, FFmpeg, drivers and wheels per host, manage service accounts, startup order and rollback with systemd. |
| All Compose | Reproducible service topology and volume paths. Current Dockerfile installs CPU Torch and can preload models. GPU runtime, device permissions, network routes and hotplug need a separate validated image and host setup. |
| Hybrid, preferred for Linux V4L2 | Keep CUDA capture native. Use compose.yaml for Caddy, API and dashboard with one local data volume. Restrict host origin to the dashboard over a protected link. Two release artifacts and a host/container trust boundary require joint versioning and recovery tests. |

Compose defaults to loopback HTTP sites. Validate distinct HTTPS origins, certificates, WebSocket support, proxy limits and private routing before use. Keep the worker spool persistent outside disposable release directories. Pin verified image and wheel hashes, pre-stage approved models, record driver compatibility, and test previous image plus compatible data restore. Do not expose worker ports publicly. Confirm adapter choice before committing to this topology.
