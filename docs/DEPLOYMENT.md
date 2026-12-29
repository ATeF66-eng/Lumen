# Deploying the dashboard

For a single Linux host running the authenticated dashboard and API behind
Caddy, see the [single-host Compose guide](DEPLOYMENT_COMPOSE.md).

The dashboard has two deployment shapes. The free public synthetic demo runs on
Streamlit Community Cloud with the lightweight `requirements.txt` and no
container. The full review dashboard runs in the included CPU-only `Dockerfile`
with SQLite and run artifacts under `/data`; that shape needs a long-running
container and, for durable data, a persistent volume. Vercel is not suitable for
either shape: it does not run Streamlit's WebSocket server, has no writable
persistent filesystem, and does not provide a GPU.

The checked-in `render.yaml` remains an optional template for the full dashboard
on Render's free plan. It has no volume, so `/data` is ephemeral; see the Render
section for the trade-off and how to enable durable storage.

## Streamlit Community Cloud (free public demo)

Live app: <https://lumen-demo.streamlit.app>

The repository's root `.streamlit/config.toml` and `requirements.txt` are the
Community Cloud configuration. When `LUMEN_DEMO_MODE` is unset, Lumen defaults
to `"public"` so unconfigured deployments fail safe into read-only synthetic
demo mode; Community Cloud secrets may also set it explicitly:

```toml
LUMEN_DEMO_MODE = "public"
```

To redeploy or fork the demo:

1. Push the repository to GitHub.
2. At <https://share.streamlit.io>, create an app from the repository, branch
   `main`, and main file `src/lumen/dashboard/app.py`.
3. Select Python 3.12 (the project supports 3.11-3.12) in Advanced settings.
4. Paste the secret above into Advanced settings, then deploy.
5. On first load the app auto-seeds four synthetic camera runs. Wait for the
   "Your app is in the oven" screen to finish; later restarts reseed because
   Community Cloud storage is ephemeral.

The free demo is read-only. It hides Upload & Run and Draw Zones from
navigation; their direct routes explain that writes are disabled. It does not
install torch/ultralytics, so it cannot run real inference. Do not add
operational footage or labels to this app. No authentication is needed because
there are no write controls or operational data; per-user RBAC applies to the
full container deployment below.

The rest of this guide deploys the full review dashboard in a container.

## What the container does

- Runs Streamlit from `/app`, so `configs/`, `demo/`, and `docs/features.yaml`
  resolve correctly.
- Loads the Brand Kit theme from `/app/.streamlit/config.toml`.
- Pre-downloads `yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`, and `yolo11n-pose.pt`
  at build time by default (`--build-arg PRELOAD_MODELS=0` disables this).
  Custom detector weights under `models/` are not included; use a supported
  YOLO model, or mount custom weights and point the config at them.
- Drops privileges to the `lumen` user after fixing ownership of the mounted
  volume.
- Starts with `LUMEN_DEMO_MODE=normal` and `LUMEN_DEPLOYMENT_PROFILE=container`.
  Per-user RBAC is the production default: the entrypoint fails closed unless
  `LUMEN_AUTH_ENABLED=1` and a valid `LUMEN_AUTH_SECRET` are set, and it runs
  `lumen auth startup-check` to provision an explicitly configured first
  administrator and verify that a usable administrator exists.
- Fails closed when `LUMEN_DEMO_MODE` is missing, blank, or invalid, when
  `LUMEN_DEPLOYMENT_PROFILE` is blank or invalid, when the auth secret is
  missing, blank, too short, or an obvious placeholder, when legacy
  `LUMEN_DASHBOARD_PASSWORD` is combined with RBAC, and when authentication is
  enabled but no active administrator can be verified. Partial administrator
  bootstrap configuration also fails closed.
- When the container is run explicitly with `LUMEN_DEMO_MODE=public` for a
  public read-only synthetic demo deployment, authentication and administrator
  bootstrap are not required (and bootstrap variables are rejected) because
  write routes and operational storage are disabled.
- Locks privacy head blur on (`LUMEN_ALLOW_HEAD_BLUR_DISABLE=0`) and therefore engages
  `Settings.privacy_locked` (also enforced by `LUMEN_DEPLOYMENT_PROFILE=container`), which:
  - requires effective head blur (odd `kernel >= 3`) on annotated video and evidence;
  - rejects non-synthetic pipeline/stream/camera inputs and requires locally staged model files for
    enabled YOLO stages without an explicit caller-supplied backend override object;
  - disables raw uploads (`RetiredEvidenceVideoMiddleware` on Streamlit's `st.App` returns `404` for
    `/_stcore/upload_file/` when `not raw_upload_allowed`, and `401` for `/media/*` when
    `(privacy_locked or path.endswith(".mp4")) and not is_public_demo`), USB and recorded calibration,
    review exports/training, pipeline `WorkerIdStage` tagging, `correct_event_worker` (after
    writability and event-existence/scope checks), `POST /runs` (schema-invalid request bodies can
    return `422` before handler checks; for valid manifests, `401`/`403` auth, then `403` privacy
    lock, then `400` when the target equals `LUMEN_OUTPUT_DIR`, escapes it, or enters a raw upload
    root; `409` duplicate), and `/live/*` (`404` before auth when the router is unmounted; when
    mounted, `401`/`403` auth and worker-key validation run before `404` privacy/ingestion checks).
    Note: `WorkerRegister` (`add`, `replace_tag`, `set_active`, `erase`) and the Workers page do not
    currently check `privacy_locked`, so authorized worker-management operations remain possible in
    non-public writable deployments, subject to the existing permission (`workers:write`) and storage
    checks — current code behavior only, not approval for tag issuance or cross-camera identity
    pending `D3`;
  - withholds recorded operational media via deployment/application settings and route-level
    policies (`Settings.privacy_locked`, `is_public_demo`, `is_raw_upload_path`, `evidence_media`,
    `camera_wall_media`, and `GET /clips/{clip_id}`, which checks `401`/`403` auth before returning
    `404` when `privacy_locked`) pending provenance review — independently of whether
    `configs/pilot_candidate.yaml` is selected;
  - disables external transfers (assistant, Telegram, native network decoding, live-stream proxy,
    and `live_worker --api-url`) regardless of credentials or `LUMEN_DEVELOPMENT_*` flags.
- Keeps Draw Zones YAMLs with the container data: when a volume is mounted,
  built-in zones are copied once to `/data/configs/zones` and
  `/app/configs/zones` is linked there. Without a volume, authored zones reset
  with the container.
- Exposes `/_stcore/health` for platform health checks.

## Required environment

| Variable | Value | Purpose |
|---|---|---|
| `LUMEN_DATABASE_URL` | `sqlite:////data/lumen.db` | SQLite database (durable only with a volume) |
| `LUMEN_OUTPUT_DIR` | `/data/outputs` | Run artifacts and annotated video (raw uploads are disabled under `privacy_locked`; dev-only uploads use sibling `<output_dir.name>-raw-development/`) |
| `LUMEN_DEMO_MODE` | `normal` | Explicit deployment mode (`normal` or `public`; unset defaults to `public` in Python, missing/blank/invalid fails closed in container entrypoint) |
| `LUMEN_DEPLOYMENT_PROFILE` | `container` | Default in `Dockerfile`; `compose.yaml`, `fly.toml`, and `render.yaml` override this to `production`. Both `container` and `production` enforce `privacy_locked`, require RBAC in `normal` mode, and reject the local unauthenticated API opt-in and legacy shared password. |
| `LUMEN_AUTH_ENABLED` | `1` | Per-user RBAC authentication. Required in `normal` production/container deployments. |
| `LUMEN_AUTH_SECRET` | a strong secret | Session/API signing secret, at least 32 random characters. Required when RBAC is enabled; placeholders and repeated values are rejected. |
| `LUMEN_BOOTSTRAP_ADMIN_USERNAME` | `admin` (first start) | Optional first-start administrator. Providing any bootstrap variable (`_USERNAME`, `_PASSWORD`, `_PASSWORD_FILE`, `_EMAIL`, `_DISPLAY_NAME`) without the required companions fails closed with `AuthStartupError`. |
| `LUMEN_BOOTSTRAP_ADMIN_PASSWORD` / `LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE` | a strong secret | Exactly one password source for the optional first-start administrator. After durable provisioning, remove **all** `LUMEN_BOOTSTRAP_ADMIN_*` variables together (never leave `LUMEN_BOOTSTRAP_ADMIN_USERNAME` set without its password source); existing users are never overwritten or reset. |
| `LUMEN_DASHBOARD_PASSWORD` | unset | Legacy local-only shared password. Do not use in production/container profiles; it is rejected alongside RBAC there and provides no per-user identity or audit attribution. |
| `LUMEN_ALLOW_HEAD_BLUR_DISABLE` | `0` | Lock head blur on and engage `privacy_locked` for the hosted dashboard |
| `LUMEN_DEVELOPMENT_*` | unset (`false`) | Isolated synthetic-development switches (`RAW_UPLOAD`, `RECORDED_CALIBRATION`, `REVIEW_EXPORT`, `EXTERNAL_TRANSFER`). Ineffective in `container`/`production`/`public` or blur-locked deployments. |
| `MAX_UPLOAD_MB` | `200` | Streamlit upload limit |
| `YOLO_CONFIG_DIR` | `/data/ultralytics` | Ultralytics settings |
| `PORT` | set by the platform | HTTP port; the entrypoint honors it |

The dashboard process runs as an unprivileged user. Run artifacts land in
`/data/outputs/<run_id>` (surviving restarts only when `/data` is a mounted
volume). Under `privacy_locked`, raw uploads are disabled; in unlocked local
development (`LUMEN_DEVELOPMENT_RAW_UPLOAD=1`), new originals are written to
the sibling `<output_dir.name>-raw-development/` directory (legacy
`<output_dir>/uploads/` is excluded from derived media serving).

## Render

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint** and select the repository.
3. Render reads `render.yaml`. Apply the blueprint and enter a strong
   `LUMEN_AUTH_SECRET` (at least 32 random characters) and the one-time
   `LUMEN_BOOTSTRAP_ADMIN_PASSWORD` when prompted. The blueprint also sets
   `LUMEN_BOOTSTRAP_ADMIN_USERNAME=admin`.
4. The checked-in blueprint uses the **Free** plan with no disk, which costs
   $0 while it is within Render's free-instance limit. The dashboard, login
   gate, and Draw Zones UI work, but the SQLite database (including the
   identity database and provisioned administrator account), outputs, and
   authored zones reset on every deploy, restart, or spin-down. **If you
   remove the bootstrap variables on an ephemeral database, the next restart
   loses the administrator account and fails closed with `AuthStartupError`.**
   Use persistent identity storage (a mounted `/data` disk or a persistent
   PostgreSQL database) before removing one-time bootstrap variables. The
   512 MB instance can also be OOM-killed by torch/OpenCV during real
   inference. For durable storage and predictable inference, change `plan: free`
   to `plan: standard` and uncomment the `disk` block in `render.yaml`. The
   Standard (2 GB) plan currently costs $25/month plus $0.25/GB/month for the
   10 GB disk.

The service starts only after the auth secret and bootstrap administrator are
set and the active-administrator startup check passes. If the Blueprint is
applied without them, the container exits with a clear error in the logs. After
durable provisioning on persistent storage, remove **all** one-time bootstrap
variables together (`LUMEN_BOOTSTRAP_ADMIN_USERNAME`,
`LUMEN_BOOTSTRAP_ADMIN_PASSWORD`, and any `_PASSWORD_FILE`, `_EMAIL`, or
`_DISPLAY_NAME` variables). Leaving `LUMEN_BOOTSTRAP_ADMIN_USERNAME` set
without its password source triggers `AuthStartupError` on subsequent restarts;
existing administrators are never recreated or reset.

## Fly.io

```bash
fly auth login
# Change `app` in fly.toml to a globally unique name first.
fly volumes create lumen_data --size 10 --region iad
fly secrets set LUMEN_AUTH_SECRET="<at-least-32-random-characters>"
fly secrets set LUMEN_BOOTSTRAP_ADMIN_USERNAME="admin"
fly secrets set LUMEN_BOOTSTRAP_ADMIN_PASSWORD="<one-time-strong-password>"
fly deploy
fly open
# After durable provisioning, unset ALL one-time bootstrap variables together:
fly secrets unset LUMEN_BOOTSTRAP_ADMIN_USERNAME LUMEN_BOOTSTRAP_ADMIN_PASSWORD
```

For private access without a public URL, remove the `[http_service]` block from
`fly.toml` before deploying (or launch with `fly launch --no-public-ip`), then:

```bash
fly proxy 8501:8501
```

Then open `http://127.0.0.1:8501`.

## Railway

1. Create a project from the GitHub repository.
2. Railway detects the `Dockerfile`.
3. Add a volume mounted at `/data`.
4. Set `LUMEN_DATABASE_URL`, `LUMEN_OUTPUT_DIR`, `LUMEN_AUTH_ENABLED=1`,
   `LUMEN_AUTH_SECRET`, the one-time `LUMEN_BOOTSTRAP_ADMIN_USERNAME` and
   `LUMEN_BOOTSTRAP_ADMIN_PASSWORD` (or `_FILE`), `LUMEN_ALLOW_HEAD_BLUR_DISABLE=0`,
   and `MAX_UPLOAD_MB`. After durable provisioning, remove **all**
   `LUMEN_BOOTSTRAP_ADMIN_*` variables together (`_USERNAME`, `_PASSWORD`,
   `_PASSWORD_FILE`, `_EMAIL`, `_DISPLAY_NAME`).
5. Generate a domain.

Railway injects `PORT`; the entrypoint uses it.

## Local container test

Docker Desktop is not required for the Python tests, but to test the image
locally with authenticated access, head-blur protection enabled, loopback-only
port binding, and an isolated scratch volume (never the operational `lumen-data`
volume):

```bash
docker build -t lumen-dashboard .

# First start against a fresh local scratch volume:
# Generate a random signing secret and prompt once for an admin password.
read -r -s -p 'Initial local admin password: ' LUMEN_BOOTSTRAP_ADMIN_PASSWORD
printf '\n'
export LUMEN_AUTH_SECRET="$(openssl rand -hex 32)"
export LUMEN_BOOTSTRAP_ADMIN_PASSWORD

docker run --rm -p 127.0.0.1:8501:8501 \
  -e LUMEN_DEMO_MODE=normal \
  -e LUMEN_DEPLOYMENT_PROFILE=container \
  -e LUMEN_AUTH_ENABLED=1 \
  -e LUMEN_AUTH_SECRET \
  -e LUMEN_BOOTSTRAP_ADMIN_USERNAME=admin \
  -e LUMEN_BOOTSTRAP_ADMIN_PASSWORD \
  -v lumen-local-scratch:/data \
  lumen-dashboard
```

Open `http://127.0.0.1:8501` and sign in with the `admin` account created above.
The image enforces `LUMEN_ALLOW_HEAD_BLUR_DISABLE=0` (and `LUMEN_DEPLOYMENT_PROFILE=container`),
so `privacy_locked` stays active: privacy head blur is locked on, raw uploads/calibration/exports/
live capture/external transfers remain disabled, and recorded operational media is withheld pending
provenance review. The entrypoint unsets bootstrap variables before starting Streamlit. On
subsequent runs against `lumen-local-scratch`, omit `LUMEN_BOOTSTRAP_ADMIN_USERNAME` and
`LUMEN_BOOTSTRAP_ADMIN_PASSWORD` and keep only `LUMEN_AUTH_SECRET` (or store it in a private env
file outside git):

```bash
unset LUMEN_BOOTSTRAP_ADMIN_PASSWORD
docker run --rm -p 127.0.0.1:8501:8501 \
  -e LUMEN_DEMO_MODE=normal \
  -e LUMEN_DEPLOYMENT_PROFILE=container \
  -e LUMEN_AUTH_ENABLED=1 \
  -e LUMEN_AUTH_SECRET \
  -v lumen-local-scratch:/data \
  lumen-dashboard
```

When finished testing locally, remove the scratch volume with
`docker volume rm lumen-local-scratch`.

### Local development vs network-accessible deployment

- **Local development (loopback only):** Use `lumen dashboard --port 8501`
  (with `LUMEN_DEMO_MODE=normal` for local writes) or the `docker run` example
  above with `-p 127.0.0.1:8501:8501` and an isolated scratch volume such as
  `lumen-local-scratch:/data`. The `local` profile (`LUMEN_DEPLOYMENT_PROFILE=local`)
  is intended only for direct loopback development on your own workstation and
  must never be bound to `0.0.0.0` or exposed to a LAN/Internet interface.
- **Network-accessible deployment (LAN / hosted):** Never publish the standalone
  Streamlit port directly to `0.0.0.0` (`-p 8501:8501`) or disable
  authentication or head blur. Use TLS termination in front of the service (for
  example, the [single-host Compose topology](DEPLOYMENT_COMPOSE.md) with Caddy,
  or Render/Fly/Railway), keep `LUMEN_DEPLOYMENT_PROFILE=container` or
  `production`, enforce `LUMEN_AUTH_ENABLED=1` with a strong `LUMEN_AUTH_SECRET`,
  keep `LUMEN_ALLOW_HEAD_BLUR_DISABLE=0`, and use a dedicated persistent
  operational volume (such as `lumen-data` in Compose).

## Authentication

Lumen distinguishes five authentication/privacy contexts (see [docs/AUTH.md](AUTH.md) for the full identity, RBAC, session, and audit architecture):

1. **Per-user RBAC authentication (the production default):** Set `LUMEN_DEPLOYMENT_PROFILE=production` or `container`, `LUMEN_AUTH_ENABLED=1`, and a strong `LUMEN_AUTH_SECRET`. Provision the initial administrator via `lumen auth bootstrap-admin` or, on first container start, `LUMEN_BOOTSTRAP_ADMIN_USERNAME` plus `LUMEN_BOOTSTRAP_ADMIN_PASSWORD`/`_FILE`. Startup refuses to continue unless a usable administrator exists. This provides per-user accounts (`viewer`, camera-scoped `reviewer`, reserved camera-scoped `raw_custodian` with no enabled raw-delivery routes, `operator`, `engineer`, `admin`), scrypt password hashing, expiring/revocable server-side sessions, user-scoped API keys, admin-only audited `reviews:export`, and structured security audit logging. Always runs `privacy_locked`.
2. **Privacy-locked containment (`Settings.privacy_locked`):** Engaged when `LUMEN_DEPLOYMENT_PROFILE` is `production` or `container`, or when `LUMEN_ALLOW_HEAD_BLUR_DISABLE` locks head blur in `local`. Enforces effective head blur and disables non-synthetic ingestion, raw uploads, USB/recorded calibration, review exports, `POST /runs`, `/live/*`, recorded operational media playback, and external transfers pending owner decisions `D1`–`D11` (see [docs/AUTH.md](AUTH.md#operating-modes) for details).
3. **Local development:** The `local` deployment profile (`LUMEN_DEMO_MODE=normal`, blur unlocked) permits loopback-only workflows and is the only context where the four `LUMEN_DEVELOPMENT_*` switches take effect. Unauthenticated API access still requires the explicit `LUMEN_ALLOW_INSECURE_LOCAL_API=1` opt-in.
4. **Legacy shared dashboard password:** `LUMEN_DASHBOARD_PASSWORD` with `LUMEN_REQUIRE_DASHBOARD_AUTH=1` is local-profile compatibility only. It gates access with a single shared secret without per-user accounts or RBAC roles, and it is rejected in production/container profiles or alongside RBAC there.
5. **Public synthetic demo:** `LUMEN_DEMO_MODE=public` is read-only and synthetic-only. Authentication is not required, administrator bootstrap is disabled, and every operational/API write path remains unavailable regardless of credentials.

The Streamlit Community Cloud public demo deliberately omits authentication: it replays only synthetic data and disables every write route. Never put operational footage, labels, or a shared password into that public demo.

For a public full-dashboard deployment, terminate TLS in front of the service (and optionally layer an identity-aware proxy):

- **Cloudflare Access** in front of the Render/Railway URL.
- **Tailscale** or `fly proxy` for private access only.
- **Streamlit OIDC** using `st.login()` and an identity provider.
- A reverse proxy with strong TLS (set `LUMEN_TRUSTED_PROXY_HEADERS=true` only when behind a trusted proxy).

TLS is provided by Render, Fly, and Railway. Do not expose the service over plain HTTP.

### Authentication invariants

The implemented authentication runtime preserves all of the following invariants:

- **Public-mode isolation is orthogonal to authentication.** When
  `LUMEN_DEMO_MODE=public` (or unset in Python), the instance remains
  synthetic-only and read-only regardless of authentication state, user role, or
  request credentials. Authenticated users (including administrators) cannot
  bypass public-mode restrictions, access operational databases or output
  directories, trigger pipeline/CLI writes, record review decisions, or dispatch
  external notifications.
- **API remains disabled in public mode.** `create_app()` and `lumen serve`
  refuse to start when `is_public_demo` is true.
- **Operational deployments fail closed by default.** Containerized and
  production `normal` deployments require `LUMEN_AUTH_ENABLED=1` and a valid
  `LUMEN_AUTH_SECRET`, and refuse to start when required auth configuration or
  secrets are missing, blank, invalid, or placeholder values. There is no
  implicit unauthenticated ADMIN fallback; the loopback-only local development
  opt-in must be set explicitly.
- **Startup requires a usable administrator.** Authentication-enabled startup
  validates configuration, initializes the identity schema, bootstraps only
  when explicitly configured, and verifies that an active, unlocked
  administrator exists before the API or dashboard serves traffic.
- **Shared event model stability.** Per-user authentication and audit
  attribution (`actor`) do not alter the shared event schema contract.

## Seeding Demo Mode

The Streamlit Community Cloud public demo seeds itself on first load. A fresh
full-dashboard database has no demo session, so run the seeder once inside the
container:

```bash
# Fly
fly ssh console -C "lumen demo seed --manifest /app/demo/demo.yaml --output-dir /data/outputs/demo_seed --fallback-synthetic"

# Render: open the Shell tab and run
lumen demo seed --manifest /app/demo/demo.yaml --output-dir /data/outputs/demo_seed --fallback-synthetic
```

The seeder uses synthetic fallbacks when local footage or weights are missing.
It writes the camera runs to the same database the dashboard reads.

## Operations and limitations

- **CPU only.** Render/Fly shared CPUs handle short clips and the synthetic
  demo; long 1080p videos are slow. GPU inference requires a GPU host and a
  matching CUDA torch build.
- **Synchronous runs.** Uploading and processing happen inside the Streamlit
  session. Keep hosted demo clips short (for example, 10–30 seconds).
- **Single instance.** SQLite on a mounted volume is suitable for one
  dashboard instance. Do not scale to multiple replicas without moving to
  PostgreSQL and shared object storage.
- **Streamlit Community Cloud.** The free public demo has no persistent storage
  and no torch/ultralytics. Its synthetic database and media are rebuilt after a
  restart. The app sleeps when idle, so the first visit can be slow.
- **Free Render plan.** Free instances spin down after inactivity, cold-start
  slowly, have 512 MB RAM, and cannot attach a disk. Treat data as disposable
  and keep demo clips short. Use Standard plus a disk when persistence or
  inference reliability matters.
- **Upload size.** The entrypoint defaults to 200 MB. Raise `MAX_UPLOAD_MB`
  deliberately; the browser also buffers uploads in memory.
- **Database reset.** Historically, the Upload page's **Clear Database** action deleted runs,
  events, clips, telemetry, and audit rows without deleting files under `/data/outputs`. Under
  `privacy_locked`, the Upload & Run page is disabled pending owner approval. Back up the volume
  before any destructive maintenance.
- **Upload paths.** Legacy uploads under `/data/outputs/uploads` are excluded from derived media
  serving (`is_raw_upload_path`). In unlocked `local` development with
  `LUMEN_DEVELOPMENT_RAW_UPLOAD=1`, new uploads go to sibling `<output_dir.name>-raw-development`
  (also excluded from derived media serving).
- **Backups.** With a mounted volume, back up `/data/lumen.db`,
  `/data/outputs`, and `/data/configs/zones`; the database points at artifacts
  in the output directory, and Draw Zones writes its YAML files to the zones
  directory. The free Render plan has no volume to back up.
- **Draw Zones.** The page is included in the full dashboard. Under `privacy_locked` (including
  containers), calibration using raw video or camera frames is disabled pending `D1`–`D2`, and live
  USB camera calibration has been removed from `draw_zones.py`. With a mounted volume, authored
  zones are kept under `/data/configs/zones` (built-in examples are copied once on first start).
  The free public demo keeps the direct route but renders it read-only.

### Windows camera pilot on the shared platform

> **Historical local development workflow — NOT approved for factory collection and disabled under
> `privacy_locked` (commit `cb4ada6`).** `configs/final_config.yaml` sets `head_blur.enabled: false`,
> `worker_id.enabled: true`, `training_frames: 3`, and `write_db: true`, so `validate_media_preflight`
> rejects it when `privacy_locked`. `UsbCapture` and `CameraSession.start` refuse capture when
> `privacy_locked`, `Live Monitoring` hides the USB panel when `privacy_locked`, and **Draw Zones →
> Live camera** calibration has been removed from the dashboard (`capture_calibration_frame()` always
> denies raw calibration pending `D1`–`D5`). The notes below preserve the prior local Windows setup
> for traceability only; do not use it for factory collection.

Use a Windows checkout with FFmpeg DirectShow support and the five weights already available
locally. Set `LUMEN_DEMO_MODE=normal`, `LUMEN_AUTH_ENABLED=true`,
`LUMEN_DASHBOARD_USB_CAMERA=true`, and `LUMEN_USB_MODEL_ROOT` to the directory containing
`yolo11n-pose.pt` and the `models/` directory. The other four checkpoints in `models/` are
`person_yolo11s_v2.pt`, `fpi_phone_yolo11s_v7.pt`, `ppe_yolo11s.pt`, and the standard
Ultralytics `yolo11s.pt`, which confirms that a new box really holds a person.
Configure a signing secret and an administrator as described in [AUTH.md](AUTH.md). Use a
copy of the pilot database and a separate output directory when validating an upgrade.

Live Monitoring and the **Final config: person, pose, phone, PPE** option in
Upload & Run both load [`configs/final_config.yaml`](../configs/final_config.yaml).
The overlay draws people in green, outlines confirmed phones in orange, and counts unconfirmed
detections under **Phone candidates**. A person turns red with a filled label, such as
**PHONE USE** or **MISSING PPE**, only while that candidate event is open.
The pipeline records phone-use and missing-helmet or missing-vest candidates for review.
For an uploaded clip, select its zone file under **Zones YAML override**. For a fixed USB
camera, stop live detection, then open **Draw Zones → Live camera** as Admin. Select the device,
capture a calibration frame, and save your polygons. The page saves them as
`configs/zones/<camera-id>.yaml` at the device's capture resolution. Live Monitoring loads that
file when the next run starts for the matching device. It can also load
`configs/workstations/<camera-id>.yaml` for a workstation
linked to those zones. Restricted entry needs a restricted polygon. Scheduled absence uses
the recording start time and the workstation's occupancy schedule.

The optional `lumen auth import-phase1-accounts <accounts.json>` command imports the old
password verifiers and reviewer grants. It maps legacy developers to engineers and leaves
existing users and historical audit records intact. A conflicting identity aborts the import.
The schema migration preserves stored manual track aliases.

Start with `lumen dashboard --port 8516`. The launcher binds to `127.0.0.1`. On Live Monitoring,
Admin can select a device, read its Camera ID, and start or stop live detection.
Detection runs until Admin selects **Stop and save**, even if the browser tab is closed.
Every five minutes the results are saved as a separate run and detection continues. Tracks and
unfinished candidates restart at each save. If the camera disconnects, the current interval is lost.

Live and uploaded video are both sampled at up to 15 frames per second. For slower uploaded videos,
the frame-count settings are rescaled so rule timing stays the same in seconds. TensorRT engines make the four models faster on the local GPU:

```powershell
.venv\Scripts\python.exe scripts\build_live_engines.py
```

Uploaded videos also use an engine when it fits: phone and PPE always, person and pose for 16:9 video.
Run it once per computer, and again after changing a live model, its input size, the GPU driver or
TensorRT. Each engine takes about five minutes. A missing or unusable engine falls back to PyTorch,
and Live Monitoring shows how many of the four engines are active.
The device ID comes from the Windows capture endpoint. Recheck it after replacing a camera or moving it to a different
Windows device endpoint. Assign it using `lumen auth set-camera-grants <user> --camera <id>`.
A reviewer can view the assigned cameras, open their evidence, and record review decisions.
The account has no camera access until a grant is assigned.

Earlier MVP business-plan notes did not require head blur, so the historical local Windows pilot displayed
annotated frames without head blur and saved new recordings and evidence with the same setting.
**Current enforced behavior:** `privacy_locked` deployments enforce head blur on both annotated
video and evidence clips and independently withhold recorded operational media via application
settings and route-level policies (`evidence_media`, `camera_wall_media`, and `GET /clips/{clip_id}`).
Selecting `configs/pilot_candidate.yaml` enforces pipeline-level preflight restrictions (head blur,
`worker_id: false`, `training_frames: 0`, `write_db: false`, synthetic-only inputs) and does not by
itself disable dashboard or API media playback paths. Once a local unlocked run saves, open its
candidates in
**Events & Review** to see the evidence clips and keyframes. Two event clips can record at
once. Candidates that open while both recorders are occupied include an evidence capacity note.
Capture, playback, and database records use the selected camera ID.

### Shared live alert delivery

> **Current enforced behavior (commit `cb4ada6`):** Live capture (`CameraCapture`), API `/live/*`
> ingestion (`404` before auth if unmounted; `401`/`403` auth and worker-key validation before `404`
> when mounted and `privacy_locked`), and dashboard live-stream proxying are blocked when
> `privacy_locked`. Worker HTTP delivery (`--api-url`) and dashboard live-stream proxying also
> require `LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER=1` in unlocked `local` `normal` mode pending `D1`–`D5`
> and `D10`. The notes below describe the lab delivery design when enabled.

Set `LUMEN_LIVE_STREAM_CAMERA_ID` to the camera ID actually served by the configured worker
when a camera-scoped reviewer should be able to open the stream. Keep the upstream token
and the worker's camera-scoped API credential private.

The worker stages finalized candidates and media in its per-device spool. Failed sends
retry in the background, and a worker restart resumes unacknowledged delivery. The Live
Monitoring page exposes delivery status to operational users. Use a persistent, access-controlled
spool volume with sufficient space for a sustained API outage. The worker removes an acknowledged
segment once its terminal manifest is accepted.
