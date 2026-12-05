# Deploying the dashboard

The dashboard is a Streamlit app and needs a long-running container with a
persistent volume. Vercel is not suitable: it does not run Streamlit's
WebSocket server, has no writable persistent filesystem, and does not provide a
GPU.

The included `Dockerfile` builds a CPU-only image and stores the database and
run artifacts under `/data`.

This guide deploys the full review dashboard. The repository also contains a
separate read-only public-demo configuration (`LUMEN_DEMO_MODE=public`, the
root `.streamlit/config.toml`, and `requirements.txt`) intended for Streamlit
Community Cloud. Do not enable public-demo mode on this service if you need
uploads, review decisions, database controls, or Draw Zones.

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
- Starts with `LUMEN_REQUIRE_DASHBOARD_AUTH=1` and refuses to start without
  `LUMEN_DASHBOARD_PASSWORD`.
- Locks privacy head blur on (`LUMEN_ALLOW_HEAD_BLUR_DISABLE=0`), so the upload
  page cannot disable it.
- Keeps Draw Zones YAMLs on the persistent volume: built-in zones are copied
  once to `/data/configs/zones`, and `/app/configs/zones` is linked there.
- Exposes `/_stcore/health` for platform health checks.

## Required environment

| Variable | Value | Purpose |
|---|---|---|
| `LUMEN_DATABASE_URL` | `sqlite:////data/lumen.db` | Persistent SQLite database |
| `LUMEN_OUTPUT_DIR` | `/data/outputs` | Run artifacts, uploads, annotated video |
| `LUMEN_DASHBOARD_PASSWORD` | a strong secret | Shared login password |
| `LUMEN_REQUIRE_DASHBOARD_AUTH` | `1` | Fail closed when the password is missing |
| `LUMEN_ALLOW_HEAD_BLUR_DISABLE` | `0` | Keep head blur mandatory |
| `MAX_UPLOAD_MB` | `200` | Streamlit upload limit |
| `YOLO_CONFIG_DIR` | `/data/ultralytics` | Persistent Ultralytics settings |
| `PORT` | set by the platform | HTTP port; the entrypoint honors it |

The dashboard process runs as an unprivileged user. Uploaded files land in
`/data/outputs/uploads`; run artifacts land in `/data/outputs/<run_id>`.

## Render

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint** and select the repository.
3. Render reads `render.yaml`. Apply the blueprint and enter a strong
   `LUMEN_DASHBOARD_PASSWORD` when prompted.
4. The disk `lumen-data` is mounted at `/data`. Use at least the Standard
   (2 GB) instance; the 512 MB Starter instance is too small for
   torch/OpenCV/Streamlit and can be OOM-killed during a run.

The service starts only after the password is set. If the Blueprint is applied
without it, the container exits with a clear error in the logs.

## Fly.io

```bash
fly auth login
# Change `app` in fly.toml to a globally unique name first.
fly volumes create lumen_data --size 10 --region iad
fly secrets set LUMEN_DASHBOARD_PASSWORD="replace-with-a-long-random-password"
fly deploy
fly open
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
4. Set `LUMEN_DATABASE_URL`, `LUMEN_OUTPUT_DIR`, `LUMEN_DASHBOARD_PASSWORD`,
   `LUMEN_REQUIRE_DASHBOARD_AUTH=1`, `LUMEN_ALLOW_HEAD_BLUR_DISABLE=0`, and
   `MAX_UPLOAD_MB`.
5. Generate a domain.

Railway injects `PORT`; the entrypoint uses it.

## Local container test

Docker Desktop is not required for the Python tests, but to test the image:

```bash
docker build -t lumen-dashboard .
docker run --rm -p 8501:8501 \
  -e LUMEN_REQUIRE_DASHBOARD_AUTH=0 \
  -e LUMEN_ALLOW_HEAD_BLUR_DISABLE=1 \
  -v lumen-data:/data \
  lumen-dashboard
```

For a local container with authentication enabled, set
`LUMEN_DASHBOARD_PASSWORD` and leave `LUMEN_REQUIRE_DASHBOARD_AUTH=1`.

## Authentication

The built-in gate is a single shared password, not per-user identity. It
prevents anonymous access to upload, review, and database-reset controls, but it
does not provide individual accounts, session expiry, or audit attribution.

For a public deployment, put an identity-aware proxy in front of the service:

- **Cloudflare Access** in front of the Render/Railway URL.
- **Tailscale** or `fly proxy` for private access only.
- **Streamlit OIDC** using `st.login()` and an identity provider.
- A reverse proxy with strong basic auth and TLS.

TLS is provided by Render, Fly, and Railway. Do not expose the service over
plain HTTP.

## Seeding Demo Mode

A fresh database has no demo session. To populate the four-camera replay on a
hosted instance, run the seeder once inside the container:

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
- **Upload size.** The entrypoint defaults to 200 MB. Raise `MAX_UPLOAD_MB`
  deliberately; the browser also buffers uploads in memory.
- **Database reset.** The Upload page's **Clear Database** action deletes runs,
  events, clips, telemetry, and audit rows. It does not delete files under
  `/data/outputs`. Back up the volume before destructive maintenance.
- **Backups.** Back up `/data/lumen.db`, `/data/outputs`, and
  `/data/configs/zones`; the database points at artifacts in the output
  directory, and Draw Zones writes its YAML files to the zones directory.
- **Draw Zones.** The page is included in the dashboard. Authored zones are
  written under `/data/configs/zones`, so they survive restarts and redeploys.
  Built-in examples are copied into that directory on first start.
