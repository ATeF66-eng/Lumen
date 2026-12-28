# Running Lumen on one host with Docker Compose

Caddy serves separate dashboard and API hostnames. It preserves URLs, including
Streamlit assets and WebSocket upgrades and FastAPI's `/docs` and
`/openapi.json` routes. Streamlit accesses storage directly. Both applications
read and write the same operational and identity database on the host.

> **Current enforced containment (commit `cb4ada6`):** `compose.yaml` pins
> `LUMEN_DEPLOYMENT_PROFILE=production` (and the image sets `LUMEN_ALLOW_HEAD_BLUR_DISABLE=0`),
> so both services run in `Settings.privacy_locked` mode. Factory collection, raw uploads
> (`RetiredEvidenceVideoMiddleware` on Streamlit's `st.App` returns `404` for `/_stcore/upload_file/`
> when `not raw_upload_allowed`, and `401` for `/media/*` when
> `(settings.privacy_locked or path.endswith(".mp4")) and not settings.is_public_demo` — blocking
> `/media/*.mp4` even when `privacy_locked` is false in non-public mode; in Compose,
> `privacy_locked` is engaged, so all `/media/*` requests return `401`), USB/recorded calibration,
> review exports/training, pipeline `WorkerIdStage` tagging, `correct_event_worker` (after
> writability and event-existence/scope checks — authorized worker-management operations via
> `WorkerRegister`: `add`, `replace_tag`, `set_active`, and `erase` remain possible in non-public
> writable deployments, subject to the existing permission (`workers:write`) and storage checks;
> that reflects current code only and does not approve tag issuance or cross-camera identity
> pending `D3`), `POST /runs` (schema-invalid bodies can return `422`
> before handler checks; for valid manifests, `401`/`403` auth, then `403` privacy lock, then `400`
> when the target equals `LUMEN_OUTPUT_DIR`, escapes it, or enters a raw upload root; `409`
> duplicate), `/live/*` (`404` before auth when unmounted; when mounted, `401`/`403` auth and
> worker-key validation before `404` privacy check),
> recorded operational media delivery (`GET /clips/{clip_id}` checks `401`/`403` auth before `404`
> privacy lock; `evidence_media` and `camera_wall_media` withhold media), and external transfers
> (assistant, Telegram, native network decoding, and live-stream proxy) are **disabled** pending
> owner decisions `D1`–`D11`. Enabled YOLO stages without an explicit caller-supplied backend
> override object require locally staged model files (no automatic weight download).

Use Docker Engine 28 or newer with the Docker Compose plugin on a Linux host
with local disk storage. Older engines have a known limitation for
[loopback port publishing](https://docs.docker.com/engine/network/port-publishing/).
The CPU image installs FFmpeg and Torch and downloads detector
weights during a normal build. Allow disk space and network access to build it.
Although `compose.yaml` attaches the dashboard to the `dashboard-egress` Docker network
(historically intended for camera sources and model downloads), application-level `privacy_locked`
containment currently blocks camera sources, automatic model downloads, and external transfers
pending `D1`–`D5` and `D10`.

## Local startup

From the repository root, create a private local configuration file. The command
refuses to overwrite an existing `.env`.

```bash
(
  umask 077
  set -C
  {
    printf 'LUMEN_AUTH_SECRET=%s\n' "$(openssl rand -hex 32)"
    sed '/^LUMEN_AUTH_SECRET=/d' .env.example
  } > .env
)
docker compose config --quiet
docker compose build
```

Choose a strong administrator password. Run this one-off Bash command before
starting either long-running service. It initializes the shared SQLite file,
provisions an administrator only when the user table is empty, and verifies that
an active administrator exists. The temporary container is removed on exit.

```bash
(
  read -r -s -p 'Initial administrator password: ' LUMEN_BOOTSTRAP_ADMIN_PASSWORD
  printf '\n'
  export LUMEN_BOOTSTRAP_ADMIN_PASSWORD
  docker compose run --rm --no-deps \
    -e LUMEN_BOOTSTRAP_ADMIN_USERNAME=admin \
    -e LUMEN_BOOTSTRAP_ADMIN_PASSWORD \
    dashboard lumen auth startup-check
)
docker compose up -d --wait
```

The dashboard is at `http://dashboard.localhost:8080`. Sign in using the
administrator provisioned above. The API is at `http://api.localhost:8080`.
Use the loopback HTTP configuration only on the development host. If a local
resolver cannot resolve the names, map both to `127.0.0.1`.

For ordinary source development without Docker, `lumen dashboard --port 8501`
uses the existing Python settings. With Lumen installed, the standalone API
command is `lumen serve --host 127.0.0.1 --port 8000`. Select
`LUMEN_DEMO_MODE=normal` for the API and use a separate scratch database and
development credentials. See the local-development options in [AUTH.md](AUTH.md).

## Production hostnames and TLS

Set these values in the host's protected Compose configuration. Replace both
example names with real, distinct DNS names.

```dotenv
DASHBOARD_SITE=dashboard.example.com
API_SITE=api.example.com
LUMEN_BIND_ADDRESS=0.0.0.0
LUMEN_HTTP_PORT=80
LUMEN_HTTPS_PORT=443
```

Point both DNS names at the host and allow inbound TCP 80 and 443 through its
firewall and any NAT. Publish AAAA records only if the IPv6 path is configured
and reachable. Give Caddy outbound access to DNS and the certificate authority.
Use bare hostnames to activate [Caddy automatic HTTPS](https://caddyserver.com/docs/automatic-https).
Caddy obtains and renews certificates, redirects HTTP to HTTPS, and keeps its
TLS state in `caddy-data`. Keep that volume private. The app ports 8501 and
8000 have no host mappings. The local configuration reserves a loopback HTTPS
port for the proxy, which serves HTTP only until TLS sites are configured.

Supply a fresh `LUMEN_AUTH_SECRET` from the host's secret manager or a private
file readable by the Compose operator. Docker operators can inspect container
environment variables. Protect Docker access, avoid shell tracing during
bootstrap, and use `docker compose config --quiet` to avoid printing the
resolved secret. Pass bootstrap variables only to the temporary command.

Compose pins both services to normal mode with the production profile and
per-user RBAC. It has no public-demo option. Use the
[public synthetic demo instructions](DEPLOYMENT.md#streamlit-community-cloud-free-public-demo)
with separate storage. The API independently refuses to start in public mode.

## Health, ingress, and operations

```bash
docker compose ps
curl --fail http://dashboard.localhost:8080/_stcore/health
curl --fail http://api.localhost:8080/health
docker compose logs --tail=100 dashboard api proxy
docker compose stop
docker compose up -d --wait
# Remove the containers and networks while keeping the named volumes.
docker compose down
```

In production use the HTTPS URLs for your hostnames. The dashboard container
checks for an active administrator before launching Streamlit. Its health URL
then checks that Streamlit is serving. The API runs
`lumen serve --host 0.0.0.0 --port 8000` under one Uvicorn worker with the
guarded FastAPI factory. After startup its health URL pings the database and
returns a generic `503` (`database unavailable: [REDACTED]`) if the ping fails. These checks cover service availability,
with application authentication still required for protected routes. They do
not verify cameras, inference, machine telemetry, or industrial readiness.
Setting `LUMEN_LIVE_INGESTION_ENABLED=true` or `LUMEN_DASHBOARD_LIVE_STREAM_ENABLED=true` in
`.env` does **not** bypass `privacy_locked` containment (or the `external_transfer_allowed` gate
on the dashboard proxy) pending `D1`–`D5` and `D10`.
Caddy waits for both containers to pass their Compose probes before starting
and checks each upstream periodically after that.

Caddy uses its direct peer for standard `X-Forwarded-*` handling, with no
trusted proxy ranges configured. It drops client `Forwarded` and `X-Real-IP`
headers. Uvicorn and Lumen ignore forwarded client addresses in Compose, so
API audits see the proxy peer. Keep Caddy the direct Internet edge for this
configuration. The proxy limits dashboard request bodies to 201 MiB including
multipart overhead around Streamlit's existing 200 MiB per-file limit, and API
request bodies to 1 MiB. WebSocket connections have no configured maximum
lifetime.

When sharing logs, remove operational paths and any identifying request details.
Use the application's Authorization header or login body for credentials and
keep credentials out of URLs.

## Storage and limits

The local `lumen-data` volume is mounted at `/data` in both applications.
`/data/lumen.db` holds operational and identity tables in this topology.
SQLite keeps its WAL and shared-memory files in the same directory. Database
connections enable foreign keys, WAL, and a five-second busy timeout. SQLite
still serializes writers, and heavy write contention can surface as timeouts.
Run one dashboard and one API service on a single Docker host and keep the
volume on a local filesystem. Network filesystems and multi-host scaling are
outside this topology.

The image initializes a fresh volume for UID 10001. The applications use
`umask 077`, and the data volume also holds outputs, uploads, Ultralytics
state, and authored zone YAMLs. Existing volumes need their ownership checked
before adoption. Caddy can access only its own certificate and configuration
volumes. Preserve volumes across image updates and restarts.

Copying a live SQLite database file alone can omit data still in its WAL.
For filesystem-level backups, stop all writers and capture the full application
volume including SQLite sidecars and artifacts. Use SQLite-aware tooling for
online database backups. Backup automation and recovery validation are future
work (pending `D4`, `D5`, and `D7`). Any historical files in an existing
`lumen-data` volume (including legacy `outputs/uploads/` roots) are excluded from
derived media serving and should be treated as restricted pending provenance review.
Lumen remains a demonstration and development platform without field validation
or factory approval (`D1`–`D11` open).
