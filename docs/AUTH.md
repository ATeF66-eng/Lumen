# Lumen Authentication, Authorization, and Audit Architecture

## Overview

Lumen separates **mode isolation** (`LUMEN_DEMO_MODE=public` vs `normal`) from **identity and authorization** (`lumen.auth`):

1. **Identity (`users`)** — Persistent user accounts with UUIDs, normalized unique usernames and optional emails, display names, roles, active/disabled flags, `token_version` invalidation counters, and scrypt password hashes (`hashlib.scrypt`, RFC 7914).
2. **Central Authentication Service (`lumen.auth.service.AuthService`)** — Single backend shared by the FastAPI API, Streamlit dashboard, and Typer CLI for credential verification, lockout handling, session issuance/validation/revocation, API key management, and initial administrator provisioning.
3. **RBAC (`lumen.auth.rbac`)** — Centralized `Role` and `Permission` registry enforced at backend service/API boundaries and dashboard page guards.
4. **Security Audit Trail (`security_audit_log`)** — Append-only security log separate from operational event reviews (`audit_log`), with recursive secret redaction and control-character sanitization.

> **Non-negotiable invariant:** Authentication and RBAC **never** override `LUMEN_DEMO_MODE=public`. Even an authenticated `admin` cannot start the API, write to the demo database, access operational storage, run live ingestion, save zones, or dispatch notifications in public demonstration mode.

## Operating Modes

Lumen distinguishes five authentication/privacy contexts:

1. **Public synthetic demonstration** (`LUMEN_DEMO_MODE=public`, the Python default when unset). Synthetic data only, read-only, isolated storage. The API refuses to start. No administrator or RBAC configuration is required, and bootstrap is disabled.
2. **Privacy-locked containment** (`Settings.privacy_locked`: `LUMEN_DEPLOYMENT_PROFILE` is `production` or `container`, OR `LUMEN_ALLOW_HEAD_BLUR_DISABLE` locks head blur in `local`). Effective head blur is enforced, non-synthetic ingestion is rejected, locally staged model files are required for enabled YOLO stages without an explicit caller-supplied backend override object, pipeline `WorkerIdStage` tagging is stripped/disabled and `correct_event_worker` is blocked (after writability and event-existence/scope checks), and raw uploads, USB/recorded calibration, review exports, `POST /runs`, `/live/*`, recorded operational media playback, and all external transfers are disabled pending owner decisions `D1`–`D11`. Authorized worker-management operations (`WorkerRegister`: `add`, `replace_tag`, `set_active`, `erase`) remain possible in non-public writable deployments, subject to the existing permission (`workers:write`) and storage checks; that reflects current code only and does not approve tag issuance or cross-camera identity pending `D3`.
3. **Local development** (`LUMEN_DEMO_MODE=normal`, `LUMEN_DEPLOYMENT_PROFILE=local`, blur unlocked). Shared-password and legacy static-key compatibility exist here. Unauthenticated API access requires the explicit `LUMEN_ALLOW_INSECURE_LOCAL_API=1` opt-in described below. The four isolated synthetic-development switches (`LUMEN_DEVELOPMENT_*`) only take effect here.
4. **Normal authenticated single-tenant deployment** (`LUMEN_DEPLOYMENT_PROFILE=production` or `container`). Per-user RBAC is mandatory: `LUMEN_AUTH_ENABLED=1` and a valid `LUMEN_AUTH_SECRET`, with an active administrator present before the API or dashboard starts. Always runs `privacy_locked`.
5. **Legacy shared-password compatibility** (`LUMEN_DASHBOARD_PASSWORD` + `LUMEN_REQUIRE_DASHBOARD_AUTH=1`). Local-only compatibility for existing workflows. It is never the recommended production path, cannot be combined with RBAC in production/container profiles, and never creates an individual identity or audit actor.

---

## Deployment Profiles and Startup Sequence

`LUMEN_DEPLOYMENT_PROFILE` accepts `local` (default), `production`, or `container`. Production and container profiles are stricter:

- `LUMEN_ALLOW_INSECURE_LOCAL_API=1` is rejected.
- In `normal` mode, `LUMEN_AUTH_ENABLED=1` and `LUMEN_AUTH_SECRET` are required.
- `LUMEN_DASHBOARD_PASSWORD` is rejected when RBAC is configured.

Authentication-enabled startup performs this sequence exactly once per process boundary:

1. Validate runtime configuration (`Settings`).
2. Initialize the identity schema through the existing migration/`create_all` path.
3. Provision the initial administrator only when `LUMEN_BOOTSTRAP_ADMIN_*` is explicitly configured.
4. Verify that a usable administrator exists.
5. Start the API or dashboard.

A disabled or temporarily locked administrator does not satisfy step 4. If authentication is enabled and no usable administrator exists, startup fails with an actionable error. Public demonstration mode skips bootstrap and the administrator requirement entirely.

---

## User Identity & Password Policy

- Stored in `users` (`src/lumen/storage/models.py`).
- Passwords are never stored in plaintext or recoverable form; they are hashed with `hashlib.scrypt` (`$scrypt$n=16384,r=8,p=1$<salt_b64>$<digest_b64>`) using a 16-byte cryptographic salt per password and verified in constant time.
- Minimum password length: 12 characters, non-blank, no null bytes, and not identical to the username.
- Account lockout: after `LUMEN_MAX_FAILED_LOGIN_ATTEMPTS` (default `5`) consecutive bad passwords, login is temporarily locked for `LUMEN_LOGIN_LOCKOUT_SECONDS` (default `300` seconds).
- Disabling an account (`is_active=False`), changing its role, or changing its password increments `token_version` and immediately revokes all active sessions for that user.

---

## Roles and Permissions

| Role | Scope |
|---|---|
| `viewer` | Read-only access to runs, events, clips, telemetry, zones, analytics, health, redacted runtime settings, and the chat assistant (`assistant:use`, gated by `external_transfer_allowed`). |
| `reviewer` | Camera-scoped (`camera_grants`) role with `runs:read`, `events:read`, `events:review`, `workers:read`, and `assistant:use`. No access to ungranted cameras. |
| `raw_custodian` | Reserved camera-scoped (`camera_grants`) role holding only `raw_media:read`. **No raw delivery routes are enabled** pending `D1`–`D5`; has no general media browsing or `assistant:use` permission. |
| `operator` | `viewer` permissions plus human event review (`events:review`), normal-mode notification dispatch (`notifications:dispatch`), and worker names (`workers:read`). |
| `engineer` | `operator` permissions plus `Upload & Run` (`pipeline:run`), `Draw Zones` (`zones:write`), `Train Models` (`models:manage`), run registration (`runs:write`), and machine telemetry ingestion (`telemetry:write`). Note: review exports (`reviews:export`) are **not** included in `pipeline:run`. |
| `admin` | All `engineer` permissions plus retention purge / database reset (`retention:purge`), user & role management (`users:read`, `users:write`), session management (`sessions:manage`), API key issuance/revocation (`api_keys:manage`), security audit log access (`audit_security:read`), isolated development review exports (`reviews:export`), the worker register (`workers:write`), and live alerts (`alerts:manage`). |

Camera grants (`PUT /admin/users/{user_id}/camera-grants` or `lumen auth set-camera-grants`) apply only to the camera-scoped roles (`reviewer` and `raw_custodian`). Permissions are defined centrally in `src/lumen/auth/rbac.py` (`PERMISSION_REGISTRY`). Self-service password updates and own-session revocation are always scoped to `actor.user_id`; admins cannot modify their own role or disable/demote the last active administrator.

---

## Session Lifecycle

Both dashboard logins and API `/auth/login` calls create a server-side record in `auth_sessions` and issue an HMAC-SHA256 signed token (`lmn1.<payload>.<sig>`) verified with `LUMEN_AUTH_SECRET`:

- **Storage:** Only the SHA-256 digest of the token is stored in `auth_sessions.token_hash`.
- **Validation:** Every API request and every Streamlit rerun verifies the HMAC signature, `token_hash`, `revoked_at is None`, absolute `expires_at`, idle timeout (`last_seen_at + LUMEN_SESSION_IDLE_TIMEOUT_SECONDS`), `user.is_active`, and `user.token_version`.
- **Defaults:**
  - Absolute lifetime (`LUMEN_SESSION_TTL_SECONDS`): `28800` (8 hours)
  - Idle timeout (`LUMEN_SESSION_IDLE_TIMEOUT_SECONDS`): `3600` (1 hour)
  - Max concurrent active sessions per user (`LUMEN_MAX_CONCURRENT_SESSIONS`): `5` (oldest active session revoked when exceeded)
- **Anti-fixation:** Every login generates a fresh `session_id` and replaces any prior session state.
- **Revocation:** Logout (`POST /auth/logout` or dashboard **Sign out**), admin revocation (`POST /admin/sessions/{session_id}/revoke`), password reset, role change, and account disable all revoke sessions immediately in the database.

---

## API Authentication

- **Public endpoint:** `GET /health` (liveness/database ping only; returns generic `503` `database unavailable: [REDACTED]` on failure), `POST /auth/login`.
- **Fail-closed default:** All operational endpoints require `Authorization: Bearer <token>` or `X-API-Key: <key>` unless the explicit local-development opt-in below is active. There is **no** implicit unauthenticated ADMIN fallback and no inference that a loopback `LUMEN_HOST` makes an externally bound ASGI server safe.
- **Live-worker key restriction:** API keys listed in `LUMEN_LIVE_WORKER_CAMERA_KEYS` are restricted exclusively to `/live/*` endpoints (`allow_live_worker=True`). Using a mapped key on any other endpoint (including `POST /runs`) returns `403` and logs `authz.denied` (`reason: "live_worker_only"`). Revoke the key before removing its mapping.
- **Privacy-locked API containment and check ordering (`Settings.privacy_locked`):**
  - `GET /runs` redacts network URIs to `stream://redacted` (or preserves `live://camera/<id>`) and replaces local file `video_path` with `recording://withheld`.
  - `POST /runs` validation and status-code order depends on the request:
    - **Schema-invalid request bodies** failing `RunManifest` validation (`src/lumen/schemas.py`, `LumenModel` with `extra="forbid"` to reject unknown fields, plus timestamp/status/hash invariants) can return HTTP `422` before the `create_run` handler executes (before handler-level `privacy_locked` or path validation).
    - **Authentication and authorization** (`require_permission(Permission.RUNS_WRITE)`) return `401` for missing/invalid credentials or `403` when the caller lacks `runs:write` or uses a mapped live-worker key restricted to `/live/*`.
    - **For a valid manifest that passes auth:** the handler first checks `privacy_locked` and returns `403` (`run registration is disabled pending media approval`); next it validates the resolved target path and returns `400 Bad Request` (`run_id must stay within LUMEN_OUTPUT_DIR`) if `target == output_root`, lies outside `LUMEN_OUTPUT_DIR`, or falls inside a prohibited raw-upload root (`<output_dir>/uploads` or `*-raw-development`); finally `DuplicateRunError` returns `409 Conflict`, and success returns `201 Created`.
    - Do not assume every invalid request follows the same status-code path.
  - `GET /clips/{clip_id}` runs `require_permission(Permission.EVENTS_READ)` first (`401` unauthenticated; `403` lacking `events:read` or using a mapped live-worker key). Next, `privacy_locked` returns `404` (`clip unavailable pending provenance review`). Otherwise missing/out-of-scope clips, unresolvable paths, raw upload roots, and missing files return `404`; served files include `Cache-Control: private, no-store`.
  - `/live/*` ordering: if `LUMEN_LIVE_INGESTION_ENABLED` is false at `create_app()` startup, `live_router` is not mounted and FastAPI returns `404` before auth dependencies run. When `live_router` is mounted, authentication and worker-key validation run before privacy/ingestion checks in `_root()`: missing/invalid/expired/ambiguous credentials return `401`, callers lacking `runs:write` or failing `_worker()` (must be `api_key`, mapped in `LUMEN_LIVE_WORKER_CAMERA_KEYS`, with exact permissions `{runs:write}`) return `403`, and valid mapped worker-key requests subsequently receive `404` when `privacy_locked` or `live_ingestion_enabled` is false.
  - `/live/*` unavailability (`503` vs `422`): on live ingestion endpoints (`/live/runs/{id}/events`, `/start`, `/finish`), HTTP `422` represents invalid schemas or invalid/corrupt media, whereas HTTP `503` represents transient/infrastructure unavailability. `PUT /live/runs/{id}/events` returns `503` for missing or unavailable `ffprobe`/`ffmpeg`, validation `subprocess.TimeoutExpired`, staging/storage `OSError`, and a busy validation concurrency slot (`_upload_slots`, capacity 2), and `/start`, `/events`, and `/finish` (including ownership lookups) return `503` for database persistence unavailability (`SQLAlchemyError`/`StorageError`).
- **CLI review exports:** `lumen data export-reviews` and `lumen train-from-reviews` require `LUMEN_DEVELOPMENT_REVIEW_EXPORT=1` in unlocked `local` `normal` mode, a named account's API key passed via `LUMEN_REVIEW_EXPORT_API_KEY` holding `reviews:export` (`admin` only), and a fail-closed security audit write (`reviews.export_requested` / `reviews.training_export_requested`).
- **Explicit local development opt-in:** Set `LUMEN_ALLOW_INSECURE_LOCAL_API=1` to allow unauthenticated loopback-only access when no authentication is configured and no users exist. It is disabled by default and requires all of: `LUMEN_DEPLOYMENT_PROFILE=local`, a loopback `LUMEN_HOST`, `LUMEN_TRUSTED_PROXY_HEADERS=0`, and a loopback request peer. It is rejected in production/container profiles, on non-loopback configuration or bind with `lumen serve`, and whenever a proxy header is trusted. It never applies in public demonstration mode.
- **Administrative endpoints (`/admin/*`) and account endpoints (`/auth/me`, `/auth/password`, `/auth/sessions`, `/auth/api-keys`):** Always require real authenticated credentials, even under the local opt-in.
- **User-scoped API keys:** Generated via `POST /admin/users/{user_id}/api-keys` or `lumen auth create-api-key`. Keys are prefixed `lmn_k_...`, hashed with SHA-256 before storage, bounded by expiration (`LUMEN_API_KEY_MAX_TTL_DAYS`, default `365`), revocable, and optionally scoped to a subset of the owner's role permissions. The raw secret is returned once on creation and never stored or logged.
- **Legacy static API keys:** `LUMEN_API_KEY`, `LUMEN_VIEWER_API_KEY`, `LUMEN_REVIEWER_API_KEY`, `LUMEN_ADMIN_API_KEY` remain supported for existing single-key integrations (`LUMEN_REVIEWER_API_KEY` maps to `operator`). They are a local/legacy integration path, not a per-user identity, and cannot manage users, sessions, API keys, or security audit logs.

The API and dashboard share the same identity, session, RBAC, and audit service, but they authenticate differently: the API accepts bearer session tokens and API keys per request, while the Streamlit dashboard stores only a signed server-validated session token in `st.session_state` and re-validates it on every rerun.

---

## Dashboard Authentication & Known Framework Limitations

- When user accounts exist or `LUMEN_AUTH_ENABLED=1` / `LUMEN_AUTH_SECRET` is set, `src/lumen/dashboard/app.py` (`enforce_dashboard_auth`) renders a username/password sign-in form and validates the session token server-side on every rerun.
- Authentication-enabled dashboard startup also runs the shared administrator gate: if no usable administrator exists, the dashboard refuses to render and shows the actionable startup error.
- **RBAC permissions vs sidebar visibility (`build_navigation` in `src/lumen/dashboard/app.py`):**
  - **Camera-scoped roles (`reviewer` and `raw_custodian`):** `AuthContext.camera_scope` returns `camera_grants` (always a non-`None` `frozenset[str]`) for both roles. In non-public mode, `build_navigation` returns **only** the `Camera & review` group containing `Live Monitoring` and `Events & Review` (default `Live Monitoring`). No other core pages, no `Upload & Process` tool group, and no `Demo Mode (Replay)` group are registered. Consequently:
    - `reviewer` holds `runs:read`, `events:read`, `events:review`, `workers:read`, and `assistant:use`, but `Assistant` is **omitted** from its camera-scoped sidebar despite holding the permission.
    - `raw_custodian` holds only `raw_media:read` (not `runs:read` or `events:read`), yet `Live Monitoring` and `Events & Review` still appear in its sidebar and deny access on load via `require_dashboard_access(...)`.
  - **Unscoped roles (`viewer`, `operator`, `engineer`, `admin`):** In non-public mode, all 8 core pages appear in `Core Operations` and all 3 demo pages appear in `Demo Mode (Replay)` regardless of role (pages lacking required permissions enforce `require_dashboard_access(...)` on load). Tool pages (`Upload & Run`, `Draw Zones`, `Assistant`, `Train Models`, `Alerts`, `Workers`) are filtered into `Upload & Process` by `auth_context.can(...)`; unauthorized tool pages remain registered with `visibility="hidden"` so direct URL navigation hits the page's server-side RBAC check and logs `authz.denied`.
- All mutating controls also check `require_backend_permission(...)` before calling repository or pipeline functions.
- **Privacy-locked and development-gate enforcement:**
  - `Upload & Run` requires `LUMEN_DEVELOPMENT_RAW_UPLOAD=1` in unlocked `local` `normal` mode (`raw_upload_allowed`).
  - `RetiredEvidenceVideoMiddleware` (owned by `src/lumen/dashboard/evidence_media.py` and mounted on Streamlit's `st.App` in `src/lumen/dashboard/compose_app.py`, not FastAPI) returns `404` for `/_stcore/upload_file/` when `not settings.raw_upload_allowed`, and returns `401` for `/media/*` when `(settings.privacy_locked or path.endswith(".mp4")) and not settings.is_public_demo` (with `PRIVATE_MEDIA_HEADERS`). When `privacy_locked` is false in non-public mode, only `/media/*.mp4` is blocked by the middleware.
  - `Draw Zones` live USB camera calibration has been removed (`capture_calibration_frame()` always denies raw calibration, even for `raw_custodian`). On the dashboard **Draw Zones** page, recorded calibration requires `raw_upload_allowed`, `recorded_calibration_allowed`, **and** `auth_method == "local_open"`. By contrast, CLI `lumen zones draw` checks only non-public mode and `recorded_calibration_allowed` (it does not require `raw_upload_allowed` or `local_open`).
  - `Analytics & Reports` review export (`src/lumen/dashboard/app_pages/analytics_reports.py`) hides the export panel unless `review_export_allowed`, `not repository.read_only`, `auth_ctx.can(Permission.REVIEW_EXPORT)`, and `auth_ctx.is_authenticated` all hold. On submit, it calls `require_backend_permission(auth_ctx, Permission.REVIEW_EXPORT)`, requires a named `session` (`auth_ctx.auth_method == "session"`) and a writable auth/audit backend (`auth_service is not None and not auth_service.read_only`), and writes a fail-closed `reviews.export_requested` audit record before calling `export_review_training` (which also re-checks `review_export_allowed`).
  - `Train Models` (`src/lumen/dashboard/app_pages/train_models.py`) guards page access with `require_dashboard_access(Permission.MODELS_MANAGE, allow_public_demo=True)` (returning early with an empty state when `is_public_demo` is true) and disables each **Train** button unless dataset minimums are met, live detection is stopped, no job is running, `review_export_allowed` is true, and `auth.can(Permission.REVIEW_EXPORT)` holds (the button state does not separately check `repository.read_only` or `auth.is_authenticated`). On action, `_apply()` calls `require_backend_permission(auth, Permission.MODELS_MANAGE)`; for `model.training_started`, it additionally calls `require_backend_permission(auth, Permission.REVIEW_EXPORT)`, requires a named `session` (`auth.auth_method == "session"`) and a writable auth/audit backend (`audit is not None and not audit.read_only`), and writes a fail-closed `reviews.training_export_requested` audit record before calling `start_training` (which, like `run_job`, also re-checks `review_export_allowed`).
  - `Assistant` and `Alerts` Telegram delivery require `external_transfer_allowed`.
  - `evidence_media` and `camera_wall_media` withhold recorded media when `privacy_locked` and exclude raw upload roots (`is_raw_upload_path`).
  - `correct_event_worker` (`src/lumen/storage/repository.py`) runs `_ensure_writable()` (`ReadOnlyError` on read-only repos) and `get_event()` (`EventNotFoundError` if missing or out of camera scope) **before** checking `privacy_locked` (`StorageError`); after passing those checks, `workers.correct_event()` can still raise `WorkerError` for invalid note, unknown worker, or unchanged identity. By contrast, `WorkerRegister` (`add`, `replace_tag`, `set_active`, `erase`) and the `Workers` dashboard page (`src/lumen/dashboard/app_pages/workers.py`) do **not** currently check `privacy_locked`, so authorized worker-management operations remain possible in non-public writable deployments, subject to the existing permission (`workers:write`) and storage checks. This describes current implementation behavior only and is not policy approval for worker-tag issuance or cross-camera identity while `D3` remains open.

### Direct Dashboard Links

Dashboard navigation separates four distinct layers (`src/lumen/dashboard/app.py`, `src/lumen/auth/context.py`, `src/lumen/auth/rbac.py`):

1. **RBAC permissions** — effective capability sets in `ROLE_PERMISSIONS` (for example, `reviewer` holds `assistant:use`; `raw_custodian` holds only `raw_media:read`).
2. **Pages registered in navigation** — `build_navigation()` registers different page sets by mode and role. In non-public mode, camera-scoped roles (`reviewer` and `raw_custodian`, where `AuthContext.camera_scope is not None`) register **only** `Live Monitoring` and `Events & Review` under `Camera & review` — `Overview`, other core pages, `Upload & Process` tool pages (including `Assistant`), and `Demo Mode (Replay)` are **not** registered for them. Unscoped roles (`viewer`, `operator`, `engineer`, `admin`) register all 8 core pages, all 3 demo pages, and authorized tool pages (with unauthorized tool pages kept registered as `visibility="hidden"`).
3. **Default page selection** — the registered default page is **`Live Monitoring`** for camera-scoped roles in non-public mode, and **`Overview`** for unscoped roles and public demo mode. Unknown or missing page paths resolve against the active role's registered navigation (they do **not** fall back to `Overview` for camera-scoped roles, because `Overview` is not registered for them).
4. **Direct page access and page-level authorization** — opening a registered dashboard URL directly presents the sign-in gate before the requested page runs. During sign-in, `_register_login_navigation()` registers `(*PAGES, *TOOL_PAGES, *DEMO_PAGES)` with navigation hidden and keeps the selected page in the current WebSocket session. After valid credentials, the rerun validates the session and resolves that page through the role's `build_navigation()` result and page-level `require_dashboard_access(...)` checks. A registered but unauthorized page displays its access-denied message (for example, `raw_custodian` visiting `Live Monitoring` or `Events & Review`, or an unscoped role hitting a hidden tool route). On an unknown path, Streamlit displays its standard dismissible Page not found notice and selects that role's registered default page. The dashboard ignores return URLs supplied in query parameters or credentials.

The authenticated container launcher serves Streamlit's HTML shell with the
same-origin root as the backend base for registered deep links. The browser
uses root health, host-config, and WebSocket endpoints. Requests to the two
probe endpoints under registered page paths redirect to their root
counterparts, which serve Streamlit's original responses. This setup targets
a dashboard mounted at the origin root. It uses Streamlit's frontend host
preamble, so rerun HTTPS browser checks when upgrading Streamlit.

Run `python -m pytest -q tests/test_dashboard_direct_links_browser.py` with
Playwright and Chromium installed. Set `LUMEN_REVIEW_DASHBOARD_URL` and
`LUMEN_REVIEW_API_URL` to the isolated HTTPS origins and load
`LUMEN_REVIEW_ACCOUNTS` as a JSON object mapping `admin`, `operator`, and
`viewer` to their username/password pairs. Use a trusted review CA for the API
requests and the trusted CA or `LUMEN_REVIEW_CERT_SPKI` for Chromium.

### Legacy Shared-Password Compatibility

`LUMEN_DASHBOARD_PASSWORD` with `LUMEN_REQUIRE_DASHBOARD_AUTH=1` is retained only so existing local workflows keep working. It is explicitly classified as legacy/local compatibility:

- It is accepted only in the `local` deployment profile.
- Production/container profiles reject it, and it cannot be combined with RBAC there.
- When per-user authentication is active, the dashboard ignores the shared password entirely; it never grants a per-user identity, role, or individual audit attribution.
- The shared-password path records actor `dashboard:shared` with `user_id=None`, clearly distinguishing it from per-user sessions.
- It does not bypass public demonstration mode restrictions, session validation, or RBAC checks on the pages it can reach.

### Known Streamlit Limitation
Streamlit 1.68 executes over a stateful WebSocket and does not expose a native server-side `Set-Cookie` HTTP header API for custom authentication. Lumen stores only the signed, server-validated session token in server-side `st.session_state` (never in URL query parameters and never trusting client-side role flags). Consequently, a full browser page refresh or a direct link in a new tab opens a new WebSocket session and requires signing in again unless an external reverse proxy or OIDC gateway is deployed in front of Streamlit. A link opened from the dashboard sidebar stays within the current session.

---

## Initial Administrator Provisioning

Lumen **never** creates a default administrator with a hardcoded password. Provision the first admin explicitly:

### Option A — Interactive or Secret-File CLI (recommended)
```bash
export LUMEN_DEMO_MODE=normal
export LUMEN_AUTH_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
lumen db migrate
lumen auth bootstrap-admin --username admin --email admin@example.com
```
For automated scripts without interactive TTY input, pass `--password-file /run/secrets/admin_pw` or `--password-env ADMIN_BOOTSTRAP_PW` (passwords are never passed as plain CLI flags). Repeated invocations fail safely once users exist.

### Option B — Container Startup Environment Bootstrap (first start only)
In container deployments (`deploy/entrypoint.sh`), set:
```bash
LUMEN_DEMO_MODE=normal
LUMEN_DEPLOYMENT_PROFILE=production   # or container
LUMEN_AUTH_ENABLED=1
LUMEN_AUTH_SECRET="<at-least-32-random-characters>"
LUMEN_BOOTSTRAP_ADMIN_USERNAME="admin"
LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE="/run/secrets/admin_password"
```
The entrypoint runs `lumen auth startup-check` before Streamlit starts. It validates configuration, initializes the schema, provisions the administrator only when `users` is empty, and then verifies that an active administrator exists. Repeated starts skip provisioning and never overwrite or reset existing accounts. Partial bootstrap configuration (for example, a username without a password source) fails closed with a clear error. Remove all `LUMEN_BOOTSTRAP_ADMIN_*` variables (username, password variable/file, email, display name) together after the first successful start once durable/persistent identity storage is confirmed; leaving only the username fails subsequent startups.

`lumen auth startup-check` is also the correct pre-flight for API deployments and direct ASGI usage. If authentication is enabled and no usable administrator exists, both `create_app()` and `lumen serve` refuse to start.

In the [single-host Compose topology](DEPLOYMENT_COMPOSE.md), explicitly
provision the administrator in a one-off container before starting the services.
The dashboard and API share one signing secret and identity store. Both verify
the active administrator on startup, and neither long-running service receives
the bootstrap password.

---

## Database Migrations

Lumen tracks schema versions in `schema_migrations` (`src/lumen/storage/migrations.py`):
- `0001_core_tables` — `runs`, `events`, `clips`, `audit_log`, `machine_states`
- `0002_auth_rbac_audit` — `users`, `auth_sessions`, `api_keys`, `security_audit_log`
- `0003_evidence_deletion_outbox` — durable evidence deletion outbox for purge retries
- `0004_live_and_camera_scope` — `live_runs`, `live_event_receipts`, `camera_grants`, and `worker_alias_bindings` (live ingestion receipts, camera grants, and legacy worker alias bindings)
- `0005_worker_identity` — worker register, tags, and event-worker links

Existing Phase 1 databases are upgraded non-destructively (new tables and indexes are added with `checkfirst=True` without dropping or modifying existing rows). Rehearse upgrades on a database copy first. Inspect or run migrations explicitly via:
```bash
lumen db status
lumen db migrate
```

---

## Environment Configuration Reference

| Variable | Default | Purpose |
|---|---|---|
| `LUMEN_DEPLOYMENT_PROFILE` | `local` | `local`, `production`, or `container`. Production/container require explicit RBAC in normal mode, engage `privacy_locked`, and reject the local unauthenticated API opt-in and legacy shared password. |
| `LUMEN_ALLOW_HEAD_BLUR_DISABLE` | `1` (`0` in `Dockerfile`) | Values other than `1`/`true`/`yes`/`on` lock head blur and engage `privacy_locked` even in `local` profile. Process environment overrides `.env`. |
| `LUMEN_DEVELOPMENT_RAW_UPLOAD` | `false` | Isolated synthetic-development switch only. Enables dashboard uploads to `<output_dir.name>-raw-development`. Ineffective when `public` or `privacy_locked`. |
| `LUMEN_DEVELOPMENT_RECORDED_CALIBRATION` | `false` | Isolated synthetic-development switch only. Enables recorded zone calibration (CLI `lumen zones draw` checks this plus non-public mode; dashboard **Draw Zones** also requires `raw_upload_allowed` and `local_open`). Ineffective when `public` or `privacy_locked`. |
| `LUMEN_DEVELOPMENT_REVIEW_EXPORT` | `false` | Isolated synthetic-development switch only. Enables audited review exports and review-derived training (`reviews:export`). Ineffective when `public` or `privacy_locked`. |
| `LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER` | `false` | Isolated synthetic-development switch only. Enables assistant, Telegram, native network decoder, live-stream proxy, and `live_worker --api-url`. Ineffective when `public` or `privacy_locked`. |
| `LUMEN_REVIEW_EXPORT_API_KEY` | unset | Named account API key with `reviews:export` required by `lumen data export-reviews` and `lumen train-from-reviews` when `review_export_allowed` is true. |
| `LUMEN_AUTH_ENABLED` | unset (`auto`) | Set `1` to enforce per-user authentication even before users are created. Required in normal-mode production/container profiles (`0` conflicts with `LUMEN_REQUIRE_DASHBOARD_AUTH=1` or `LUMEN_REQUIRE_API_AUTH=1`). |
| `LUMEN_ALLOW_INSECURE_LOCAL_API` | `false` | Explicit local-development opt-in for unauthenticated loopback-only API access. Disabled by default; rejected outside the `local` profile, on non-loopback hosts/binds, and with trusted proxy headers. |
| `LUMEN_REQUIRE_API_AUTH` | unset (`auto`) | Set `1` to fail closed if neither `LUMEN_AUTH_SECRET` nor an API key is configured. |
| `LUMEN_AUTH_SECRET` | unset | HMAC-SHA256 signing secret (required when user/session auth is active; minimum 32 non-blank characters; obvious placeholders and repeated values are rejected). General-purpose APIs remain fail-closed without it. |
| `LUMEN_DASHBOARD_PASSWORD` | unset | Legacy shared dashboard password. Local/`LUMEN_DEPLOYMENT_PROFILE=local` compatibility only; never recommended for production and rejected alongside RBAC in production/container profiles. |
| `LUMEN_BOOTSTRAP_ADMIN_USERNAME` | unset | Optional first-start administrator username. Providing any bootstrap variable without the required companions fails startup. |
| `LUMEN_BOOTSTRAP_ADMIN_PASSWORD` / `_FILE` | unset | Exactly one password source for the optional first-start administrator. Files are read without following symlinks and are size-bounded. Never committed or logged. |
| `LUMEN_BOOTSTRAP_ADMIN_EMAIL` / `_DISPLAY_NAME` | unset | Optional first-start administrator metadata. |
| `LUMEN_AUTH_DATABASE_URL` | unset (`effective_database_url`) | Optional separate database URL for identity/session/security audit tables. When set to a different DB than `LUMEN_DATABASE_URL`, `POST /retention/purge` rejects authenticated non-dry-run purges with `503`, and `PATCH /events/{id}/review` security-audit writes are not transactional with operational DB writes (see **Security Audit Logging**). |
| `LUMEN_SESSION_TTL_SECONDS` | `28800` | Absolute session lifetime in seconds (60–2592000). |
| `LUMEN_SESSION_IDLE_TIMEOUT_SECONDS` | `3600` | Idle inactivity timeout in seconds (30–86400; must not exceed `LUMEN_SESSION_TTL_SECONDS`). |
| `LUMEN_MAX_CONCURRENT_SESSIONS` | `5` | Max concurrent active sessions per user (`0` = unlimited). |
| `LUMEN_MAX_FAILED_LOGIN_ATTEMPTS` | `5` | Consecutive failed logins before temporary lockout. |
| `LUMEN_LOGIN_LOCKOUT_SECONDS` | `300` | Temporary lockout duration in seconds. |
| `LUMEN_API_KEY_MAX_TTL_DAYS` | `365` | Maximum lifetime for issued user API keys. |
| `LUMEN_SCRYPT_N` / `_R` / `_P` | `16384` / `8` / `1` | Password hashing cost parameters (minimums enforced). |
| `LUMEN_TRUSTED_PROXY_HEADERS` | `false` | Trust `X-Forwarded-For` for client IP audit logging only behind a trusted reverse proxy. |

---

## Security Audit Logging

Security-relevant actions are recorded in `security_audit_log` with `event_uuid`, `actor_user_id`, `actor_label`, `action`, `target_type`, `target_id`, `outcome` (`success` / `denied` / `failure`), `request_id`, `source_ip`, `metadata_json`, and UTC `created_at`:
- Authentication: `auth.login.success`, `auth.login.failure`, `auth.logout`, `auth.session.revoked`, `auth.bearer.rejected`, `auth.api_key.rejected`
- Authorization: `authz.denied`
- Identity & Credentials: `bootstrap.admin_provisioned`, `user.created`, `user.disabled`, `user.enabled`, `user.role_changed`, `user.password_changed`, `user.password_change_failed`, `api_key.created`, `api_key.revoked`
- Operations & Admin: `event.reviewed`, `pipeline.run_registered`, `pipeline.run_completed`, `config.zones_saved`, `admin.retention_purge`, `admin.clear_database`

All metadata passes through `sanitize_metadata()` which strips control characters and redacts any sensitive key names (`password`, `secret`, `token`, `api_key`, `authorization`, `cookie`, etc.) and token-shaped values (`lmn1.*`, `lmn_k_*`, `Bearer ...`). Security-critical mutations write audit rows inside the same database transaction (`fail_closed=True`) so a mutation cannot commit without its audit record.

**Split-database limitation:** Transactional security auditing for operational mutations requires a **shared-database topology** (`auth_service._database is repo.database`, i.e., `LUMEN_AUTH_DATABASE_URL` unset or pointing to the same database as `LUMEN_DATABASE_URL`). When operational and identity databases differ, `POST /retention/purge` refuses authenticated non-dry-run purges with HTTP `503`, while `PATCH /events/{id}/review` (`fail_closed=False`) writes its `security_audit_log` row in a separate database transaction *after* the operational write commits. Use a single shared database if you require atomic, rollback-coupled security auditing for review mutations and retention purges.

---

## Public Demo Mode Behavior

When `LUMEN_DEMO_MODE=public` (the default if unset):
- `create_app()` and `lumen serve` refuse to start.
- `lumen auth bootstrap-admin`, `create-user`, `set-role`, `disable-user`, `enable-user`, `reset-password`, `create-api-key`, `revoke-api-key`, `revoke-session`, and `lumen db migrate` fail closed.
- The dashboard opens `lumen_demo.db` with `read_only=True`, caps any authenticated user's effective permissions to read-only (`PUBLIC_DEMO_READ_PERMISSIONS`), hides `Upload & Run` / `Draw Zones` / admin panels, and blocks all writes, uploads, reviews, and notifications.
