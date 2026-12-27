# Lumen Authentication, Authorization, and Audit Architecture

## Overview

Lumen separates **mode isolation** (`LUMEN_DEMO_MODE=public` vs `normal`) from **identity and authorization** (`lumen.auth`):

1. **Identity (`users`)** — Persistent user accounts with UUIDs, normalized unique usernames and optional emails, display names, roles, active/disabled flags, `token_version` invalidation counters, and scrypt password hashes (`hashlib.scrypt`, RFC 7914).
2. **Central Authentication Service (`lumen.auth.service.AuthService`)** — Single backend shared by the FastAPI API, Streamlit dashboard, and Typer CLI for credential verification, lockout handling, session issuance/validation/revocation, API key management, and initial administrator provisioning.
3. **RBAC (`lumen.auth.rbac`)** — Centralized `Role` and `Permission` registry enforced at backend service/API boundaries and dashboard page guards.
4. **Security Audit Trail (`security_audit_log`)** — Append-only security log separate from operational event reviews (`audit_log`), with recursive secret redaction and control-character sanitization.

> **Non-negotiable invariant:** Authentication and RBAC **never** override `LUMEN_DEMO_MODE=public`. Even an authenticated `admin` cannot start the API, write to the demo database, access operational storage, run live ingestion, save zones, or dispatch notifications in public demonstration mode.

## Operating Modes

Lumen distinguishes four authentication contexts:

1. **Public synthetic demonstration** (`LUMEN_DEMO_MODE=public`, the Python default when unset). Synthetic data only, read-only, isolated storage. The API refuses to start. No administrator or RBAC configuration is required, and bootstrap is disabled.
2. **Local development** (`LUMEN_DEMO_MODE=normal`, `LUMEN_DEPLOYMENT_PROFILE=local`, the default profile). Shared-password and legacy static-key compatibility exist here. Unauthenticated API access requires the explicit `LUMEN_ALLOW_INSECURE_LOCAL_API=1` opt-in described below.
3. **Normal authenticated single-tenant deployment** (`LUMEN_DEPLOYMENT_PROFILE=production` or `container`). Per-user RBAC is mandatory: `LUMEN_AUTH_ENABLED=1` and a valid `LUMEN_AUTH_SECRET`, with an active administrator present before the API or dashboard starts.
4. **Legacy shared-password compatibility** (`LUMEN_DASHBOARD_PASSWORD` + `LUMEN_REQUIRE_DASHBOARD_AUTH=1`). Local-only compatibility for existing workflows. It is never the recommended production path, cannot be combined with RBAC in production/container profiles, and never creates an individual identity or audit actor.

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
| `guest` | Only the Try Lumen page: detection on their own device's camera (`live:own_camera`). No runs, events, media, assistant, settings, or API data. See [Try Lumen](GUEST_EXPERIENCE.md). |
| `viewer` | Read-only access to runs, events, clips, telemetry, zones, analytics, health, redacted runtime settings, the chat assistant (`assistant:use`), and detection on their own device's camera (`live:own_camera`). Viewers cannot watch the shared live camera. |
| `reviewer` | Runs, events, evidence, reviews, worker names, the assistant, and live cameras (`live:watch`), limited to the cameras assigned to the account. No Try Lumen page. |
| `operator` | `viewer` permissions plus the shared live camera (`live:watch`), human event review (`events:review`) and normal-mode notification dispatch (`notifications:dispatch`), and worker names (`workers:read`). |
| `engineer` | `operator` permissions plus `Upload & Run` (`pipeline:run`), `Draw Zones` (`zones:write`), `Train Models` (`models:manage`), run registration (`runs:write`), machine telemetry ingestion (`telemetry:write`), original videos without blur (`runs:original`), rule drafts (`rules:draft`), and report schedules (`reports:schedule`). |
| `admin` | All `engineer` permissions plus retention purge / database reset (`retention:purge`), user & role management (`users:read`, `users:write`), session management (`sessions:manage`), API key issuance/revocation (`api_keys:manage`), security audit log access (`audit_security:read`), the worker register (`workers:write`), live alerts (`alerts:manage`), visitor detection (`guests:manage`), and releases of rules (`rules:publish`). |

Four permissions came with the features of December 2026. None of them changed an older one, and an account gets them only through
its role. API keys can be scoped to them, but no API operation uses the last three yet.

| Permission | Roles | Allows | Checked in |
|---|---|---|---|
| `runs:original` | engineer, admin | Watching the original video of a recording, which has no head blur ([Playback](PLAYBACK.md)) | `dashboard/playback.py` before an address is made, `dashboard/evidence_media.py` for every request of the file |
| `rules:draft` | engineer, admin | Writing, changing, and trying own rule drafts, and asking for a release ([Rule builder](RULE_BUILDER.md)) | `dashboard/rule_drafts.py`, `rule_replay.py`, and `rule_releases.py` for every action, together with the camera scope |
| `rules:publish` | admin | Approving, refusing, releasing, and going back to rules ([Rule releases](RULE_RELEASE.md)) | `dashboard/rule_releases.py` for every action, together with the camera scope |
| `reports:schedule` | engineer, admin | Planning reports that are made by themselves. Other readers also need `users:read` ([Report schedules](REPORT_SCHEDULES.md)) | `dashboard/report_schedules.py`, and again by the worker before each report |

Changing a camera position needs `zones:write`, as saving zones does ([Camera positions](CAMERA_GEOMETRY.md)).

Guests belong to no role group in the code, so a new permission reaches them only when it names them. Roles are stored as text in `users.role`; the `guest` role needed no migration.

`live:watch` guards both live routes (`/_lumen/usb-camera/…` and `/_lumen/live/…`). Live streams and long file downloads check the session again every 10 seconds and stop when access has ended.

Permissions are defined centrally in `src/lumen/auth/rbac.py` (`PERMISSION_REGISTRY`). Self-service password updates and own-session revocation are always scoped to `actor.user_id`; admins cannot modify their own role or disable/demote the last active administrator.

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

- **Public endpoint:** `GET /health` (liveness/database ping only), `POST /auth/login`.
- **Fail-closed default:** All operational endpoints require `Authorization: Bearer <token>` or `X-API-Key: <key>` unless the explicit local-development opt-in below is active. There is **no** implicit unauthenticated ADMIN fallback and no inference that a loopback `LUMEN_HOST` makes an externally bound ASGI server safe.
- **Explicit local development opt-in:** Set `LUMEN_ALLOW_INSECURE_LOCAL_API=1` to allow unauthenticated loopback-only access when no authentication is configured and no users exist. It is disabled by default and requires all of: `LUMEN_DEPLOYMENT_PROFILE=local`, a loopback `LUMEN_HOST`, `LUMEN_TRUSTED_PROXY_HEADERS=0`, and a loopback request peer. It is rejected in production/container profiles, on non-loopback configuration or bind with `lumen serve`, and whenever a proxy header is trusted. It never applies in public demonstration mode.
- **Administrative endpoints (`/admin/*`) and account endpoints (`/auth/me`, `/auth/password`, `/auth/sessions`, `/auth/api-keys`):** Always require real authenticated credentials, even under the local opt-in.
- **User-scoped API keys:** Generated via `POST /admin/users/{user_id}/api-keys` or `lumen auth create-api-key`. Keys are prefixed `lmn_k_...`, hashed with SHA-256 before storage, bounded by expiration (`LUMEN_API_KEY_MAX_TTL_DAYS`, default `365`), revocable, and optionally scoped to a subset of the owner's role permissions. The raw secret is returned once on creation and never stored or logged.
- **Legacy static API keys:** `LUMEN_API_KEY`, `LUMEN_VIEWER_API_KEY`, `LUMEN_REVIEWER_API_KEY`, `LUMEN_ADMIN_API_KEY` remain supported for existing single-key integrations (`LUMEN_REVIEWER_API_KEY` maps to `operator`). They are a local/legacy integration path, not a per-user identity, and cannot manage users, sessions, API keys, or security audit logs.

The API and dashboard share the same identity, session, RBAC, and audit service, but they authenticate differently: the API accepts bearer session tokens and API keys per request, while the Streamlit dashboard stores only a signed server-validated session token in `st.session_state` and re-validates it on every rerun.

---

## Dashboard Authentication & Known Framework Limitations

- When user accounts exist or `LUMEN_AUTH_ENABLED=1` / `LUMEN_AUTH_SECRET` is set, `src/lumen/dashboard/app.py` (`enforce_dashboard_auth`) renders a username/password sign-in form and validates the session token server-side on every rerun.
- Authentication-enabled dashboard startup also runs the shared administrator gate: if no usable administrator exists, the dashboard refuses to render and shows the actionable startup error.
- Unauthorized pages (`Upload & Run`, `Draw Zones`, `Workers`) are hidden from sidebar navigation and enforce `require_dashboard_access(...)` inside each page's `render()` so direct URL navigation renders `403 Access Denied` and logs an `authz.denied` security audit event.
- All mutating controls also check `require_backend_permission(...)` before calling repository or pipeline functions.

### Direct Dashboard Links

Opening a registered dashboard URL directly presents the sign-in gate before
the requested page runs. During sign-in, Streamlit registers the existing page
list with navigation hidden and keeps the selected page in the current
WebSocket session. After valid credentials, the rerun validates the session
and resolves that page through the normal navigation and page-level permission
checks. A restricted page displays its existing access-denied message.
Streamlit selects Overview for missing or unknown pages. On an unknown path,
it displays its standard dismissible Page not found notice. The dashboard
ignores return URLs supplied in query parameters or credentials.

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
The entrypoint runs `lumen auth startup-check` before Streamlit starts. It validates configuration, initializes the schema, provisions the administrator only when `users` is empty, and then verifies that an active administrator exists. Repeated starts skip provisioning and never overwrite or reset existing accounts. Partial bootstrap configuration (for example, a username without a password source) fails closed with a clear error. Remove the bootstrap password variable or file after the first successful start where the platform supports it.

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

Existing Phase 1 databases are upgraded non-destructively (new tables and indexes are added with `checkfirst=True` without dropping or modifying existing rows). Inspect or run migrations explicitly via:
```bash
lumen db status
lumen db migrate
```

---

## Environment Configuration Reference

| Variable | Default | Purpose |
|---|---|---|
| `LUMEN_DEPLOYMENT_PROFILE` | `local` | `local`, `production`, or `container`. Production/container require explicit RBAC in normal mode and reject the local unauthenticated API opt-in and legacy shared password. |
| `LUMEN_AUTH_ENABLED` | unset (`auto`) | Set `1` to enforce per-user authentication even before users are created. Required in normal-mode production/container profiles (`0` conflicts with `LUMEN_REQUIRE_DASHBOARD_AUTH=1` or `LUMEN_REQUIRE_API_AUTH=1`). |
| `LUMEN_ALLOW_INSECURE_LOCAL_API` | `false` | Explicit local-development opt-in for unauthenticated loopback-only API access. Disabled by default; rejected outside the `local` profile, on non-loopback hosts/binds, and with trusted proxy headers. |
| `LUMEN_REQUIRE_API_AUTH` | unset (`auto`) | Set `1` to fail closed if neither `LUMEN_AUTH_SECRET` nor an API key is configured. |
| `LUMEN_AUTH_SECRET` | unset | HMAC-SHA256 signing secret (required when user/session auth is active; minimum 32 non-blank characters; obvious placeholders and repeated values are rejected). General-purpose APIs remain fail-closed without it. |
| `LUMEN_DASHBOARD_PASSWORD` | unset | Legacy shared dashboard password. Local/`LUMEN_DEPLOYMENT_PROFILE=local` compatibility only; never recommended for production and rejected alongside RBAC in production/container profiles. |
| `LUMEN_BOOTSTRAP_ADMIN_USERNAME` | unset | Optional first-start administrator username. Providing any bootstrap variable without the required companions fails startup. |
| `LUMEN_BOOTSTRAP_ADMIN_PASSWORD` / `_FILE` | unset | Exactly one password source for the optional first-start administrator. Files are read without following symlinks and are size-bounded. Never committed or logged. |
| `LUMEN_BOOTSTRAP_ADMIN_EMAIL` / `_DISPLAY_NAME` | unset | Optional first-start administrator metadata. |
| `LUMEN_AUTH_DATABASE_URL` | unset (`effective_database_url`) | Optional separate database URL for identity/session/security audit tables. |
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

---

## Public Demo Mode Behavior

When `LUMEN_DEMO_MODE=public` (the default if unset):
- `create_app()` and `lumen serve` refuse to start.
- `lumen auth bootstrap-admin`, `create-user`, `set-role`, `disable-user`, `enable-user`, `reset-password`, `create-api-key`, `revoke-api-key`, `revoke-session`, and `lumen db migrate` fail closed.
- The dashboard opens `lumen_demo.db` with `read_only=True`, caps any authenticated user's effective permissions to read-only (`PUBLIC_DEMO_READ_PERMISSIONS`), hides `Upload & Run` / `Draw Zones` / admin panels, and blocks all writes, uploads, reviews, and notifications.
