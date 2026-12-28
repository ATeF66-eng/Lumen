# Privacy and safety

Lumen is a local review tool for industrial video. **Current status (commit `cb4ada6`):** factory
collection, raw media access, USB and recorded calibration, review exports, pipeline worker-tag
recognition and `correct_event_worker`, and external transfers are **not approved** and remain
disabled under `privacy_locked` mode pending owner decisions `D1`–`D11` in
[docs/production/DECISIONS_REQUIRED.md](production/DECISIONS_REQUIRED.md). (Authorized worker-management
operations remain possible in non-public writable deployments, subject to the existing permission
and storage checks; see sections 1, 3, and 6 below — this reflects current code only and does not
approve tag issuance or cross-camera identity pending `D3`.)

This document distinguishes:
- **Current enforced behavior** — `privacy_locked` (`LUMEN_DEPLOYMENT_PROFILE=production`/`container`,
  or `local` with `LUMEN_ALLOW_HEAD_BLUR_DISABLE` locking blur) and the four default-off
  `LUMEN_DEVELOPMENT_*` switches.
- **Historical development behavior** — prior local/Windows workflows (such as
  `configs/final_config.yaml`, printed worker tags, unblurred preview, and direct external alerts)
  retained for traceability, not authorized for factory use.
- **Proposed future pilot capabilities** — controls requiring signed owner approvals (`D1`–`D11`).

Lumen is designed to surface **pending candidate safety events** for a human reviewer, not confirmed
violations, worker scores, or productivity measures. In historical/unlocked local development,
registered workers could be linked by a printed tag; under `privacy_locked` and
[`configs/pilot_candidate.yaml`](../configs/pilot_candidate.yaml), printed-tag identity is disabled.
This document states the privacy guarantees, data flows, and limits a reviewer must keep in mind.

## 1. Non-goals

Lumen Phase 1 does **not** provide:

- face recognition, face embeddings, or face matching;
- identification or cross-camera matching by appearance;
- audio capture, transcription, or analysis;
- activity recognition, intent inference, distraction detection, or fatigue detection;
- worker scores, productivity metrics, performance ranking, or discipline support;
- 3D reconstruction, trajectory prediction, digital twins, or machine control;
- integration with safety systems, access control, or payroll systems.

Track ids are temporary, per-camera, and reset for each run. A track id is not a person id and must
never be treated as one. A worker ID (`W-001`) is a person id: it is permanent and is personal data
even without the name. **Current enforced behavior:** `privacy_locked` and
`configs/pilot_candidate.yaml` disable `WorkerIdStage` and strip `worker_id` from tracked
detections; `correct_event_worker` checks repository writability (`ReadOnlyError`) and event
existence/scope (`EventNotFoundError`) before rejecting with `StorageError` when `privacy_locked`.
`WorkerRegister` (`add`, `replace_tag`, `set_active`, `erase`) and
`src/lumen/dashboard/app_pages/workers.py` do not check `privacy_locked`, so authorized
worker-management operations remain possible in non-public writable deployments, subject to the
existing permission (`workers:write`) and storage checks; this describes current code only and does
not approve worker-tag issuance or cross-camera identity pending `D1`/`D3`.

## 2. Data flow

```text
recorded video -> local process -> frames, detections, tracks, features, events
                                  -> JSONL + manifest
                                  -> SQLite/PostgreSQL
                                  -> local API / local dashboard
```

- Processing is local. The demo and test suite are fully offline.
- Historically, a real YOLO run could download model weights on first use (a model download, not a
  video or event upload). **Current enforced behavior:** in `privacy_locked` or `pilot_candidate`
  mode, `run_ingestion` requires locally staged model files on disk for enabled stages with a
  configured `model` path whose resolved backend is `yolo` and that do not receive an explicit
  caller-supplied backend override object (`fake`/non-YOLO backends, disabled stages, `model: null`,
  and explicit override objects bypass this check).
- The API and dashboard read the local repository. Under `privacy_locked`, operational media
  serving (`GET /clips/{clip_id}`, after `401`/`403` auth checks, plus `evidence_media` and
  `camera_wall_media`) is withheld pending provenance review.
- `POST /runs` registers a local run directory; it does not upload video. **Current enforced
  behavior:** schema-invalid request bodies failing `RunManifest` validation (`src/lumen/schemas.py`)
  can return HTTP `422` before handler checks run. For a valid manifest, auth (`runs:write`, rejecting
  mapped live-worker keys) returns `401`/`403`, then `privacy_locked` returns HTTP `403` (`run
  registration is disabled pending media approval`), then path/raw-upload-root validation returns
  HTTP `400` (`run_id must stay within LUMEN_OUTPUT_DIR`) if the target equals `LUMEN_OUTPUT_DIR`,
  lies outside it, or falls inside a prohibited raw-upload root, and duplicate runs return `409`.
- All external transfer paths — Telegram alerts (`alerts.py` and `demo/notifications.py`), the chat
  assistant (`dashboard/assistant.py`), native network decoding (`StreamReader` with a URI and no
  `capture_factory`), the dashboard live-stream proxy (`dashboard/live_media.py`), and
  `live_worker --api-url` HTTP persistence — require `LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER=1` in
  unlocked `local` `normal` mode (`external_transfer_allowed`). They remain closed under `public`,
  `production`, `container`, or blur-locked hosts pending `D10`.

### Telegram alerts

**Current enforced behavior:** Disabled by default and blocked unless
`LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER=1` is set in unlocked `local` `normal` mode **in addition to**
`LUMEN_TELEGRAM_BOT_TOKEN` and a connected chat. `Telegram` uses `httpx` with `trust_env=False`.
Blocked under `privacy_locked` / `production` / `container` / `public` pending `D10`.

*Historical/lab payload behavior (when enabled in isolated local development):* Each message
holds the event type, camera name or uploaded video file name, zone ID, time, missing PPE items, and the number of similar
events held back. It never holds pictures, worker names, or worker IDs. Do not put personal names in
camera names, video file names, or zone IDs.

Messages pass through Telegram and stay in the chat until someone deletes them there; `lumen purge`
does not reach them. Everyone in a connected group sees every alert. Lumen keeps the last 500 to 1,000
delivery results in `outputs/alerts/log.jsonl`, without message text.

### Chat assistant

**Current enforced behavior:** Disabled by default and blocked unless
`LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER=1` is set in unlocked `local` `normal` mode **in addition to**
`LUMEN_ASSISTANT_API_KEY` (or a loopback `LUMEN_ASSISTANT_BASE_URL`). `Assistant` uses `httpx` with
`trust_env=False`. Blocked under `privacy_locked` / `production` / `container` / `public` pending
`D10`.

*Historical/lab payload behavior (when enabled in isolated local development):* It sends these to the configured
service, `api.groq.com` by default:

- the user's question and the last eight messages of the chat;
- the event details it looks up: event ID, type, time, duration, camera ID, zone, confidence, review
  state, dismissal reason, and the rule's explanation;
- training counts and results, and the user's role.

Structured assistant tool payloads omit video, pictures, review notes, file names, worker names, and
worker IDs. When external transfer is explicitly unlocked in local development (still blocked by
default in `production`/`container`/`public` pending `D10`), `_hide_names()` in
`src/lumen/dashboard/assistant.py` replaces registered worker names (length ≥ 2) with `[worker]` and
registered `worker_id` / `employee_number` identifiers (length ≥ 2) with `[worker-id]` in user-typed
chat messages and recent history before sending (longest match first, case-insensitive word
boundaries). This is defense-in-depth, not a guarantee against free-text PII: it does **not** redact
bare integer printed tag codes, nicknames, partial names, or arbitrary personal details typed into
the chat.
Camera and zone names are sent, so do not put personal names in them. The chat stays in the browser
session and is not stored by Lumen.

Groq stated in December 2026 that it does not keep requests by default, except for up to 30 days when
it investigates reliability or abuse. Check the current terms, and tell workers, before site use. Some
free services use what you send to improve their products, so check that before changing
`LUMEN_ASSISTANT_BASE_URL`.

The assistant only reads. It cannot review events, change settings, or start training, and it has no
way to count events per worker.

## 3. What is stored

- `data/raw/` — user-provided recordings (historical local workflow; not approved for factory
  collection pending `D1`–`D5`). Gitignored.
- `<output_dir.name>-raw-development/` — isolated sibling directory where new development uploads
  are stored when `LUMEN_DEVELOPMENT_RAW_UPLOAD=1` in unlocked `local` mode (excluded from derived
  media serving via `is_raw_upload_path`, alongside legacy `<output_dir>/uploads/`).
- `outputs/<run_id>/` — frames, detections, features, events, evidence clips, keyframes, annotated
  video, config snapshot, and manifest. Gitignored.
- `lumen.db` (or the configured PostgreSQL database) — run/event/clip projections and append-only
  review audit rows. Gitignored when SQLite.
- Historically, the same database held the worker register (name, optional employee number, worker
  ID, tag codes, and links from events to workers), with worker IDs (never names) in video/JSONL
  artifacts. **Current enforced behavior:** `privacy_locked` and `configs/pilot_candidate.yaml`
  disable tag recognition and strip `worker_id` from tracked detections; `correct_event_worker`
  checks repository writability (`ReadOnlyError`) and event existence/scope (`EventNotFoundError`)
  before raising `StorageError` when `privacy_locked`. `WorkerRegister` (`add`, `replace_tag`,
  `set_active`, `erase`) and the `Workers` page do not check `privacy_locked`, so authorized
  worker-management operations remain possible in non-public writable deployments, subject to the
  existing permission (`workers:write`) and storage checks — current code behavior only, not approval
  for tag issuance or cross-camera identity pending `D1`/`D3`.
- `data/annotations/` — evaluation labels. Only the synthetic demo label is committed; all other
  annotation files are gitignored.
- `reports/eval_report.md` — the committed sample is synthetic. Real reports are local unless a
  reviewer explicitly chooses to share them.

No `.env`, API keys, tokens, or credentials are committed. The database URL and API key come from
environment variables. Model weights are never committed.

With `evidence.training_frames` above zero, each event also keeps that many full frames without boxes
or blur, so a reviewed mistake can train the models. **Historical development profile:**
`configs/final_config.yaml` sets `training_frames: 3` (rejected under `privacy_locked`).
**Candidate profile:** `configs/pilot_candidate.yaml` enforces `training_frames: 0` (and
`validate_media_preflight` rejects non-zero values). None are saved while evidence is blurred. They
are deleted with the event.

**Train Models** copies crops of those frames while it works and deletes the copies at the end. The
trained model itself cannot be made to forget a picture; go back to the original model and delete the
`models/*_reviews_*.pt` files to remove their influence.

**Prepare training images** and `lumen data export-reviews` copy crops of those frames into
`outputs/review-training/`. The copies can show faces and printed tags. They carry event and run ids,
but no names or worker IDs. Purge and **Erase identity** do not reach them, so delete the folders by
hand after training. **Current enforced behavior:** review exports and `train-from-reviews` are
disabled unless `LUMEN_DEVELOPMENT_REVIEW_EXPORT=1` is set in unlocked `local` `normal` mode, require
admin permission `reviews:export`, require a named account (`session` in the dashboard or
`LUMEN_REVIEW_EXPORT_API_KEY` in the CLI), and write a fail-closed security audit record before
exporting. Not approved for pilot use pending `D3`/`D5`/`D8`.

Phone-only tiled and hand-ROI inference crops, including wrist crops, are created in memory during
analysis and are never written to disk by it. Runs store detections, confirmation metadata, events, and the rendered
evidence. No appearance embedding, face crop, or identity template is produced by
these passes. Crops used to read worker tags are also held in memory only.

## 4. Evidence and head blur

**Current enforced behavior (pipeline vs media access):**
- **Pipeline-level enforcement:** `validate_media_preflight` (`src/lumen/pipeline/preflight.py`)
  runs when `Settings.privacy_locked` or `config.pilot_candidate` is true (`configs/pilot_candidate.yaml`
  sets `pilot_candidate: true`). It requires `head_blur.enabled: true`,
  `apply_to_annotated_video: true`, `apply_to_evidence: true`, and an odd integer `kernel >= 3`
  (31 as shipped). Blur processing errors propagate rather than substituting the raw frame.
  `pilot_candidate: true` additionally enforces `worker_id.enabled: false`, `training_frames: 0`,
  `write_db: false`, and synthetic-only input.
- **Independent media playback controls:** Selecting `configs/pilot_candidate.yaml` alone imposes
  pipeline-level restrictions only; it does **not** disable dashboard or API media playback paths.
  Playback authorization and withholding are controlled independently by deployment/application
  settings (`Settings.privacy_locked`, `is_public_demo`, `raw_upload_allowed`, `is_raw_upload_path`)
  and route-level policies in `src/lumen/dashboard/evidence_media.py`,
  `src/lumen/dashboard/camera_wall_media.py`, and `src/lumen/api/app.py` (`GET /clips/{clip_id}`).
  Under `Settings.privacy_locked` (in `production`/`container`, or `local` with
  `LUMEN_ALLOW_HEAD_BLUR_DISABLE` locking blur), recorded operational media is withheld pending
  provenance review.
The standard CLI profile (`configs/default.yaml`) also enables head blur for annotated video and
evidence.

*Historical local development behavior (not approved for factory use and rejected under
`privacy_locked`):* Earlier MVP notes removed head blur as a business requirement; the local
Windows pilot profile (`configs/final_config.yaml`) left it off for live preview, new recordings,
clips, and keyframes, and local dashboard uploads left it off by default with an opt-in. See
[deployment settings](DEPLOYMENT.md#authentication).

When enabled, the renderer chooses and processes the head region as follows.

- when pose is available, visible face keypoints define the head region;
- otherwise, the top fraction of each person box (`bbox_top_fraction`, default 0.18) is blurred;
- blur runs before boxes, labels, and HUD text are drawn.

Evidence is sensitive workplace data. Faces may be visible in clear footage. Clothing, gait,
posture, workstation, and context can still identify someone when blur is enabled. Existing
recordings and clips retain the pixels saved when they were created.

## 5. Review access

- `lumen serve` binds to loopback by default. A non-loopback bind requires authentication
  (`LUMEN_AUTH_ENABLED=1` with `LUMEN_AUTH_SECRET`, or a configured API key).
- The API fails closed by default: operational endpoints require `Authorization: Bearer <token>` or
  `X-API-Key: <key>` with the appropriate role/permission. `/health` stays open (and returns a
  generic redacted `503` if the database ping fails). Unauthenticated loopback-only access requires
  the explicit `LUMEN_ALLOW_INSECURE_LOCAL_API=1` opt-in in the `local` profile with no trusted
  proxy headers.
- Mapped live-worker API keys (`LUMEN_LIVE_WORKER_CAMERA_KEYS`) are restricted to `/live/*`
  endpoints only (denied with `403` and an `authz.denied` audit entry elsewhere). When
  `LUMEN_LIVE_INGESTION_ENABLED` is off at startup, the `/live` router is not mounted (`404` before
  auth runs); when mounted, authentication (`401`) and worker-key validation (`403`) run before
  `_root()` returns `404` for `privacy_locked` or disabled live ingestion.
- The `raw_custodian` role (`raw_media:read`) is reserved and camera-scoped, with no enabled API or
  dashboard raw-delivery routes pending `D1`–`D5`. `capture_calibration_frame()` always denies raw
  calibration (recording a `raw.calibration` denial when audit storage is writable).
- `lumen dashboard` binds to loopback by default. Production/container deployments require per-user
  RBAC; the legacy shared password is local-only compatibility. See
  [deployment authentication](DEPLOYMENT.md#authentication) and [AUTH.md](AUTH.md) for access options.
- Clip responses authenticate first (`events:read`, rejecting mapped live-worker keys: `401`
  unauthenticated, `403` unauthorized). Under `privacy_locked`, `GET /clips/{clip_id}` then returns
  `404` (`clip unavailable pending provenance review`). Otherwise, paths must resolve under the
  registered run directory and outside raw upload roots (`<output_dir>/uploads` and
  `*-raw-development`); missing clips, absolute paths, `..` traversal, raw upload roots, and missing
  files return `404`. When served, `GET /clips/{clip_id}` sets `Cache-Control: private, no-store`.
  Dashboard media helpers (`evidence_media`, `camera_wall_media`) withhold recorded media under
  `privacy_locked` pending provenance review.
- Reviews are explicit transitions (`confirmed`, `dismissed`, `uncertain`) with an append-only
  audit row containing timestamp, previous state, new state, note, and actor. `pending` cannot be
  set through the API.

Do not expose the API or dashboard to an untrusted network without an authenticated reverse proxy
and a site privacy review.

## 6. Retention and purge

No retention schedule or automated raw deletion is approved yet (`D5` open). Evidence retention is
manual: `lumen purge --older-than-days N` removes old events and queues/removes their clip and
keyframe files (migration `0003_evidence_deletion_outbox` tracks the deletion outbox), keeps run
rows, and preserves review audit history by setting the audit's event id to `null`. A dry run reports
counts without deleting. There is no scheduler and no automatic deletion.

Use `lumen purge-run-artifacts --older-than-days N` to list annotated videos and JSONL exports
eligible for deletion. Add `--apply` to remove those files from completed, registered runs. The
cutoff uses completion time, and the command checks each run's on-disk manifest. Apply the site's
retention policy separately to source recordings and backups.

Before sharing a database, report, or evidence directory, check for:

- absolute filesystem paths that reveal local usernames or site layout;
- clips or keyframes that still allow visual identification;
- annotation notes that contain names or free-text personal data;
- database rows or audit notes that contain unnecessary personal information.

Worker identities have no automatic expiry. When someone leaves or asks for removal, an
administrator (`workers:write`) uses **Erase identity** on the Workers page (authorized
worker-management operations remain possible in non-public writable deployments even under
`privacy_locked`, subject to the existing permission and storage checks; this does not approve new
tag issuance pending `D3`). It deletes the name, employee
number, and event links and retires the tag. The bare worker ID remains so it is never issued
again, and it can still be visible in recorded video until those files are purged. Backups need
separate handling.

## 7. Candidate events are not facts

Every event name is cautious: `possible_phone_use`, `inactivity_candidate`,
`unexpected_absence`. Confidence values are detection/rule aggregates, not calibrated
probabilities. A candidate can be wrong because of perspective, occlusion, missed detections,
track switches, a clock mismatch, or a threshold that does not fit the site.

A worker ID shows which tag was read. Somebody else may be wearing it, so confirm the person before
acting on an event.

A reviewer must inspect the evidence and may confirm, dismiss, or mark the event uncertain. Do not
use Lumen output as the sole basis for discipline, safety action, or a claim about a person's
behavior.

## 8. Standing still and absence

- Standing still is not treated as not working. `inactivity_candidate` is disabled by default and
  excluded for profiles that declare a stationary task or allowed wait.
- `unexpected_absence` requires a trusted wall clock and an active expected-occupancy window. A
  video-relative run never emits it.
- Breaks, shift changes, and unstaffed stations outside their window are not candidates.

## 9. Data minimization and site review

Before a pilot:

1. Confirm that recording and review are lawful and covered by site policy and worker
   consultation. Tell workers that their tag identifies them, what is stored, who can see it, and
   how to have it removed.
2. Point the camera only at the work area needed for the review use case.
3. Use the smallest evidence pre/post-roll that still supports review.
4. Keep raw video, outputs, and databases on access-controlled local storage.
5. Set retention periods for source recordings, event evidence, and generated run files. Schedule
   the applicable retention commands for the site.
6. Tell reviewers that events are candidates, not conclusions.
7. Do not add identity, audio, cross-camera matching, or worker scoring without a new privacy and
   legal review.

## 10. Reporting a concern

If a candidate or report appears to identify a person, expose unnecessary data, or make a claim
about worker behavior, stop sharing it and review the evidence and configuration. The project
should fix the behavior rather than normalize it. This document is a Phase 1 engineering
statement, not legal advice.
