# Privacy and safety

Lumen is a local review tool for recorded industrial video. It works offline unless an administrator
turns on the [chat assistant](#chat-assistant) or [Telegram alerts](#telegram-alerts), which use online
services. It is designed to surface
candidate safety events for a human reviewer, not to score workers or measure productivity.
Registered workers can be identified by a printed tag so a safety event reaches the right person. This document
states the Phase 1 guarantees, the data flows, and the limits a reviewer must keep in mind.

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
even without the name.

## 2. Data flow

```text
recorded video -> local process -> frames, detections, tracks, features, events
                                  -> JSONL + manifest
                                  -> SQLite/PostgreSQL
                                  -> local API / local dashboard
```

- Processing is local. The demo and test suite are fully offline.
- A real YOLO run may download model weights on first use. That is a model download, not video or
  event upload. After the weights are present, processing does not require a network connection.
- The API and dashboard read the local repository. They do not send events or clips to a remote
  service.
- `POST /runs` registers a local run directory; it does not upload video.

### Visitor camera

Signed-in people can run detection on the camera of their own device on the Try Lumen page. Their browser
sends up to 15 small pictures a second to the computer that runs Lumen, and only that browser gets the result.

- Nothing is stored: no picture, video, detection, event, evidence, training picture, or alert. The pipeline
  runs in a mode that writes no file at all and refuses to start if its settings would store or send data.
- Worker tags are not read, and there is no face recognition or sound.
- Administrators see counts and speeds, never pictures, detections, or names.
- Guest accounts cannot open any recording, event, evidence, report, or worker data of the site.
- The camera turns off when the visitor stops, leaves, or hides the page.

The person who shares the camera is responsible for asking others in the picture. A tunnel service that
publishes Lumen handles the connection, so its terms apply too. Details:
[Try Lumen](GUEST_EXPERIENCE.md#what-is-sent-kept-and-never-saved).

### Telegram alerts

Alerts are off until an administrator sets `LUMEN_TELEGRAM_BOT_TOKEN` and connects a chat. Each message
then holds the event type, camera name or uploaded video file name, zone ID, time, missing PPE items, and the number of similar
events held back. If summaries are on, one more message gives the number of repeats and their first and last time. It never holds pictures, worker names, or worker IDs. Do not put personal names in
camera names, video file names, or zone IDs.

Messages pass through Telegram and stay in the chat until someone deletes them there; `lumen purge`
does not reach them. Everyone in a connected group sees every alert. Lumen keeps the last 500 to 1,000
delivery results in `outputs/alerts/log.jsonl`, without message text.

### Chat assistant

The assistant is off until `LUMEN_ASSISTANT_API_KEY` is set. It then sends these to the configured
service, `api.groq.com` by default:

- the user's question and the last eight messages of the chat;
- the event details it looks up: event ID, type, time, duration, camera ID, zone, confidence, review
  state, dismissal reason, and the rule's explanation;
- training counts and results, and the user's role.

It never sends video, pictures, review notes, file names, worker names, or worker IDs. Registered
names are replaced before sending, but a nickname, a part of a name, or another personal detail typed
into the chat is sent. Camera and zone names are sent, so do not put personal names in them. The chat
stays in the browser session and is not stored by Lumen.

Groq stated in December 2026 that it does not keep requests by default, except for up to 30 days when
it investigates reliability or abuse. Check the current terms, and tell workers, before site use. Some
free services use what you send to improve their products, so check that before changing
`LUMEN_ASSISTANT_BASE_URL`.

The assistant only reads. It cannot review events, change settings, or start training, and it has no
way to count events per worker.

## 3. What is stored

- `data/raw/` — user-provided recordings. Gitignored.
- `outputs/<run_id>/` — frames, detections, features, events, evidence clips, keyframes, annotated
  video, config snapshot, and manifest. Gitignored.
- `lumen.db` (or the configured PostgreSQL database) — run/event/clip projections and append-only
  review audit rows. Gitignored when SQLite.
- The same database holds the worker register: name, optional employee number, worker ID, tag codes,
  and links from events to workers. Video and JSONL artifacts carry the worker ID, never the name.
- `data/annotations/` — evaluation labels. Only the synthetic demo label is committed; all other
  annotation files are gitignored.
- `reports/eval_report.md` — the committed sample is synthetic. Real reports are local unless a
  reviewer explicitly chooses to share them.

Parts of Lumen that were added in December 2026 keep small files of their own in the output folder. None holds a picture, unless
it says so, and `lumen purge` does not reach them:

- `geometry/`, `rule-drafts/`, `rule-replays/`, and `rule-releases/`: zones, settings, counts, times, and who approved what and why.
  Reasons and notes are kept for good, so write no personal names in them.
- `camera-health/`: states and measurements of cameras, 30 days.
- `report-schedules/`: schedules, and finished reports for each reader until they expire. They list observations with camera, place, time, and
  decision, and name no worker and no reviewer. A report is refused and removed when an observation behind any of its numbers
  was deleted, also one of the period it is compared with.
- `model-comparisons/`: results and fingerprints of test images, which cannot be turned back into pictures.
- The Linux camera worker keeps undelivered observations **with their evidence clips and pictures** on its own disk, for 7 days
  from the moment they were queued if nothing else is set. After that they are deleted and never sent.

No `.env`, API keys, tokens, or credentials are committed. The database URL and API key come from
environment variables. Model weights are never committed.

With `evidence.training_frames` above zero, each event also keeps that many full frames without boxes
or blur, so a reviewed mistake can train the models. `configs/final_config.yaml` keeps three. None are
saved while evidence is blurred. They are deleted with the event.

**Train Models** copies crops of those frames while it works and deletes the copies at the end. The
trained model itself cannot be made to forget a picture; go back to the original model and delete the
`models/*_reviews_*.pt` files to remove their influence.

**Prepare training images** and `lumen data export-reviews` copy crops of those frames into
`outputs/review-training/`. The copies can show faces and printed tags. They carry event and run ids,
but no names or worker IDs. Purge and **Erase identity** do not reach them, so delete the folders by
hand after training.

Phone-only tiled and hand-ROI inference crops, including wrist crops, are created in memory during
analysis and are never written to disk by it. Runs store detections, confirmation metadata, events, and the rendered
evidence. No appearance embedding, face crop, or identity template is produced by
these passes. Crops used to read worker tags are also held in memory only.

## 4. Evidence and head blur

The MVP no longer requires head blur. The local Windows pilot leaves it off for live preview,
new recordings, clips, and keyframes. Local dashboard uploads leave it off by default and offer
an opt-in. The standard CLI profile (`configs/default.yaml`) enables it for annotated video
and evidence. Hosted dashboard deployments enforce it for operational video produced by the
dashboard. See [deployment settings](DEPLOYMENT.md#authentication).

When enabled, the renderer chooses and processes the head region as follows.

- when pose is available, visible face keypoints define the head region;
- otherwise, the top fraction of each person box (`bbox_top_fraction`, default 0.18) is blurred;
- blur runs before boxes, labels, and HUD text are drawn.

Evidence is sensitive workplace data. Faces may be visible in clear footage. Clothing, gait,
posture, workstation, and context can still identify someone when blur is enabled. Existing
recordings and clips retain the pixels saved when they were created.

## 5. Review access

- `lumen serve` binds to loopback by default. A non-loopback bind requires `LUMEN_API_KEY`
  or a role-scoped API key.
- With keys configured, data endpoints require `X-API-Key` with the appropriate role.
  `/health` stays open.
- Without a key, the API is intended for local review only and logs a warning.
- `lumen dashboard` binds to loopback by default. The hosted dashboard supports a shared
  password. See [deployment authentication](DEPLOYMENT.md#authentication) for access options.
- Clip responses resolve only paths under the registered run directory. Absolute paths, `..`
  traversal, and missing files are rejected.
- Reviews are explicit transitions (`confirmed`, `dismissed`, `uncertain`) with an append-only
  audit row containing timestamp, previous state, new state, note, and actor. `pending` cannot be
  set through the API.

Do not expose the API or dashboard to an untrusted network without an authenticated reverse proxy
and a site privacy review.

- The original video of a recording has no blur. Watching it needs `runs:original`, which engineers and administrators have. The
  annotated video needs `runs:read`.
- Reports hold only the cameras of the account, and are checked again when they are shown and saved.

## 6. Retention and purge

Evidence retention is manual in Phase 1. `lumen purge --older-than-days N` removes old events and
their clip/keyframe files, keeps run rows, and preserves review audit history by setting the
audit's event id to `null`. A dry run reports counts without deleting. There is no scheduler and no
automatic deletion.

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
administrator uses **Erase identity** on the Workers page. It deletes the name, employee number, and
event links and retires the tag. The bare worker ID remains so it is never issued again, and it can
still be visible in recorded video until those files are purged. Backups need separate handling.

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
