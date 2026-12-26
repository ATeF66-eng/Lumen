# Proposed supervised operating procedure

No site, recording, retention period, external destination or operator is approved by this document. Use synthetic material until the [decisions](DECISIONS_REQUIRED.md) are signed.

## Before an interval

1. Record change owner, approved purpose, camera ID, device mapping, field of view, clock source, resolution, zones, permitted rules and review roster. Verify time synchronization, lighting, occlusion and camera motion. Check that no audio is captured or present in accepted uploads. An original uploaded container can retain audio even when the decoder reads only video.
2. Verify release, driver, model and configuration digests against the approved manifest. Check actual device, fallback, processed rate and required rule coverage. Leave printed tags and worker registry linkage disabled. Keep Telegram and the assistant unconfigured. Do not enter credentials into command history, camera names, zone names or filenames.
3. Require authenticated normal mode and HTTPS. Validate dedicated per-camera runs:write keys and mapping on the API. Protect stream tokens separately. Revoke a key before removing its mapping, since an unmapped key resumes ordinary scope rules. Rotate with a plan for pending runs bound to the old key. Use camera-granted reviewers. Viewer, operator and engineer roles are broader and need separate approval.
4. Set LUMEN_ALLOW_HEAD_BLUR_DISABLE=0 in the worker environment or its .env, including on a locally profiled host. A process value overrides the file. Restart with the verified settings. Local mode without a lock still allows unblurred media. Production and container profiles reject disabled blur at run entry. Verify annotated frames, evidence, keyframes, dashboard and downloaded clips on synthetic footage. Inspect missed detections and bystanders. Block exposure when coverage is insufficient. Quarantine pre-existing artifacts until reviewed. Calibration images and original uploads require separate raw access.
5. Check spool ownership, available bytes/inodes, DB ping, backup status and API receipt path. Verify a synthetic candidate reaches a permitted reviewer and is denied to an unrelated account. A successful MJPEG preview alone cannot clear this check.

## During and after an interval

| Signal | Investigate and act |
|---|---|
| Camera reads, open failures, frame age, generation, source FPS, native movement | On disconnect or scene shift mark the interval incomplete. Check cabling, locks, clock and calibration before resuming. |
| Sample and JPEG rates, per-stage p50/p95, skipped pose, coverage, GPU memory and utilization | Use live_metrics plus host GPU/CPU/RSS monitoring. Mark unavailable rules unknown. Stop if the approved coverage or device envelope is lost. |
| Worker /delivery, pending count, oldest journal age, retry cause, disk and terminal manifest | Poll privately with worker authentication. Independently compare directories, starts, event receipts and finishes. Escalate stalled threads and permanent errors even if pending is zero. Suspend collection before exhaustion. Preserve failed journals. |
| API /health, SQL write time, busy errors, outbox age, dashboard query time and review backlog | DB ping covers connectivity only. Compare a known event to the authorized UI and its media. Escalate stale views or missing evidence. |
| Unexpected access, raw pixels, external transfer or identity linkage | Stop affected publication and collection, isolate access, preserve restricted audit records, notify the designated incident and privacy leads, and require reauthorization. |

On shutdown signal the worker, wait for finalization, inventory the remaining spool and record interval gaps. Never replay by editing receipt IDs. Reconcile duplicate acknowledgements by digest. Escalate conflicts with original files preserved. Document who reviewed each candidate, rationale, evidence availability and uncertainty. Require human confirmation. Do not infer safe operation from a quiet period.

## Separate data paths

| Class | Proposed controls |
|---|---|
| Raw input | Collect only authorized windows with source, purpose and consent/authorization reference. Use encrypted restricted storage and keys separate from application readers. Inventory upload originals, calibration frames, temporary copies, backups and spool contents. Default deny any export. |
| Operational | Keep rendered clips, keyframes, annotated runs, manifests, JSONL and SQL under restricted service ownership. Grant camera-specific review and log reads, range downloads, exports, denials and changes. Browser no-store cannot recall saved copies. |
| Training | Select representative approved samples across cameras, shifts, lighting, occlusion, positives, hard negatives and quiet periods. Include missed observations through independent sampling. A separate custodian authorizes transfer into a versioned restricted dataset. Never grant a training service unrestricted operational access. |
| Derived and external | Treat labels, tag mappings, logs, review text, model releases and exported reports as governed artifacts. Telegram messages and assistant requests are separate transfers outside the purge boundary. Refuse them pending approval. |

Keep a lineage ledger from source checksum and approved interval to sample, label version, split, export, experiment and checkpoint. Follow docs/ANNOTATION_GUIDELINES.md, double-label a stratified sample, adjudicate disagreements and document exclusions. Use dataset.py split locks and independent validation and frozen test sets. Keep overlapping footage, related sessions and near duplicates together. For a single factory collect independent holdouts and disclose single-site limitations. Do not claim factory-disjoint generalization.

Set policy per class including legal holds, expiry trigger, storage regions, access roles, disposal evidence and backup expiration. Event purge uses an evidence deletion outbox. Verify originals, rendered runs, training copies, caches and backups separately. Keep an access-controlled deletion ledger and reapply decisions after restore. No automatic policy is introduced here.

## Recovery rehearsal

Quiesce writers and supervise capture shutdown. Take a consistent application volume snapshot including SQLite sidecars, evidence and metadata. Securely snapshot the worker spool, approved configs and model manifest separately. Encrypt backups and restrict keys. Restore to an isolated compatible version with external integrations disabled. Compare migration state, row counts, receipt digests, review history, media hashes, pending deletions and access grants. Test duplicate replay and revocation before reconnecting. Record measured recovery time and missing intervals against owner-approved objectives. Roll back application, profile and weights as a tested set. Never point an older schema client at an unverified upgraded volume.
