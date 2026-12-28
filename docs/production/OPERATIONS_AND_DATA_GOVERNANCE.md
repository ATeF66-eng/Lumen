# Proposed supervised operating procedure

No site, recording, retention period, external destination or operator is approved by this document. Use synthetic material until the [decisions](DECISIONS_REQUIRED.md) are signed.

## Before an interval

1. Record change owner, approved purpose, camera ID, device mapping, field of view, clock source, resolution, zones, permitted rules and review roster. Verify time synchronization, lighting, occlusion and camera motion. Check that no audio is captured or present in accepted uploads. An original uploaded container can retain audio even when the decoder reads only video.
2. Verify release, driver, model and configuration digests against the approved manifest. Check actual device, fallback, processed rate and required rule coverage. Leave printed tags and worker registry linkage disabled. Keep Telegram and the assistant unconfigured. Do not enter credentials into command history, camera names, zone names or filenames.
3. Require authenticated normal mode and HTTPS. Validate dedicated per-camera runs:write keys and mapping on the API. Protect stream tokens separately. Revoke a key before removing its mapping, since an unmapped key resumes ordinary scope rules. Rotate with a plan for pending runs bound to the old key. Use camera-granted reviewers. Viewer, operator and engineer roles are broader and need separate approval.
4. Set LUMEN_ALLOW_HEAD_BLUR_DISABLE=0 in the worker environment or its .env, including on a locally profiled host. A process value overrides the file. Restart with the verified settings. Keep the locked host isolated. Local development can still produce unblurred media. Production and container profiles reject unsafe blur and operational inputs before capture. Verify annotated frames, evidence, keyframes, dashboard and downloaded clips on synthetic footage. Inspect missed detections and bystanders. Block exposure when coverage is insufficient. Quarantine pre-existing artifacts until reviewed. Keep original uploads, calibration and historical operational playback closed.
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

## Privacy boundaries during the synthetic rehearsal

Use explicitly selected [pilot_candidate.yaml](../../configs/pilot_candidate.yaml) with generated fixtures and a locked host. Production and container profiles apply the lock. For a local rehearsal set `LUMEN_ALLOW_HEAD_BLUR_DISABLE=0`. The candidate config requires both blur sinks, an odd 31-pixel kernel as shipped, no tag recognition, no clean training frames and no database writes. It is a candidate pending owner approval. The general safety profile is unchanged. Generated input is declared by trusted application code and tests. A boolean, filename or decoder result cannot establish consent or identify genuine factory footage.

Gaussian blur operates on localized heads. A detector can miss a person, the head can be in the wrong region, or a body, tag, clothing or context can still identify someone. Both renders propagate a blur processing error rather than substituting the raw frame. A miss can produce a rendered frame with visible people because there was no head region to blur. Treat rendered output as controlled personal data. The current candidate establishes neither anonymity nor fitness for a factory.

```mermaid
flowchart LR
    Synthetic[Generated fixture] --> Decode[Decoded frame in private memory]
    Factory[Upload, RTSP, USB or V4L2] --> Hold[Collection disabled under lock]
    Decode --> Inference[Local inference and camera-local tracks]
    Decode --> Buffer[In-memory evidence buffer]
    Inference --> Annotated[Head blur then annotated video or preview]
    Inference --> Buffer
    Buffer --> Render[Head blur then evidence rendering]
    Render --> Clips[Clips and keyframes in the run directory]
    Annotated --> Review[Local synthetic verification]
    Clips --> Review
    History[Historical originals and derived media] --> Quarantine[Restricted custody and provenance review]
    Quarantine --> Future[Approved custody, retention and export decisions]
```

| Path | Raw pixels, writes and transforms | Access and transfer boundary |
|---|---|---|
| Uploaded file and validation | Streamlit receives bytes in the lab. The commit helper persists the original container and probes it before changing session state. New originals go to a private sibling of the output root, named with the suffix `-raw-development`. Original audio and metadata are still present. Failed validation only cleans up its new upload. | Locked and default dashboard modes deny the upload before persistence. The managed dashboard also blocks the upload endpoint. Lab upload requires its explicit local development switch. A normal hosted deployment must expose only the managed launcher. No raw browser playback. |
| Direct recorded file and frame extraction | CLI inference uses native BGR frames and resized/inference copies in memory. Local utilities include frame extraction, camera quality diagnostics and standalone evaluation scripts. | Pipeline and camera diagnostics close on a locked host. Lab utilities run with host filesystem privileges. Keep operational volumes, devices and credentials inaccessible to standalone evaluation and training processes. |
| USB and Linux V4L2 | Native frames flow through process memory or a pipe and the latest-frame buffer. The preview callback receives rendered JPEGs. No candidate USB recent-buffer replay. | Preflight precedes camera open. Locked USB controls, MJPEG grant, worker and API live upload are closed. In lab, private preview grants recheck current session and camera scope. |
| RTSP and native decoder | OpenCV decodes into process memory. Application errors, manifests and reconnect context use a fixed stream label. USB FFmpeg pixel stdout is a private pipe and capture stderr is discarded. | Native network decoding is off by default and closed under the lock. An opt-in lab network decoder may emit its own diagnostics outside Python logging, and a URL supplied on the command line can appear in process listings. Restrict lab credentials, logs, command lines, decoder subprocess output and network access. |
| Calibration | Recorded and USB calibration use original frames. Recorded lab mode only opens the session's own explicit upload and returns frame PNG bytes to the polygon canvas. A YAML geometry preview can use a neutral image. | No calibration pixels reach managed accounts. USB calibration is denied, including to a scoped raw custodian. Local recorded calibration requires explicit lab switches and a local-open session. Use synthetic clips only. |
| Annotated output | The pipeline blurs localized heads before overlays, writes `annotated.mp4`, and passes the same rendered image to the preview callback. | Live Monitoring selects annotated outputs. It does not offer original playback. Locked operational dashboard media and live grant exchange close while provenance is unresolved. |
| Evidence clips and keyframes | The in-memory pre/post-roll buffer holds native originals. Evidence rendering blurs before encoding the clip and before selecting/writing keyframes from rendered frames. | Existing API and dashboard artifact handlers enforce permission and camera scope, with dashboard session revalidation. Locked mode quarantines historical operational clips, keyframes and video from app delivery. Public demo retains its own isolated media policy. |
| Original footage | Original files may exist in previous upload roots, the separate lab raw root or external backups. They are not operational evidence. | No original-media route. The historical and development upload roots are excluded from derived media serving. A reserved raw-custodian role and camera grants confer no playback while D1–D5 are open. Admin and host OS access are separate. |
| Training samples and exports | Unlocked evidence can contain clean training JPEGs. The candidate produces none. Review exports write image crops, YOLO labels and provenance CSV under a separate output. Approved training datasets require a separate versioned intake. | Protected exports and review-derived training are closed. Lab review exports require an explicit switch, a named account with `reviews:export`, and a durable authorization audit before writing. CLI export and review-derived training require a named export-scoped API key through the trusted lab process environment. Review exports do not grant dataset approval or external transfer. |
| Integrations | Assistant can carry review text and event metadata. Telegram can carry event and camera context. The worker callback sends event metadata and rendered evidence to the configured API. The dashboard proxy sends a worker credential to its configured upstream. | The lock takes precedence over development transfer switches. Assistant, both Telegram adapters, native network decoding and live HTTP callback/proxy are off by default. No vendor was contacted during verification. Handoff requires destination and payload review and host-level egress policy. |

### Access matrix

| Principal | Annotated playback and operational evidence in normal development | Raw original and calibration on the candidate | Review export |
|---|---|---|---|
| Viewer | Rendered artifacts under read permission. | Denied. | Denied. |
| Reviewer | Rendered artifacts and review decisions for granted cameras. | Denied. | Denied. |
| Operator or engineer | Existing operational permissions. | Denied. | Denied. |
| Raw custodian | Camera scope is explicit. The role has no general media browsing permission. | Denied while approvals are open, even for an assigned camera. A request to the USB calibration service records a denial when the security audit is writable. | Denied. |
| Administrator | Existing operational and account management permissions. | Denied by application policy. Host storage access is governed independently. | Denied on the candidate. The isolated lab allows a named admin with the separate permission and an available audit store. |

Ordinary grants and copied URLs do not authorize raw reads. The approved custody design must require a current named session, camera entitlement and a durable audit receipt before bytes or ranges are returned. Record allow/deny, identity, camera, opaque object identifier, action and time. Verify revocation of accounts, sessions, keys and individual camera grants. Already downloaded copies need separate tracking and disposal.

### Storage requirements

Provision a dedicated on-site encrypted volume for any later approved raw store. Evaluate OS-supported LUKS/dm-crypt on Linux or BitLocker with NTFS ACLs on Windows. Restrict service ownership, directory and file permissions, backups, key access, crash dumps and native diagnostics. Keep raw volumes unmounted from application readers and model-training accounts. POSIX lab uploads require a service-owned private directory and create files with mode `0600`; Windows requires independent ACL verification. Disk encryption protects offline media and does not replace mounted-volume authorization. No retention duration is assigned.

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
