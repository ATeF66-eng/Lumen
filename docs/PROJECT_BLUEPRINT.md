# KAI Human Intelligence Engine — Aligned Project Blueprint

This document reconciles the external **KAI Human Intelligence Engine (KHIE)** 4-phase project plan with the actual architecture, datasets, capabilities, and remaining pilot gaps in `Lumen`.

Strategy remains **"Vision wide, MVP narrow"**: validate an explainable, privacy-conscious, 2D single-camera human-perception MVP on real factory footage before investing in Phase 2–4 multi-camera 3D/digital-twin hardware.

---

## 1. Phase Status Summary (vs. KHIE Blueprint)

| KHIE Blueprint Scope | Current Status in `Lumen` | Notes / Boundary |
| --- | --- | --- |
| **Phase 1: Ingestion, Person/Phone Detection, Tracking** | **Implemented** | Recorded video + `YOLO11` + `ByteTrack` / `BoT-SORT` + optional motion-only stitching + `hand_roi` / `tiled` / `full_frame` phone confirmation |
| **Phase 1: 2D Pose & Coarse Movement Cues** | **Implemented** | `YOLO11n-Pose` (COCO-17) + sliding-window displacement, speed, posture (`standing` / `sitting` / `unknown`) |
| **Phase 1: Context, Rules, Evidence, API, Dashboard** | **Implemented** | Native-pixel zones (`lumen zones draw`), `WorkstationProfile`, `EventEngine` (debounce/hysteresis/cooldown/merge), H.264 clips + keyframes, FastAPI + SQLite/PostgreSQL + Streamlit |
| **Phase 1+ Extension: PPE Detection (`helmet`, `vest`)** | **Implemented** | Person-crop 4-class `ppe_yolo11s.pt` + `possible_missing_ppe` candidate rule |
| **Phase 1.5 Bridge: Restricted-Zone Entry** | **Implemented** | `restricted_zone_entry` rule bound to `ZoneKind.RESTRICTED` (`restricted` zones highlighted separately in rendered overlays) |
| **Phase 1.5 Ops: RBAC, Live RTSP & Multi-Stream** | **Implemented** | Role-scoped API keys (`viewer`/`reviewer`/`admin`), `POST /retention/purge`, reconnect-safe `lumen stream`, and concurrent `run_multi_stream` |
| **Phase 2 First Bridge: KAI Machine-State Telemetry** | **Implemented** | `MachineStateRecord` / `MachineTelemetryFile`, `MachineStateIndex`, `POST /telemetry/machine-state`, and dynamic `allowed_wait` cycle suppression in `InactivityRule` |
| **Phase 1 DoD: Target Pilot Eval & Deployment License** | **Open** | Requires site-specific `--events-gt` / pose evaluation on additional violation clips, PostgreSQL Alembic setup, and `LICENSE` / `AGPL-3.0` clearance |
| **Phases 2–4: Action/HOI, 3D/RGB-D, Digital Twin** | **Post-Pilot Roadmap** | Requires calibrated mounts, NTP/PTP sync, RGB-D/multi-view cameras, and industrial HOI labels (`CarDA`/`OpenMarcie`) |

---

## 2. Explicit Scope Boundaries & Responsible-Deployment Rules

- **Reviewable candidates only:** Alerts (`zone_entry`, `restricted_zone_entry`, `possible_phone_use`, `possible_missing_ppe`, `unexpected_absence`, `inactivity_candidate`) are structured review items, never automated conclusions, employee scores, or disciplinary decisions.
- **No `standing still == inactivity` fallacy:** Stationary operator work and machine-cycle waiting are excluded via `WorkstationProfile` flags (`stationary_task`, `allowed_wait`, `rule_overrides`).
- **No safety-rated machine control:** Vision candidates never replace physical E-stops, light curtains, or PLC interlocks.
- **Pixel polygons vs. ground-plane coordinates (§5 Clarification):** Phase 1 uses **static-camera native-pixel polygons** (`lumen zones draw`) rather than 3D world coordinates. Perspective/homography and multi-view fusion belong to **Phase 3** after camera mounts and calibration are standardized.
- **Phase 1 non-claims:** No face recognition, no appearance-based re-identification, no audio capture, no automated productivity metrics, and no unvalidated 3D reconstruction.
- **Worker identity:** Registered workers are identified only by a printed tag; doubt shows as unknown. Names are stored for safety follow-up under restricted access. See [Worker identity](WORKER_IDENTITY.md).
- **Evidence in the MVP:** Head blur is outside the business acceptance criteria. The authenticated
  local Windows pilot uses clear preview and evidence. Hosted dashboard deployments retain their
  rendering policy. Evidence access and retention follow site policy. See [Privacy and safety](PRIVACY.md#4-evidence-and-head-blur).

---

## 3. Aligned Data & Training Strategy (§6 Update)

The original 7-dataset shortlist focuses on multi-camera tracking, 3D pose, and industrial assembly/ergonomics, but omits datasets needed for Phase 1's concrete small-object tasks (**handheld phones** and **PPE**). Use the two-tier dataset split below and always split train/val/test by **session, camera, or person** (never adjacent frames).

### Tier 1 — Active Phase 1 / Phase 1.5 Datasets (Current MVP)

| Dataset / Source | Role in Lumen | License / Operational Caveat |
| --- | --- | --- |
| **MUViD** (5 scene clips benchmarked) | Within-camera person detection & tracking benchmark | Research / public clip validation only; does not cover target site lighting/angles |
| **FPI-Det + Site Validation** | Fine-tuned upper-body/hand phone detector (`fpi_phone_yolo11s_v2.pt` in `person_upper` mode) | `person_upper` torso/arm crops preserve head gaze + hands context while keeping shop-floor FPs low |
| **Ultralytics Construction-PPE** | Person-crop 4-class PPE (`helmet`, `no_helmet`, `vest`, `no_vest`, `ppe_yolo11s.pt`) | `CC BY 4.0` — compatible with commercial pilots (subject to YOLO runtime licensing) |
| **Empty Factory Background Negatives** | False-positive suppression on machinery, panels, cables, and aisles | Essential per-site negative sampling before enabling unattended alerts |
| **CrowdHuman** | `person_yolo11s_v2.pt` (also trained on COCO, PREWID, and Construction-PPE) and the earlier `crowdhuman_person_yolo11s.pt` | The dataset publisher limits data use to noncommercial research and education. Record checkpoint provenance and complete deployment clearance before choosing commercial weights. [CrowdHuman terms](https://www.crowdhuman.org/download.html) |

### Tier 2 — Post-Pilot Roadmap Datasets (Phases 2–4 Only)

| Dataset | Target Phase | Caveat / Action Required |
| --- | --- | --- |
| **MOTSynth / JTA / GTA-Human II** | Phase 2–3 pretraining & domain gap study | Synthetic-to-real validation required; **JTA carries research/educational restrictions** |
| **CarDA / ATTACH / OpenMarcie** | Phase 2 assembly, HOI, hands-tools-parts | Verify exact license & availability of the referenced `OpenMarcie` release before planning dependencies |
| **JRDB / JRDB-Pose / AnDyDataset** | Phase 3–4 3D perception & ergonomic indicators | Requires calibrated multi-sensor/RGB-D rig alignment |

---

## 4. Phase 1 Definition of Done — Verification Checklist

| DoD Criterion (Blueprint §7) | Current Evidence | Remaining Action |
| --- | --- | --- |
| **1. Reproducible end-to-end run (video -> dashboard)** | `lumen demo`, `lumen run`, the FastAPI service, and the Streamlit dashboard are covered by offline tests. `lumen stream` supports RTSP, reconnects, and concurrent per-camera runs. | Verify reconnects, storage growth, and recovery during a sustained run on the pilot cameras. Add Alembic migrations for deployed databases. |
| **2. Person detections + per-camera tracks w/ timestamps & confidence** | Verified on `demo`, MUViD clips, and `factory_1080p` / `cam01` footage | Measure real-camera multi-stream FPS & GPU/CPU load |
| **3. Configurable zones & workstations without retraining** | `configs/zones/*.yaml`, `configs/workstations/*.yaml`, `lumen zones draw` | Validate site workstation occupancy schedules on recorded shift clips |
| **4. Candidate events with evidence clips & human review** | Six event types feed the review queue. FastAPI supports `viewer`, `reviewer`, and `admin` keys, plus `POST /retention/purge`. Hosted Streamlit supports a shared password. The CLI supports event and run-file retention. | Verify the pilot's access configuration, decide whether dashboard reviewers need individual accounts, and schedule retention under the site's policy. |
| **5. Inactivity rules with task exceptions** | `stationary_task`, `allowed_wait`, `rule_overrides` unit-tested and wired in `build_rules` | Field-validate false-alert rates against real wait cycles |
| **6. Labeled pilot evaluation, error analysis, limitations** | `lumen eval report` supports COCO, MOT, labeled event intervals, and review outcomes. | Label representative shifts on the target cameras, measure missed events and false alerts per camera-hour, and resolve repository and model licensing. |

---

## 5. Post-Pilot Roadmap (Phases 2–4)

Do **not** pull Phases 2–4 into Phase 1 milestones without dedicated hardware and budget:

1. **Phase 1.5 Pilot Hardening** covers target-camera evaluation, sustained multi-stream testing, site access and retention configuration, database migrations, and license clearance. See the verification checklist above.
2. **Phase 2 Human Activity Intelligence:** Machine-state telemetry bridge (`POST /telemetry/machine-state` + `context.machine_telemetry_file` synced to `InactivityRule` wait cycles) is now live as the first bridge; next step is workstation action/HOI cues (`CarDA`/site-labeled assembly & tooling clips).
3. **Phase 3 3D Human Intelligence:** Camera extrinsics calibration, optional homography/RGB-D depth, factory-coordinate proximity indicators.
4. **Phase 4 Industrial Intelligence & Digital Twin:** Short-term uncertainty-aware trajectory cues, ergonomic risk summaries, and synchronized KAI 3D factory state exchange.
