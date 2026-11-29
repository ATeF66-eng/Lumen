# Extending Lumen

This guide is for developers adding a rule, a workstation profile, or a perception backend. Keep
the Phase 1 boundaries: no identity, no cross-camera re-identification, no audio, no worker
scoring, and no machine/safety integration. Every new output must remain a reviewable candidate.

## 1. Adding an event rule

Rules live in `src/lumen/events/rules/`. They observe one `FrameResult` and return
`Observation` records; the shared `EventEngine` owns the lifecycle.

### Step 1: add configuration

Add a Pydantic model to `src/lumen/config.py`, then add it to `EventsConfig`:

```python
class MyRuleConfig(_ConfigModel):
    enabled: bool = False
    threshold_s: float = Field(default=30.0, gt=0.0)
    cooldown_s: float = Field(default=60.0, ge=0.0)
```

Use explicit defaults, units in the field name, and validation bounds. Unknown YAML keys are
rejected by the config model, so a new rule is opt-in.

### Step 2: implement the rule

Create `src/lumen/events/rules/my_rule.py`:

```python
class MyRule:
    rule_id = "my_rule"
    rule_version = "1.0"

    def __init__(self, config: MyRuleConfig, *, fps: float) -> None:
        self._config = config
        self._policy = LifecyclePolicy(
            debounce_frames=debounce_frames_for_seconds(config.threshold_s, fps),
            hysteresis_frames=1,
            cooldown_s=config.cooldown_s,
        )

    def observe(self, frame_result: FrameResult) -> list[Observation]:
        if not self._config.enabled:
            return []
        # Inspect frame_result.detections / .keypoints / .timestamp.
        # Return Observation records with a stable EventKey and explicit params.
        return []
```

Rules must:

- return an empty list when the condition is absent or the evidence is insufficient;
- use a stable `EventKey` so lifecycle merging is correct;
- set `confidence` only when a real score exists, and set a matching `confidence_basis`;
- put effective parameters in `params` so the reviewer can see why the candidate opened;
- never mutate `FrameResult`, the repository, or evidence files;
- never call the network, download weights, or read identity data.

Use `debounce_frames_for_seconds` for time-based thresholds. A streak of `N` frames spans
`(N - 1) / fps` seconds; the helper accounts for that.

### Step 3: register it in the factory

Add the rule to `src/lumen/events/factory.py` only when its run-level prerequisites exist:

```python
if config.my_rule.enabled and pose_enabled:
    rules.append(MyRule(config.my_rule, fps=fps))
```

The factory should omit rules that cannot produce observations, so a run does not create empty
evidence directories. The rule must still defend against missing per-frame prerequisites.

### Step 4: expose the event type

If this is a new public candidate type, add it to `EventType` in `src/lumen/schemas.py`, update
`RULE_IDS`, export schemas with `lumen export-schemas`, and update `docs/CONTRACTS.md`. If it reuses
an existing type, use a distinct `rule_id` instead. New public fields require schema-version
review.

### Step 5: test

Add tests under `tests/` for:

- a positive observation with the expected key, params, and confidence basis;
- no observation when prerequisites are missing;
- debounce, hysteresis, cooldown, merge, and `open_at_end` behavior through `EventEngine`;
- profile overrides or exclusions if the rule is workstation-scoped;
- factory omission when the backend or context is absent.

Use fake detections, keypoints, and timestamps. Tests must not need weights, network, or a GPU.

### Step 6: document and evaluate

Update `docs/RULES.md` with the observation, defaults, prerequisites, confidence, and known false
positives. If the event has a time interval, add labels to `docs/ANNOTATION_GUIDELINES.md` and a
hand-computed evaluation fixture. Run:

```powershell
.venv\Scripts\ruff.exe check .
.venv\Scripts\pytest.exe
lumen demo --output-dir outputs/demo --force
```

## 2. Adding a workstation profile

Workstation profiles are YAML files referenced from the run config:

```yaml
context:
  zones_file: zones/cam01.yaml
  workstation_files: ["workstations/cam01.yaml"]
```

A profile looks like:

```yaml
schema_version: "1.0"
id: station_1
name: "Assembly station 1"
camera_id: cam01
zone_ids: ["assembly_station"]
expected_occupancy:
  - days: ["mon", "tue", "wed", "thu", "fri"]
    start_time: "08:00"
    end_time: "17:00"
    timezone: "UTC"
stationary_task: false
allowed_wait: false
rule_overrides: {}
notes: "Replace the window with the site's actual shift."
```

Checklist:

1. Use the same `camera_id` as the zones file and the run config.
2. Reference only zone ids that exist in that camera's zones file.
3. Use lowercase day names and `HH:MM` times. Windows cannot cross midnight in Phase 1; split a
   night shift into two windows.
4. Set `stationary_task: true` or `allowed_wait: true` when stillness is normal for the station.
   Either flag excludes the profile from `inactivity_candidate`.
5. Use `rule_overrides` only to disable a rule for this profile, for example
   `{inactivity_candidate: {enabled: false}}`. Unknown rule ids are rejected.
6. Keep `notes` free of names and personal data.

Profiles are context, not targets. They must not encode a quota, a performance expectation, or a
judgment about a worker.

## 3. Adding a perception backend

Perception boundaries are Protocols in `src/lumen/perception/base.py`:

```text
Detector.detect(frame, *, frame_index, camera_id) -> list[Detection]
Tracker.update(detections, *, frame=None) -> list[Detection]
PoseEstimator.estimate(frame, *, detections, frame_index, camera_id) -> list[Keypoints]
```

To add a backend:

1. Implement the Protocol in a new module under `src/lumen/perception/`.
2. Lazy-import heavy ML libraries so the fake/test path stays offline and fast.
3. Return boxes in the pixel space of the frame you received. The pipeline maps them back to
   native pixels; do not scale twice.
4. Populate `model_info` with the real name, version/content identity, backend, and device. Use
   `null` for unknown values, never a fabricated version.
5. Raise `PerceptionError` with an actionable message when configuration or inference fails. Do not
   silently fall back to another model.
6. Keep track ids temporary and per-camera. Reset tracker state at run boundaries.
7. Add a deterministic fake or fixture path so tests do not require weights, network, or a GPU.

Wire the backend through `src/lumen/config.py` and the backend selection in
`src/lumen/perception/`. Update `docs/CONTRACTS.md` and the manifest's model list when the public
contract changes.

## 4. Adding an evaluation metric

Evaluation code lives in `src/lumen/eval/`. A metric should:

- accept validated run artifacts and explicit ground truth;
- return `None` when the denominator is absent, never a fabricated score;
- document its matching rule and limitations in the report and `docs/CONTRACTS.md`;
- have a hand-computed fixture in `tests/` with the expected value written out;
- avoid adding a heavyweight dependency when the existing stack can express the metric;
- keep detection, tracking, event, runtime, and review sections separate.

If a new metric changes the report shape, update `src/lumen/eval/report.py` and the committed
sample report command in `reports/eval_report.md`.

## 5. Definition of done

A change is ready when:

- `ruff check .` passes;
- `pytest` passes offline and CPU-only;
- the demo still produces its expected candidates;
- new public records validate and export;
- docs explain the observation, prerequisites, limits, and privacy impact;
- no secrets, videos, weights, or restricted data are committed.
