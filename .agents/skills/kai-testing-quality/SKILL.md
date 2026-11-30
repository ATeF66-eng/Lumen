---
name: kai-testing-quality
description: Plan, write, run, or review tests and verification for KAI, including Python services, repositories, deterministic mock data, Streamlit pages, UI state, integration boundaries, regressions, and milestone acceptance criteria. Use whenever code changes or a milestone is being verified.
---

# KAI Testing & Quality Engineering

## Quality principle

A generated implementation is not verified until the relevant checks have actually run. Report command output and known gaps honestly. Never claim a test passed if it was skipped, not executed, or only reasoned about.

## Test strategy

Use a practical test pyramid:

1. Unit tests for pure transformations, rule logic, formatting, validation, and service behavior.
2. Repository/adapter tests using deterministic fixtures and controlled failure cases.
3. Integration tests at agreed module boundaries using fakes/mocks; never invent upstream API contracts.
4. Streamlit AppTest or focused UI tests for important rendering, interaction, and state behavior when suitable.
5. Manual runtime review for visual quality and workflows that automated tests cannot reliably assess.

Do not create tests that depend on real cameras, factory networks, credentials, or external services unless explicitly authorized and isolated.

## Pytest conventions

- Keep tests under `tests/` and mirror meaningful source boundaries.
- Use descriptive names: `test_<behavior>_<expected_result>`.
- Prefer small fixtures with deterministic data.
- Test normal behavior, boundary values, missing fields, invalid values, and failure paths.
- Avoid order-dependent tests, real sleeps, random unseeded data, and network access.
- Mock at external boundaries; do not mock the unit's internal implementation so heavily that the test only repeats the code.
- Keep assertions focused on observable behavior, not private implementation details.

Typical commands from the project root:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/path_to_test.py -q
.venv/bin/python -m pip check
```

Use the actual project interpreter. Do not silently fall back to system Python.

## Streamlit verification

- Use `streamlit.testing.v1.AppTest` when it fits the page and installed Streamlit version.
- Test important page rendering, widget defaults, interactions, filtering, and empty/error states.
- Keep page code importable and avoid unnecessary side effects at import time.
- When a visual result matters, run the app and inspect it at practical viewport sizes; do not claim visual verification without seeing the running UI.
- Do not add a browser automation framework unless the project has a concrete need and the dependency is approved.

## KAI-specific test cases

Where the corresponding feature exists, verify:

- Mock records carry an explicit mock/simulated marker and the UI exposes it.
- Track references remain temporary references and are never presented as employee identities.
- Event candidates remain candidates until a reviewer changes the review status.
- All supported review states are handled: Pending, Confirmed, Dismissed, Uncertain.
- Missing evidence, camera metadata, confidence, or timestamps produce explicit unavailable states rather than invented values.
- Time ranges, sorting, filters, and aggregation are deterministic.
- Service failures are visible and do not silently substitute plausible measurements.
- Sensitive data and secrets do not appear in logs or test output.

Do not test or encode worker intent, productivity scores, or automatic judgments about individuals.

## Milestone acceptance

For each task, define acceptance criteria before coding. A milestone report must distinguish:

- Implemented: code/files that exist.
- Tested: commands that actually ran and their outcomes.
- Manually verified: behavior observed in a running application.
- Not verified: anything not exercised.
- Known limitations: remaining risks or placeholders.

A passing test suite does not prove the UI is visually polished or that external integrations work. Verify each claim at the right level.

## Regression discipline

- Run focused tests during development.
- Run the relevant full suite before completing a milestone.
- Preserve existing tests unless a behavior change is intentional and documented.
- When fixing a bug, add a regression test that fails before the fix where practical.
- Do not weaken assertions merely to make a failing test pass.
