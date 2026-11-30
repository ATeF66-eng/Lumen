---
name: kai-python-engineering
description: Design, implement, review, or refactor Python code in KAI, especially Streamlit modules, services, data repositories, configuration, API adapters, domain models, and shared components. Use when making architectural or code-quality decisions in the KAI codebase.
---

# KAI Python Engineering

## Engineering objective

Write correct, understandable, testable Python that can evolve with KAI without introducing speculative infrastructure. Prefer straightforward composition and clear module boundaries over patterns added for their own sake.

## Architecture and dependency direction

Use the approved modular structure as needed:

- `config/`: settings, constants, and environment-specific configuration.
- `components/`: reusable Streamlit presentation components.
- `pages/`: page-level composition and user workflows.
- `services/`: application/use-case logic and orchestration.
- `data/`: deterministic mock data and later data adapters/repositories.
- `utils/`: small, genuinely shared helpers.
- `tests/`: unit, integration, and UI tests.

Keep dependency direction understandable:

- UI pages call application services.
- Services depend on repository/adapter interfaces, not Streamlit page modules.
- Data adapters do not import UI modules.
- Shared components do not own business rules or reach into page internals.
- Avoid circular imports and global mutable state.

Do not create all directories or abstractions in advance. Add a module when a concrete responsibility exists.

## Python quality

- Use descriptive names and small functions with one clear responsibility.
- Add type hints to public functions, service boundaries, and data structures.
- Prefer standard-library types, dataclasses, enums, and `TypedDict` where they make contracts clearer.
- Keep functions explicit about inputs, outputs, and side effects.
- Avoid giant page functions, deeply nested conditionals, broad `Any`, unexplained constants, and over-generalized base classes.
- Use docstrings for public interfaces and non-obvious behavior; do not narrate obvious code.
- Use deterministic ordering and stable IDs for testable behavior.
- Separate formatting/presentation from domain decisions.

## Data and domain modeling

- Model event candidates and review decisions explicitly; do not collapse them into a single boolean or ambiguous status.
- Use clear enums/literal values for Pending, Confirmed, Dismissed, and Uncertain.
- Preserve timestamp, camera reference, temporary track reference, confidence, evidence reference, and triggered rule where available.
- Treat Track IDs as temporary references, not person identities.
- Validate data at system boundaries and normalize timestamps/time zones deliberately.
- Keep mock data deterministic and mark it as simulated at the repository/service boundary so the UI can label it consistently.
- Never infer worker intent, productivity, or a confirmed violation from an event candidate.

## Configuration and errors

- Keep configuration centralized and typed where practical.
- Read secrets from environment variables or Streamlit secrets only when an integration actually needs them.
- Never hardcode credentials, tokens, or private endpoints.
- Catch exceptions at boundaries where the application can respond meaningfully; avoid blanket `except Exception` that hides defects.
- Give operators safe, actionable error messages; retain technical details in controlled logs without leaking personal data or secrets.
- Do not silently turn failed data access into plausible-looking mock values.

## Streamlit-specific code organization

- Keep Streamlit UI code in page/component modules, not in domain/service logic.
- Avoid calling Streamlit APIs at import time except for the intentional app entrypoint configuration.
- Use stable widget keys and keep state transitions explicit.
- Cache only expensive, deterministic, safe-to-cache operations; define invalidation behavior.
- Do not use fragments, session state, or callbacks merely because they exist. Use them when they solve a demonstrated problem.
- Prefer the approved `st.Page` / `st.navigation` navigation pattern when implementing the multipage application.

## Dependencies and scope control

- Reuse the standard library or already-installed dependencies when sufficient.
- Before proposing a new package, state the capability gap, alternatives, maintenance cost, and why the package is justified.
- Keep project installation local to `.venv`; never use `sudo pip` or modify system Python.
- Do not build FastAPI, PostgreSQL, object storage, RTSP infrastructure, or cross-camera identity systems during M1.
- Do not modify upstream team CV modules or invent integration contracts.

## Review checklist

Before finishing a change, ask:

1. Is each module responsible for one coherent concern?
2. Are data contracts and state transitions explicit?
3. Are failure and missing-data paths handled honestly?
4. Is any abstraction or dependency unnecessary?
5. Are secrets and personal data protected?
6. Are relevant tests present and passing?
7. Can another team member understand and extend this code?
