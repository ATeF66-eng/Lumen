---
name: kai-industrial-dashboard-ux
description: Design, implement, or refine KAI's Streamlit industrial operations interfaces, including overview dashboards, camera monitoring, event review, analytics, zones, workstation views, and operational status screens. Use when a task changes dashboard layout, visual hierarchy, interaction design, charts, tables, or UI states.
---

# KAI Industrial Dashboard UX Engineering

## Goal

Build a professional industrial operations interface that helps an authorized operator understand system state, inspect evidence, and review event candidates. The interface is not a generic admin template and must not imply that uncertain computer-vision outputs are facts.

## Design system

Use the approved Dark Industrial tokens from `AGENTS.md`:

- Background `#070B12`; surface `#0E1520`; elevated surface `#121B28`.
- Border `#1E2A3A`; primary text `#E6EDF7`; muted text `#7C8CA3`.
- Cyan `#22D3EE`; blue `#3B82F6`; success `#34D399`; warning `#FBBF24`; critical `#F87171`.

Centralize theme and styling decisions. Avoid one-off colors, duplicated CSS, arbitrary spacing values, and visual overrides scattered across page modules. Use color as a secondary cue; never communicate status by color alone.

## Information hierarchy

1. Put page identity and the user's current operational context first.
2. Surface only the most useful high-level KPIs near the top.
3. Group related information into clearly labeled sections.
4. Use concise labels, consistent units, and explicit timestamps/time zones where relevant.
5. Keep primary actions visually distinct from secondary actions.
6. Prefer progressive disclosure for detailed event evidence and configuration controls.

Avoid overcrowded KPI rows, excessive borders, decorative gradients, unnecessary animations, and charts without a clear operational question.

## KAI-specific interface patterns

### Overview

- Show camera/service connection state, active temporary tracks, pending event candidates, and processing metrics only when the data source provides them.
- Label demo values as **Mock Data** or **Simulated** in a persistent and unmistakable way.
- Keep recent event candidates scannable and link them to their evidence/review detail when available.
- Distinguish unavailable, stale, simulated, and live-connected states.

### Live monitoring

- Start with authorized recorded clips and clearly identified camera metadata.
- Do not imply that RTSP streaming is supported directly by Streamlit unless a real, tested integration exists.
- Provide clear camera selection, timeline context, and overlay controls when the underlying data supports them.
- Do not invent detections, poses, track IDs, zones, or timestamps when footage/annotations are absent.

### Events and review

- Present events as **candidates** until a human reviewer changes their status.
- Keep event type, timestamp, camera, zone, temporary track reference, confidence, evidence, triggered rule, and review status close together.
- Make Pending, Confirmed, Dismissed, and Uncertain visually distinct and text-labeled.
- Make the evidence and triggering rule inspectable. Do not design UI copy that accuses or judges a worker.

### Analytics

- State the metric definition, time range, sample size, and unit where practical.
- Do not show a chart if the data is missing, too sparse, or not meaningful.
- Distinguish measured values from mock/demo values.
- Avoid productivity rankings or employee scoring.

## Streamlit implementation guidance

- Prefer native Streamlit components and layout primitives before adding custom HTML or third-party components.
- Use `st.columns`, `st.container`, `st.tabs`, `st.expander`, `st.metric`, `st.dataframe`, `st.plotly_chart`, and forms where they genuinely improve the workflow.
- Use stable widget keys for repeated/dynamic controls.
- Keep page modules focused on composition; put reusable UI pieces in `kai_dashboard/components/` and data preparation in services.
- Keep CSS centralized. If custom CSS is unavoidable, scope selectors narrowly and provide a native-component fallback when practical.
- Use icons consistently and provide text labels; do not rely on emoji or color alone for meaning.
- Use `st.empty`/loading states only when an operation actually takes time. Avoid decorative spinners.
- Do not add a frontend framework or custom component dependency to solve a layout problem that native Streamlit can handle.

## Charts and tables

- Choose chart type based on the question: time series for trends, bars for category comparison, distributions for composition, and tables for exact records.
- Label axes, units, time ranges, and legends. Avoid misleading scales and unnecessary 3D charts.
- Keep chart palettes consistent with the design tokens and preserve readability in dark mode.
- Use tables for detailed review; keep important columns visible and avoid horizontal sprawl where possible.
- Sort and filter deterministically. Show the active filters and an explicit empty state when no rows match.

## UI states and accessibility

For every data-driven area, consider:

- Loading: explain what is loading; do not show an indefinite spinner for static data.
- Empty: explain why there is no content and what can happen next.
- Error: provide a concise, actionable message without exposing secrets or stack traces to operators.
- Stale/unavailable: state freshness or connection limitations.
- Mock: show an unmistakable simulation label.

Use readable font sizes, sufficient contrast, clear focus/labels, descriptive button text, and non-color status cues. Do not make controls depend on hover alone.

## Before completion

- Check the page at a narrow and a wide viewport when practical.
- Verify visual consistency with neighboring pages and shared components.
- Confirm mock/live/unavailable states are not ambiguous.
- Run relevant tests and report screenshots or runtime observations only if they were actually obtained.
