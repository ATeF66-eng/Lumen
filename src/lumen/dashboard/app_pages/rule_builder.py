"""Rule Builder page — write and check drafts of the safety rules. A draft changes nothing that runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import (
    enforce_dashboard_auth,
    get_dashboard_auth_service,
    require_backend_permission,
    require_dashboard_access,
)
from lumen.dashboard.components import data_table, empty_state, panel, render_page_header
from lumen.dashboard.i18n import own, t, words_of
from lumen.dashboard.registry import TOOL_PAGES
from lumen.dashboard.rule_drafts import RuleDrafts, authorized_rule_drafts
from lumen.dashboard.rule_releases import render_propose, render_releases
from lumen.dashboard.rule_replay import render_replay
from lumen.dashboard.runtime import load_repository
from lumen.rule_builder.check import CapabilitySummary, preview
from lumen.rule_builder.draft import (
    FORM,
    RULE_NAMES,
    Difference,
    DraftError,
    Request,
    Revision,
    kept_fields,
    limits_of,
)
from lumen.schemas import EventType

PAGE = next(page for page in TOOL_PAGES if page.slug == "rule-builder")
_KEY = "rule_builder_"
_FLASH = f"{_KEY}flash"
_NO_ZONES = "No zones"
_ITEMS = {"helmet": "Helmet", "vest": "Vest"}
_STATES = {
    "off": "Off", "ready": "Ready", "partly": "Ready in part", "missing": "Nothing to watch", "blocked": "Not possible"}
_UNITS = {"seconds": "seconds", "frames": "pictures in a row", "share": "0 to 1", "speed": "person heights per second"}


def _drafts() -> RuleDrafts:
    """Check the account again for every action, not only when the page was drawn."""
    return authorized_rule_drafts(enforce_dashboard_auth(), load_repository())


def _apply(action: str, change: Callable[[RuleDrafts], Revision | None], done: str) -> None:
    """Do one change, record it, and show the result after the page is drawn again."""
    auth = enforce_dashboard_auth()
    try:
        require_backend_permission(auth, Permission.RULES_DRAFT)
        result = change(_drafts())
        service = get_dashboard_auth_service() if auth.is_authenticated else None
        if service is not None and not service.read_only:
            service.record_audit_event(
                actor=auth, action=action, outcome="success", target_type="rule_draft",
                target_id=result.reference if result else None, fail_closed=False)
    except DraftError as exc:
        for problem in exc.problems:
            st.error(f"{problem.text} {problem.fix}".strip())
    except (PermissionError, ValueError, OSError) as exc:
        st.error(f"Not done: {exc}")
    else:
        if result is not None:
            # The box below was already drawn, so its value can only change on the next run.
            st.session_state[f"{_KEY}next"] = result.draft_id
        st.session_state[_FLASH] = done
        st.rerun()


def _shown(value: Any, unit: str = "") -> str:
    if isinstance(value, bool):
        return t("Yes" if value else "No")
    if isinstance(value, list | tuple):
        return ", ".join(t(_ITEMS[item]) if item in _ITEMS else str(item) for item in value) if value and not isinstance(value[0], dict) else (
            t(f"{len(value)} entries") if value else t("None"))
    return f"{value:g} {t(_UNITS.get(unit, ''))}".strip() if isinstance(value, int | float) else str(value)


def difference_rows(items: tuple[Difference, ...]) -> list[dict[str, str]]:
    """Return one row for each difference."""
    return [{
        "Rule": RULE_NAMES[item.rule] if item.rule else "General", "Setting": item.label,
        "Before": _shown(item.before, item.unit), "After": _shown(item.after, item.unit),
    } for item in items]


# ---------- New ----------


def _render_new(drafts: RuleDrafts, *, first: bool) -> None:
    with st.expander("New draft", expanded=first, icon=":material/add:"):
        cameras, profiles = drafts.cameras(), list(drafts.catalog.profiles())
        if not cameras or not profiles:
            st.info("A draft needs a camera with a recording or zones, and a configuration to start from.")
            return
        left, right = st.columns(2, gap="medium")
        with left:
            camera = st.selectbox("Camera", cameras, key=f"{_KEY}new_camera")
        with right:
            base = st.selectbox("Start from", profiles, key=f"{_KEY}new_base", help=(
                "A copy of this configuration. Everything you do not change here stays as it is."))
        zones, stations = drafts.catalog.zones(camera), drafts.catalog.workstations(camera)
        with st.form(f"{_KEY}new", border=False):
            name = st.text_input("Name", key=f"{_KEY}new_name", max_chars=120, placeholder="Welding area: helmet")
            chosen = st.selectbox(
                "Zones", [_NO_ZONES, *zones], key=f"{_KEY}new_zones_{camera}",
                format_func=lambda item: t(item) if item == _NO_ZONES else (
                    f"{item} · {', '.join(zone.name for zone in zones[item].zones)}"))
            picked = st.multiselect(
                "Workstations", list(stations), key=f"{_KEY}new_stations_{camera}",
                format_func=lambda item: f"{stations[item].name} · {item}",
                help="Needed for unexpected absence and possible inactivity.")
            if st.form_submit_button("Create draft", type="primary"):
                _apply("rule_draft.created", lambda mine: mine.new(
                    name, camera, base, zones_name=None if chosen == _NO_ZONES else chosen, workstation_names=picked,
                ), "Draft created. Nothing that runs was changed.")


# ---------- Edit ----------


def _number(rule: EventType, name: str, value: float, key: str, *, whole: bool) -> float | int:
    field, limits = FORM[rule][name], limits_of(rule, name)
    label = f"{t(field.label)} ({t(_UNITS[field.unit])})"
    if whole:
        return st.number_input(
            label, value=int(value), min_value=int(limits.low or 0), step=1, key=key, help=field.help)
    step = 0.05 if field.unit == "share" else 0.005 if field.unit == "speed" else 0.5
    return st.number_input(
        label, value=float(value), min_value=limits.low or 0.0, max_value=limits.high, step=step,
        format="%.3f" if field.unit == "speed" else "%.2f", key=key, help=field.help)


def _render_rule(revision: Revision, rule: EventType, prefix: str) -> tuple[dict[str, Any], Request | None]:
    settings = getattr(revision.content.events, rule.value)
    required = rule in revision.content.events.required_rules
    values: dict[str, Any] = {"enabled": st.toggle(
        "On", value=settings.enabled, disabled=required, key=f"{prefix}enabled",
        help="The configuration demands this rule, so it cannot be turned off here." if required else None)}
    columns = st.columns(2, gap="medium")
    for index, (name, field) in enumerate(FORM[rule].items()):
        value, key = getattr(settings, name), f"{prefix}{name}"
        with columns[index % 2]:
            if field.unit == "yes_no":
                values[name] = st.toggle(field.label, value=value, key=key, help=field.help)
            elif field.unit == "items":
                values[name] = st.multiselect(
                    field.label, list(_ITEMS), default=value, format_func=words_of(_ITEMS), key=key, help=field.help)
            else:
                values[name] = _number(rule, name, value, key, whole=field.unit == "frames")
    wish = next((item for item in revision.content.requests if item.rule is rule), None)
    zones = {zone.id: zone.name for zone in revision.content.zones.zones} if revision.content.zones else {}
    left, right = st.columns(2, gap="medium")
    with left:
        only = st.multiselect(
            "Must be exactly these zones", list(zones), default=[item for item in (wish.zone_ids or ()) if item in zones]
            if wish else [], format_func=zones.__getitem__, key=f"{prefix}zones", disabled=not zones,
            help="Leave empty to watch every zone that fits the rule. Checked against what the engine can do.")
    with right:
        machine = st.toggle(
            "Only while the machine runs", value=bool(wish and wish.machine_state), key=f"{prefix}machine",
            help="Only possible inactivity can do this, and only with fresh machine states.")
    kept = kept_fields(rule)
    if kept:
        st.caption("Kept from the configuration: " + ", ".join(
            f"{name.replace('_', ' ')} = {_shown(getattr(settings, name))}" for name in kept) + ".")
    request = Request(rule=rule, zone_ids=tuple(only) or None, machine_state="running" if machine else None) if (
        only or machine) else None
    return values, request


def _changed(revision: Revision, values: Mapping[EventType, Mapping[str, Any]]) -> dict[EventType, dict[str, Any]]:
    """Leave out what is as before, so that rounding of a shown number changes nothing."""
    found: dict[EventType, dict[str, Any]] = {}
    for rule, fields in values.items():
        settings = getattr(revision.content.events, rule.value)
        for name, value in fields.items():
            before = getattr(settings, name)
            same = abs(before - value) < 1e-9 if isinstance(value, float) else before == value
            if not same:
                found.setdefault(rule, {})[name] = value
    return found


def _render_editor(revision: Revision) -> None:
    prefix = f"{_KEY}{revision.draft_id}_{revision.revision}_"
    with st.form(f"{prefix}form", border=False):
        left, right = st.columns(2, gap="medium")
        with left:
            name = st.text_input("Name", revision.content.name, key=f"{prefix}name", max_chars=120)
        with right:
            note = st.text_input("Note", revision.content.note, key=f"{prefix}note", max_chars=500)
        values, requests = {}, []
        for rule in FORM:
            settings = getattr(revision.content.events, rule.value)
            with st.expander(f"{RULE_NAMES[rule]} · {'on' if settings.enabled else 'off'}"):
                values[rule], request = _render_rule(revision, rule, f"{prefix}{rule.value}_")
                if request:
                    requests.append(request)
        st.caption(
            "Who gets a message, and how urgent an observation is, are not part of a rule. Messages are set on Alerts.")
        if st.form_submit_button("Save as next version", type="primary", icon=":material/save:"):
            _apply("rule_draft.saved", lambda mine: mine.save(
                revision.draft_id, revision.revision, _changed(revision, values), requests=requests, name=name, note=note,
            ), "Saved. Nothing that runs was changed.")


# ---------- Result ----------


def _render_summary(drafts: RuleDrafts, revision: Revision, summary: CapabilitySummary) -> None:
    {"ready": st.success, "missing": st.warning, "blocked": st.error}[summary.state]({
        "ready": "**Possible.** The engine can run these settings with this camera and these models.",
        "missing": "**Something is missing.** A changed rule would watch nothing, or a file is not here.",
        "blocked": "**Not possible.** The engine cannot do what this draft asks for.",
    }[summary.state])
    camera = summary.camera
    size = f"{camera.width}x{camera.height}" if camera.width else "unknown"
    speed = f"{summary.effective_fps:g} pictures per second" if summary.effective_fps else "speed unknown"
    st.caption(f"Checked {summary.checked_at:%Y-%m-%d %H:%M} UTC for {camera.camera_id}: {size}, {speed}.")
    for item in summary.problems:
        st.warning(f"{item.text} {item.fix}".strip())
    idle = [rule for rule in summary.rules if rule.state == "missing" and all(
        item.code == "missing_context" for item in rule.problems)]
    if idle:
        st.info(f"**Nothing to watch:** {', '.join(RULE_NAMES[rule.rule] for rule in idle)}. No zone or workstation of "
                "this draft fits.")
    for rule in summary.rules:
        if rule not in idle and (rule.state == "blocked" or rule.state in {"missing", "partly"} and rule.problems):
            text = " ".join(f"{item.text} {item.fix}".strip() for item in rule.problems)
            (st.error if rule.state == "blocked" else st.info)(f"**{RULE_NAMES[rule.rule]}:** {text}")
        for note in rule.notes:
            st.info(f"**{RULE_NAMES[rule.rule]}:** {note}")
    words = preview(drafts.prepared(revision.content, camera), summary)
    data_table(pd.DataFrame([{
        "Rule": RULE_NAMES[rule.rule], "State": _STATES[rule.state] + (" (must run)" if rule.required else ""),
        "Opens an observation": words.get(rule.rule, "–") if rule.state in {"ready", "partly"} else "–",
        "Watches": ", ".join(rule.targets) or "–",
    } for rule in summary.rules]), key=f"{_KEY}states", wrap=True, alt="What each rule would do")
    with st.expander("Models"):
        data_table(pd.DataFrame([{
            "Step": item.step.replace("_", " ").capitalize(), "File": item.name,
            "On this computer": "Yes" if item.found else "No",
            "Can see": "–" if item.classes is None else ", ".join(item.classes[:6]) + (
                f" and {len(item.classes) - 6} more" if len(item.classes) > 6 else ""),
        } for item in summary.models]), key=f"{_KEY}models", wrap=True, alt="Model files of this draft")


def _render_compare(drafts: RuleDrafts, revision: Revision) -> None:
    numbers = [number for number in drafts.revisions(revision.draft_id) if number != revision.revision]
    others = {f"Version {number} of this draft": (revision.draft_id, number) for number in reversed(numbers)}
    others |= {f"{own(item.content.name)} · {own(item.content.camera_id)} · {item.draft_id[:6]}": (item.draft_id, item.revision)
               for item in drafts.all() if item.draft_id != revision.draft_id}
    if not others:
        st.caption("There is no other draft or version yet.")
        return
    choice = st.selectbox("Compare with", list(others), format_func=t, key=f"{_KEY}compare_{revision.draft_id}_{revision.revision}")
    other = drafts.load(*others[choice])
    if other is None:
        st.info("This version cannot be read any more.")
        return
    rows = difference_rows(drafts.compare(other, revision))
    if rows:
        data_table(pd.DataFrame(rows), key=f"{_KEY}compare_table", wrap=True, alt="Differences between two drafts")
    else:
        st.caption("Both are the same.")


def _render_draft(drafts: RuleDrafts, revision: Revision) -> None:
    content, mine = revision.content, drafts.owns(revision)
    st.caption(
        f"Version {revision.revision} · {content.camera_id} · started from {content.base_name} · "
        f"saved {revision.saved_at:%Y-%m-%d %H:%M} UTC by {revision.owner_name}")
    if drafts.base_changed(content):
        st.warning(
            f"{content.base_name} was changed or removed since this draft was started. The draft still has the old settings.")
    if drafts.zones_changed(content):
        st.warning("The saved zones were changed since this draft was started. It cannot be released any more. Make a new one with "
                   "the zones of now.")
    changes = difference_rows(drafts.changes(revision))
    st.markdown("**What this draft changes**")
    if changes:
        data_table(pd.DataFrame(changes), key=f"{_KEY}changes", wrap=True, alt="Changes against the configuration")
    else:
        st.caption(f"Nothing yet. It is the same as {content.base_name}.")
    if st.button("Check this version", icon=":material/fact_check:", key=f"{_KEY}check"):
        with st.spinner("Asking the engine…"):
            try:
                st.session_state[f"{_KEY}result"] = drafts.check(revision.draft_id, revision.revision)[1]
            except (DraftError, PermissionError, ValueError, OSError) as exc:
                st.error(str(exc))
    summary = st.session_state.get(f"{_KEY}result")
    if isinstance(summary, CapabilitySummary) and summary.draft_digest == revision.digest:
        _render_summary(drafts, revision, summary)
    receipt = render_replay(revision)
    if mine:
        st.markdown("**Ask for its release**")
        render_propose(revision, receipt)
        st.markdown("**Change it**")
        _render_editor(revision)
    else:
        st.info(f"This draft belongs to {revision.owner_name}. Make a copy to change it.")
    with st.expander("Compare, copy, and discard"):
        _render_compare(drafts, revision)
        st.download_button(
            "Download as YAML", drafts.yaml_text(revision), file_name=f"rule-draft-{revision.draft_id[:8]}-{revision.revision}.yaml",
            mime="application/yaml", key=f"{_KEY}yaml", icon=":material/download:")
        if st.button("Make a copy", key=f"{_KEY}copy", icon=":material/content_copy:"):
            _apply("rule_draft.copied", lambda own: own.duplicate(
                revision.draft_id, f"{content.name[:113]} (copy)", revision.revision), "Copied into a draft of your own.")
        if mine:
            sure = st.checkbox("Discard this draft", key=f"{_KEY}sure_{revision.draft_id}")
            if st.button("Discard", key=f"{_KEY}discard", disabled=not sure, icon=":material/delete:"):
                _apply("rule_draft.discarded", lambda own: own.discard(revision.draft_id), "Draft discarded.")


def render() -> None:
    """Render the page, or explain why it is not available."""
    auth: AuthContext = require_dashboard_access(Permission.RULES_DRAFT, allow_public_demo=True)
    render_page_header(PAGE.title, PAGE.purpose, eyebrow=PAGE.group, show_logo=True, scene="surface")
    if get_settings().is_public_demo:
        empty_state("Not available in the public demo", "Rule drafts belong to the cameras of your own site.")
        return
    drafts = authorized_rule_drafts(auth, load_repository())
    if flash := st.session_state.pop(_FLASH, None):
        st.success(flash)
    st.info("Drafts are not used by live detection, recordings, or alerts. Only a release is.", icon=":material/draft:")
    found = {item.draft_id: item for item in drafts.all()}
    _render_new(drafts, first=not found)
    if not found:
        empty_state("No drafts yet", "Create one to change the rules of a camera and check what the engine would do.")
        return
    with panel("Draft", eyebrow="Not in use", key="rule_builder_panel"):
        if (wanted := st.session_state.pop(f"{_KEY}next", None)) in found:
            st.session_state[f"{_KEY}open"] = wanted
        if st.session_state.get(f"{_KEY}open") not in found:
            st.session_state[f"{_KEY}open"] = next(iter(found))
        opened = st.selectbox(
            "Open", list(found), key=f"{_KEY}open",
            format_func=lambda item: f"{found[item].content.name} · {found[item].content.camera_id}")
        _render_draft(drafts, found[opened])
    render_releases(found[opened].content.camera_id)


if __name__ == "__main__":
    render()
