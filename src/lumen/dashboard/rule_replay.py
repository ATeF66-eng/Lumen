"""Try a rule draft on a finished recording, for one signed-in account, and keep a receipt.

Only stored detections are read. No model runs, and nothing but the receipt is written: no recording, observation,
picture, message, or training image. A receipt is a statement about a draft. It approves and changes nothing.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st
import yaml
from pydantic import ValidationError

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.camera.scene import SCENE_PROBLEMS, Scene, position_problem, scene_at, scene_problems
from lumen.config import AppConfig, EventsConfig, LoadedConfig, Settings, get_settings
from lumen.dashboard.auth import enforce_dashboard_auth
from lumen.dashboard.components import data_table
from lumen.dashboard.data import OVERVIEW_REVIEW_TARGET_KEY, run_label
from lumen.dashboard.i18n import own, t
from lumen.dashboard.rule_drafts import RuleDrafts, authorized_rule_drafts
from lumen.dashboard.runtime import load_repository
from lumen.eval.annotations import EventAnnotationFile
from lumen.eval.comparison import EventComparison, compare_events
from lumen.eval.review_eligibility import is_demonstration
from lumen.rule_builder.check import CameraFacts
from lumen.rule_builder.draft import (
    RULE_NAMES,
    DraftContent,
    DraftError,
    Revision,
    event_differences,
)
from lumen.rule_builder.release import ReleaseConflict, ReleaseLog, release_folder
from lumen.rule_builder.replay import (
    REPLAY_VERSION,
    Pair,
    Receipt,
    ReplayCancelled,
    ReplayRejected,
    recording_digest,
    replay,
)
from lumen.schemas import (
    TRUSTED_TIMESTAMP_SOURCES,
    Event,
    EventType,
    RunStatus,
    utcnow,
)
from lumen.storage import EventFilter, Repository, StoredRun

logger = logging.getLogger(__name__)
_KEY = "rule_replay_"

LIMITATIONS = {
    "gaps": "The recording has breaks. Nobody knows what happened in them.",
    "failed_pictures": "Detection failed in some pictures of the recording.",
    "cut_observations": "Some observations were there in the first or the last picture, so they may really be longer.",
    "uneven_times": "The times of the video are uneven, so seconds can be slightly wrong.",
    "rules_not_judged": "Some rules could not be judged with this recording.",
    "part_only": "Only a part of the recording was used.",
    "other_position": "The recording was made before the camera got its present position, so it shows another view.",
    "other_models": "The recording was made with other model files than this draft would use.",
    "other_detection_limits": "The recording was made with other detection settings than this draft would use.",
}
STALE = {
    **SCENE_PROBLEMS,
    "draft_changed": "The draft has a newer version or was discarded.",
    "baseline_changed": "The configuration it was compared with was changed.",
    "recording_changed": "The recording was deleted or changed.",
    "camera_or_models_changed": "The camera, a model file, or what the engine can do changed.",
    "newer_replay_version": "Replays are now counted in another way.",
    "receipt_unreadable": "The receipt was changed or cannot be read.",
}


def _artifact(run: StoredRun, key: str, name: str) -> Path | None:
    """Return a file of the recording, never one outside its folder."""
    try:
        root = run.output_dir.resolve()
        path = (root / run.manifest.outputs.get(key, name)).resolve()
        return path if path.is_relative_to(root) and path.is_file() else None
    except (OSError, ValueError):
        return None


class RuleReplays:
    """Replays and receipts for one account. Use :func:`authorized_rule_replays`, and make a new one for every action."""

    def __init__(
        self, context: AuthContext, repository: Repository, drafts: RuleDrafts, folder: Path, releases: ReleaseLog,
        settings: Settings,
    ) -> None:
        self._context, self._repository, self._drafts, self._folder = context, repository, drafts, folder
        self._releases, self._settings_now = releases, settings

    # ---------- What can be used ----------

    def recordings(self, camera_id: str, limit: int = 50) -> list[StoredRun]:
        """Return finished recordings of a camera with stored detections, newest first."""
        if not self._context.can_access_camera(camera_id):
            return []
        found = []
        for offset in range(0, 1000, 200):
            page = self._repository.list_runs(limit=200, offset=offset)
            found += [run for run in page if run.manifest.camera_id == camera_id and self._problem(run) is None]
            if len(page) < 200 or len(found) >= limit:
                break
        return found[:limit]

    @staticmethod
    def _problem(run: StoredRun) -> tuple[str, str] | None:
        if run.manifest.status is not RunStatus.COMPLETED:
            return "not_finished", "The analysis of this recording did not finish."
        if is_demonstration(run):
            return "demonstration", "This is a demonstration, not a recording of the site."
        if _artifact(run, "frames", "frames.jsonl") is None:
            return "no_detections", "The stored detections of this recording were deleted."
        return None

    @staticmethod
    def _settings(run: StoredRun) -> AppConfig:
        """Read the settings the recording was made with from its own folder."""
        path = _artifact(run, "config", "config.yaml")
        try:
            assert path is not None
            return AppConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (AssertionError, OSError, yaml.YAMLError, ValidationError):
            raise ReplayRejected(
                "settings_unknown", "The settings of this recording were deleted, so its signals are not known.") from None

    @staticmethod
    def _facts(run: StoredRun) -> CameraFacts:
        manifest = run.manifest
        return CameraFacts(
            camera_id=manifest.camera_id, width=manifest.source_width, height=manifest.source_height,
            source_fps=manifest.source_fps, clock=manifest.timestamp_source in TRUSTED_TIMESTAMP_SOURCES,
            live=manifest.video_path.startswith("live://"), run_id=manifest.run_id)

    def baseline(self, content: DraftContent) -> tuple[str, str, EventsConfig]:
        """Return the name, fingerprint, and rules in use that a draft is compared with: the active release, or the
        installed configuration.

        The zones, workstations, and machine states are the ones of the draft, so only the rules differ.
        """
        try:
            active = self._releases.active(content.camera_id)
        except ReleaseConflict as exc:
            raise ReplayRejected("releases_unreadable", str(exc)) from exc
        if active is not None and active.rules is not None:
            return f"release {active.version}", active.digest, EventsConfig.model_validate(active.rules.events)
        current = self._drafts.catalog.profile(content.base_name)
        return content.base_name, current.config_hash, current.config.events

    def _with_rules(self, content: DraftContent, events: EventsConfig, facts: CameraFacts) -> LoadedConfig:
        config = {**content.config, "events": events.model_dump(mode="json")}
        return self._drafts.prepared(content.model_copy(update={"config": config}), facts)

    def scene(self, content: DraftContent, moment: datetime) -> Scene:
        """Return the position of the camera at a moment, and the zones of a draft."""
        return scene_at(self._settings_now, content.camera_id, moment, zones=content.zones,
                        zones_file=content.app_config.context.zones_file)

    def _other_position(self, run: StoredRun) -> bool:
        """Whether a recording shows another view than the camera has now. Without a clock nobody knows, and nothing is said."""
        manifest = run.manifest
        if manifest.timestamp_anchor is None or manifest.timestamp_source not in TRUSTED_TIMESTAMP_SOURCES:
            return False
        then = scene_at(self._settings_now, manifest.camera_id, manifest.timestamp_anchor, zones=None)
        return position_problem(self._settings_now, manifest.camera_id, then, recording=True) is not None

    def _stored_events(self, run_id: str) -> list[Event]:
        if not self._context.can(Permission.EVENTS_READ):
            return []
        events, total = [], 1
        while len(events) < total:
            page, total = self._repository.list_events(EventFilter(run_id=run_id, limit=1000, offset=len(events)))
            if not page:
                break
            events += page
        return events

    # ---------- Run ----------

    def run(
        self, draft_id: str, number: int, run_id: str, *, start_s: float = 0.0, end_s: float | None = None,
        recheck: Callable[[], AuthContext | None] | None = None, stop: Callable[[], bool] = lambda: False,
        progress: Callable[[float], None] = lambda _: None,
        labels: tuple[EventAnnotationFile, Sequence[tuple[float, float]]] | None = None,
    ) -> Receipt:
        """Compare one exact revision with the rules in use on one recording, and keep the receipt.

        ``recheck`` returns the account as it is now. ``labels`` are what a person wrote down, and the seconds that were
        labelled completely. Raises :class:`ReplayRejected` with a reason, or :class:`ReplayCancelled`.
        """
        self._context.require(Permission.RULES_DRAFT)
        self._context.require(Permission.RUNS_READ)
        revision, summary = self._drafts.check(draft_id, number)
        content = revision.content
        if summary.state == "blocked":
            raise ReplayRejected("draft_not_possible", "The engine cannot do what this draft asks for. Check it first.")
        run = self._repository.get_run(run_id)
        if run is None:
            raise ReplayRejected("no_recording", "There is no such recording.")
        if run.manifest.camera_id != content.camera_id:
            raise ReplayRejected("another_camera", "The recording belongs to another camera than the draft.")
        if (problem := self._problem(run)) is not None:
            raise ReplayRejected(*problem)
        recorded, facts = self._settings(run), self._facts(run)
        path = _artifact(run, "frames", "frames.jsonl")
        assert path is not None
        name, digest, events = self.baseline(content)
        baseline = self._with_rules(content, events, facts)
        proposed = self._drafts.prepared(content, facts)
        changed = frozenset(item.rule for item in event_differences(events, content.events) if item.rule)

        try:
            # The scene of the moment before the trial. If somebody approves another position meanwhile, the result is stale at once.
            scene, other_position = self.scene(content, utcnow()), self._other_position(run)
        except ValueError as exc:
            raise ReplayRejected("position_unreadable", SCENE_PROBLEMS["position_unreadable"]) from exc

        def stopped() -> bool:
            now = self._context if recheck is None else recheck()
            return stop() or now is None or not now.can(Permission.RULES_DRAFT) or not now.can(Permission.RUNS_READ) or (
                not now.can_access_camera(content.camera_id)) or self._repository.get_run(run_id) is None

        def judge(first: Sequence[Event], second: Sequence[Event]) -> EventComparison:
            assert labels is not None
            return compare_events(
                labels[0], first, second, camera_id=content.camera_id, labelled=labels[1],
                labelled_types=changed or frozenset(EventType))

        if labels is not None and labels[0].camera_id != content.camera_id:
            raise ReplayRejected("another_camera", "The labels belong to another camera than the draft.")
        result = replay(
            path, run.manifest, recorded, baseline, proposed, changed=changed, start_s=start_s, end_s=end_s, stop=stopped,
            progress=progress, stored=self._stored_events(run_id), judge=judge if labels is not None else None)
        if stopped():
            raise ReplayCancelled("The replay was stopped.")
        if other_position:
            result = result.model_copy(update={"limitations": (*result.limitations, "other_position")})
        receipt = Receipt(
            receipt_id=uuid4().hex, created_at=utcnow(), created_by=self._context.actor_label, draft=revision.reference,
            draft_digest=revision.digest, camera_id=content.camera_id, baseline=name, baseline_digest=digest,
            run_id=run_id, facts_digest=summary.facts_digest, start_s=start_s, end_s=end_s, result=result,
            scene=scene)
        self._store(receipt)
        return receipt

    # ---------- Receipts ----------

    def _store(self, receipt: Receipt) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        target = self._folder / f"{receipt.receipt_id}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(f"{receipt.digest}\n{receipt.model_dump_json(indent=1, exclude=None if receipt.scene else {'scene'})}", encoding="utf-8")
        os.replace(temporary, target)

    def receipt(self, receipt_id: str) -> Receipt | None:
        """Return a receipt of a camera this account may see. A changed file is refused."""
        if len(receipt_id) != 32 or not receipt_id.isalnum():
            return None
        try:
            digest, _, text = (self._folder / f"{receipt_id}.json").read_text(encoding="utf-8").partition("\n")
            receipt = Receipt.model_validate_json(text)
        except (OSError, ValueError, ValidationError):
            return None
        if receipt.digest != digest or receipt.receipt_id != receipt_id:
            logger.warning("a replay receipt was changed outside Lumen")
            return None
        return receipt if self._context.can_access_camera(receipt.camera_id) else None

    def receipts(self, draft: str) -> list[Receipt]:
        """Return the receipts of one exact revision, such as ``<id>@2``, newest first."""
        found = [receipt for path in self._folder.glob("*.json")
                 if (receipt := self.receipt(path.stem)) is not None and receipt.draft == draft]
        return sorted(found, key=lambda item: (item.created_at, item.receipt_id), reverse=True)

    def stale(self, receipt: Receipt) -> tuple[str, ...]:
        """Say everything that is not the same any more. An empty answer means the receipt still holds."""
        draft_id, _, number = receipt.draft.partition("@")
        saved = self.receipt(receipt.receipt_id)
        if saved != receipt:
            return ("receipt_unreadable",)
        found = []
        newest = self._drafts.load(draft_id)
        revision = self._drafts.load(draft_id, int(number))
        if revision is None or newest is None or newest.revision != revision.revision or (
            revision.digest != receipt.draft_digest) or draft_id not in {item.draft_id for item in self._drafts.all()}:
            return ("draft_changed",)
        try:
            if self.baseline(revision.content)[1] != receipt.baseline_digest:
                found.append("baseline_changed")
        except (DraftError, ReplayRejected):
            found.append("baseline_changed")
        run = self._repository.get_run(receipt.run_id)
        path = _artifact(run, "frames", "frames.jsonl") if run is not None else None
        if path is None or recording_digest(path) != receipt.result.recording_digest:
            found.append("recording_changed")
        if self._drafts.check(draft_id, int(number))[1].facts_digest != receipt.facts_digest:
            found.append("camera_or_models_changed")
        if receipt.result.version != REPLAY_VERSION:
            found.append("newer_replay_version")
        try:
            # An older receipt does not name its scene, but it says when it was made.
            scene = receipt.scene or self.scene(revision.content, receipt.created_at)
            found += [item.code for item in scene_problems(
                self._settings_now, receipt.camera_id, scene, self._drafts.catalog.folder)]
        except ValueError:
            found.append("position_unreadable")
        return tuple(found)


def authorized_rule_replays(
    context: AuthContext, repository: Repository, *, drafts: RuleDrafts | None = None, settings: Settings | None = None,
) -> RuleReplays:
    """Return the replays for one account. Call it for every action with a freshly checked account."""
    resolved = settings or get_settings()
    if resolved.is_public_demo:
        raise AuthorizationError(Permission.RULES_DRAFT, "the public demo has no rule drafts")
    context.require(Permission.ZONES_READ)
    context.require(Permission.RUNS_READ)
    return RuleReplays(
        context, repository.scoped_to(context.camera_scope), drafts or authorized_rule_drafts(context, repository),
        resolved.effective_output_dir.resolve() / "rule-replays", ReleaseLog(release_folder(resolved)), resolved)


# ---------- Show ----------


def _count(value: int | None) -> str:
    return "–" if value is None else f"{value:,}"


def _time(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def rule_rows(receipt: Receipt) -> list[dict[str, str]]:
    """Return one row for each rule. A dash is unknown or off, never zero."""
    states = {"off": "Off", "no_targets": "Nothing to watch", "unavailable": "Not known"}
    rows = []
    for item in receipt.result.rules:
        used = "–" if not item.opportunities else f"{(item.usable or 0) / item.opportunities:.0%} of {item.opportunities:,}"
        rows.append({
            "Rule": RULE_NAMES[item.rule],
            "Result": states.get(item.state, "Compared") + (f": {item.reason}" if item.reason else ""),
            "In use": _count(item.baseline) if item.baseline_on else "off",
            "Draft": _count(item.proposed) if item.proposed_on else "off", "Same": _count(item.unchanged),
            "Other time": _count(item.shifted), "New": _count(item.added), "Gone": _count(item.removed),
            "Seconds in use": "–" if item.baseline_seconds is None else f"{item.baseline_seconds:.1f}",
            "Seconds draft": "–" if item.proposed_seconds is None else f"{item.proposed_seconds:.1f}",
            "Signal usable": used,
        })
    return rows


_KINDS = {"unchanged": "Same", "shifted": "Other time", "added": "New", "removed": "Gone"}


def pair_rows(pairs: Sequence[Pair]) -> list[dict[str, str]]:
    """Return one row for each occurrence."""
    def side(item) -> str:
        if item is None:
            return "–"
        edges = [t(words) for words, cut in (("(from the start)", item.cut_at_start), ("(until the end)", item.cut_at_end)) if cut]
        return " ".join([_time(item.start_s), t("to"), _time(item.end_s), *edges])

    return [{
        "Change": _KINDS[item.kind], "Rule": RULE_NAMES[item.rule], "Place": item.place or t("Picture"),
        "Person": "–" if item.track_id is None else f"{item.track_id}", "In use": side(item.baseline),
        "Draft": side(item.proposed), "Opens at": " → ".join(
            _time(one.opened_s) for one in (item.baseline, item.proposed) if one is not None),
        "Stored observation": item.event_id or t("none"),
    } for item in pairs]


def timeline_html(receipt: Receipt) -> str:
    """Draw when observations were open, one line for each side of each rule."""
    part = receipt.result.coverage
    length = max(part.end_s - part.start_s, 1e-6)
    rules = [item for item in receipt.result.rules if item.state == "compared" and (item.baseline or item.proposed)]
    if not rules:
        return ""

    def bars(rule: EventType, side: str) -> str:
        found = []
        for pair in receipt.result.pairs:
            item = getattr(pair, side)
            if pair.rule is not rule or item is None:
                continue
            left = 100 * max(0.0, item.start_s - part.start_s) / length
            width = max(0.6, 100 * (min(item.end_s, part.end_s) - max(item.start_s, part.start_s)) / length)
            dashed = "border:2px dashed currentColor;background:transparent" if pair.kind in {"added", "removed"} else (
                "background:currentColor")
            words = f"{_KINDS[pair.kind]}: {_time(item.start_s)} to {_time(item.end_s)}"
            found.append(
                f'<span title="{words}" style="position:absolute;left:{min(left, 99.4):.2f}%;width:{width:.2f}%;top:3px;'
                f'height:12px;box-sizing:border-box;border-radius:3px;{dashed}"></span>')
        return "".join(found)

    lines = "".join(
        f'<div style="font-size:0.85rem;padding-top:8px;font-weight:700">{RULE_NAMES[item.rule]}</div>' + "".join(
            f'<div style="display:flex;gap:8px;align-items:center;color:{color}"><span style="width:52px;font-size:0.8rem">'
            f'{name}</span><div style="position:relative;flex:1;height:18px;border-radius:4px;'
            f'background:rgba(127,140,170,0.18)">{bars(item.rule, side)}</div></div>'
            for name, side, color in (("In use", "baseline", "var(--lumen-muted, #66728F)"),
                                      ("Draft", "proposed", "var(--lumen-blue, #5E9CFF)")))
        for item in rules)
    words = f"Timeline from {_time(part.start_s)} to {_time(part.end_s)}. The table below has the same times."
    return (f'<div role="img" aria-label="{words}">{lines}<div style="display:flex;justify-content:space-between;'
            f'font-size:0.8rem;padding:4px 0 0 60px"><span>{_time(part.start_s)}</span><span>{_time(part.end_s)}</span>'
            "</div></div>")


def _render_receipt(receipt: Receipt, stale: Sequence[str]) -> None:
    result, part = receipt.result, receipt.result.coverage
    for code in stale:
        st.error(f"This result does not hold any more. {STALE[code]}")
    st.caption(
        f"Recording {receipt.run_id} · {_time(part.start_s)} to {_time(part.end_s)} of {_time(part.recording_s)} · "
        f"{part.pictures:,} pictures, {part.pictures_with_people:,} with people, {part.frames_per_second:g} per second · compared with {receipt.baseline} · "
        f"{receipt.created_at:%Y-%m-%d %H:%M} UTC")
    rows = rule_rows(receipt)
    data_table(pd.DataFrame([row for row, item in zip(rows, result.rules, strict=True) if item.state in {
        "compared", "unavailable"}]), key=f"{_KEY}rules", wrap=True, alt="Observations of both sides")
    for state, words in (("no_targets", "Nothing to watch, because no zone or workstation fits"), ("off", "Off on both sides")):
        if names := [t(RULE_NAMES[item.rule]) for item in result.rules if item.state == state]:
            st.caption(f"{words}: {', '.join(names)}.")
    if timeline := timeline_html(receipt):
        st.html(timeline)
        st.caption("A dashed bar exists on one side only.")
    if result.pairs:
        data_table(pd.DataFrame(pair_rows(result.pairs)), key=f"{_KEY}pairs", wrap=True, alt="Every occurrence")
        if result.not_listed:
            st.caption(f"{result.not_listed:,} more are counted but not listed.")
        linked = [item for item in result.pairs if item.event_id]
        if linked:
            chosen = st.selectbox(
                "Stored evidence", linked, key=f"{_KEY}evidence_{receipt.receipt_id}",
                format_func=lambda item: t(f"{_KINDS[item.kind]} · {RULE_NAMES[item.rule]} · {own(item.event_id)}"))
            if st.button("Open in Events & Review", key=f"{_KEY}open", icon=":material/fact_check:"):
                st.session_state[OVERVIEW_REVIEW_TARGET_KEY] = (receipt.run_id, chosen.event_id)
                st.switch_page("app_pages/events_review.py")
        if any(item.kind == "added" and not item.event_id for item in result.pairs):
            st.caption("New observations have no pictures, because the recording kept none for them.")
    if result.labelled is None:
        st.caption(
            "Nobody labelled this recording completely, so nothing here says which side is right. Fewer observations are "
            "not better by themselves.")
    for code in result.limitations:
        st.caption(LIMITATIONS[code])


def render_replay(revision: Revision) -> Receipt | None:
    """Show the panel for one revision, and return the chosen result if it still holds."""
    st.markdown("**Try it on a recording**")
    st.caption(
        "Runs the rules in use and this version over the stored detections of one recording. No model runs, and nothing is "
        "saved but the result.")
    replays = authorized_rule_replays(enforce_dashboard_auth(), load_repository())
    runs = {run.manifest.run_id: run for run in replays.recordings(revision.content.camera_id)}
    if not runs:
        st.info("There is no finished recording of this camera with stored detections.")
        return None
    prefix = f"{_KEY}{revision.draft_id}_{revision.revision}_"
    chosen = st.selectbox("Recording", list(runs), key=f"{prefix}run", format_func=lambda item: t(run_label(runs[item])))
    minutes = max(runs[chosen].manifest.duration_s, 1.0) / 60
    until = st.slider(
        "Until minute", 0.0, minutes, minutes, step=minutes / 100, format="%.1f", key=f"{prefix}until_{chosen}",
        help="It always begins at the start of the recording, because a rule needs what came before.")
    if st.button("Try this version", key=f"{_KEY}start", icon=":material/play_arrow:"):
        bar = st.progress(0.0, text="Reading the recording. Any click on this page stops it.")
        try:
            replays.run(
                revision.draft_id, revision.revision, chosen, end_s=None if until >= minutes - 1e-9 else until * 60,
                recheck=enforce_dashboard_auth, progress=lambda share: bar.progress(share, text="Reading the recording. "
                                                                                    "Any click on this page stops it."))
        except (ReplayRejected, ReplayCancelled, DraftError, PermissionError) as problem:
            st.warning(f"No result. {problem}")
        finally:
            bar.empty()
    found = replays.receipts(revision.reference)
    if not found:
        return None
    by_id = {item.receipt_id: item for item in found}
    if st.session_state.get(f"{prefix}receipt") not in by_id or by_id.keys() - st.session_state.get(f"{prefix}known", set()):
        st.session_state[f"{prefix}receipt"] = found[0].receipt_id
    st.session_state[f"{prefix}known"] = set(by_id)
    receipt = by_id[st.selectbox(
        "Result", list(by_id), key=f"{prefix}receipt",
        format_func=lambda item: f"{by_id[item].created_at:%Y-%m-%d %H:%M} UTC · {by_id[item].run_id}")]
    stale = replays.stale(receipt)
    _render_receipt(receipt, stale)
    return None if stale else receipt


__all__ = ["LIMITATIONS", "STALE", "RuleReplays", "authorized_rule_replays", "render_replay"]
