"""From a tried draft to rules a camera uses: ask, approve, publish, and go back. Every step names who and why.

* Asking needs ``rules:draft`` and an own draft with a valid receipt of its replay.
* Approving, publishing, refusing, and going back need ``rules:publish``, which only administrators have.
* Every check runs again at every step. What was true when somebody looked is never enough.

A release changes the rules of the next run. It cannot change models, messages, recipients, or evidence.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import pandas as pd
import streamlit as st
from pydantic import ConfigDict, Field, ValidationError

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.camera.scene import Scene
from lumen.config import (
    ContextConfig,
    EventsConfig,
    LoadedConfig,
    Settings,
    get_settings,
    with_config,
)
from lumen.dashboard.auth import (
    enforce_dashboard_auth,
    get_dashboard_auth_service,
    require_backend_permission,
)
from lumen.dashboard.components import data_table, panel
from lumen.dashboard.i18n import own, t
from lumen.dashboard.pipeline_config import WINDOWS_SAFETY_CONFIG
from lumen.dashboard.rule_drafts import RuleDrafts, authorized_rule_drafts
from lumen.dashboard.rule_replay import LIMITATIONS, STALE, RuleReplays, authorized_rule_replays
from lumen.dashboard.runtime import load_repository
from lumen.events.coverage import resolve_run_scope
from lumen.rule_builder.check import as_problems, capabilities_of
from lumen.rule_builder.draft import RULE_NAMES, Difference, Revision, event_differences
from lumen.rule_builder.release import (
    Entry,
    ReleaseConflict,
    ReleasedRules,
    ReleaseLog,
    apply_release,
    differences_that_silence,
    mandatory_problems,
    release_folder,
    scene_of,
    scene_problem,
    write_once,
)
from lumen.rule_builder.replay import Receipt
from lumen.schemas import LumenModel, TimestampSource, utcnow
from lumen.storage import Repository, StoredRun

logger = logging.getLogger(__name__)
_KEY = "rule_release_"
_ID = re.compile(r"[0-9a-f]{32}")

#: What a replay must have looked at before its draft can be released.
MIN_SECONDS = 120.0
MIN_PICTURES_WITH_PEOPLE = 100
MAX_LOST_SHARE = 0.05
_REFUSED_LIMITATIONS = ("other_position", "other_models", "other_detection_limits", "part_only", "uneven_times")


class _ProposalModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Proposal(_ProposalModel):
    """The wish to release one exact draft version, with the receipt that speaks for it."""

    schema_version: Literal["1.0"] = "1.0"
    proposal_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    camera_id: str
    draft: str
    draft_digest: str
    receipt_id: str
    receipt_digest: str
    #: The release that was active then. 0 means none.
    based_on: int = Field(ge=0)
    by_id: str
    by: str
    at: datetime
    note: str = Field(default="", max_length=500)


class Decision(_ProposalModel):
    """An approval or a refusal. It is written once."""

    proposal_id: str
    kind: Literal["approved", "refused"]
    by: str
    at: datetime
    reason: str = Field(min_length=1, max_length=500)


@dataclass(frozen=True)
class ReleaseProblem:
    """A reason why something cannot be released."""

    code: str
    text: str


class ReleaseRefused(ValueError):
    """Nothing was changed. The active release stays."""

    def __init__(self, problems: list[ReleaseProblem]) -> None:
        self.problems = tuple(problems)
        super().__init__(" ".join(item.text for item in problems))


@dataclass(frozen=True)
class ProposalView:
    """A proposal and everything somebody must see before deciding."""

    proposal: Proposal
    state: Literal["waiting", "approved", "refused", "published"]
    approval: Decision | None
    refusal: Decision | None
    problems: tuple[ReleaseProblem, ...]
    changes: tuple[Difference, ...]
    #: What would not be watched any more.
    lost: tuple[str, ...]
    zones: tuple[str, ...]
    receipt: Receipt | None


class RuleReleases:
    """Releases for one account. Use :func:`authorized_rule_releases`, and make a new one for every action."""

    def __init__(
        self, context: AuthContext, repository: Repository, drafts: RuleDrafts, replays: RuleReplays, folder: Path,
        settings: Settings,
    ) -> None:
        self._context, self._repository, self._drafts, self._replays = context, repository, drafts, replays
        self._log, self._folder, self._settings = ReleaseLog(folder), folder / "proposals", settings

    # ---------- Who ----------

    def _may_publish(self, camera_id: str) -> None:
        self._context.require(Permission.RULES_PUBLISH)
        if not self._context.can_access_camera(camera_id):
            raise AuthorizationError(Permission.RULES_PUBLISH, "this account may not use this camera")

    @staticmethod
    def _reason(text: str) -> str:
        if not text.strip():
            raise ReleaseRefused([ReleaseProblem("no_reason", "Say why. The reason is kept with the release.")])
        return text.strip()[:500]

    # ---------- Read ----------

    def history(self, camera_id: str) -> list[Entry]:
        """Return every release of a camera, oldest first."""
        return self._log.history(camera_id) if self._context.can_access_camera(camera_id) else []

    def active(self, camera_id: str) -> Entry | None:
        history = self.history(camera_id)
        return history[-1] if history else None

    def _read(self, proposal_id: str, name: str, model: Any) -> Any:
        if not _ID.fullmatch(proposal_id):
            return None
        try:
            return model.model_validate(json.loads((self._folder / proposal_id / name).read_text(encoding="utf-8")))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, ValidationError):
            logger.warning("a part of a rule proposal cannot be read")
            return None

    def _proposal(self, proposal_id: str) -> Proposal:
        found = self._read(proposal_id, "proposal.json", Proposal)
        if found is None or not self._context.can_access_camera(found.camera_id):
            raise ReleaseRefused([ReleaseProblem("no_proposal", "There is no such proposal.")])
        return found

    def _published(self, proposal: Proposal) -> Entry | None:
        return next((item for item in self._log.history(proposal.camera_id) if item.proposal_id == proposal.proposal_id), None)

    def proposals(self, camera_id: str) -> list[ProposalView]:
        """Return the proposals of a camera, newest first, each checked against the present."""
        if not self._context.can_access_camera(camera_id) or not self._folder.is_dir():
            return []
        found = [item for path in self._folder.iterdir()
                 if (item := self._read(path.name, "proposal.json", Proposal)) is not None and item.camera_id == camera_id]
        return [self.view(item.proposal_id) for item in sorted(found, key=lambda item: (item.at, item.proposal_id), reverse=True)]

    def view(self, proposal_id: str) -> ProposalView:
        """Check a proposal against the present and show what it would change."""
        proposal = self._proposal(proposal_id)
        approval = self._read(proposal_id, "approved.json", Decision)
        refusal = self._read(proposal_id, "refused.json", Decision)
        published = self._published(proposal)
        revision = self._revision(proposal)
        events = self._events_in_use(proposal.camera_id)
        state = "published" if published else "refused" if refusal else "approved" if approval else "waiting"
        after = revision.content.events if revision else None
        return ProposalView(
            proposal=proposal, state=state, approval=approval, refusal=refusal,
            problems=() if state in {"published", "refused"} else tuple(self._problems(proposal)),
            changes=event_differences(events, after) if after and not published else (),
            lost=tuple(differences_that_silence(events, after)) if after and not published else (),
            zones=tuple(zone.name for zone in revision.content.zones.zones) if revision and revision.content.zones else (),
            receipt=self._replays.receipt(proposal.receipt_id))

    def _revision(self, proposal: Proposal) -> Revision | None:
        draft_id, _, number = proposal.draft.partition("@")
        found = self._drafts.load(draft_id, int(number))
        return found if found is not None and found.digest == proposal.draft_digest else None

    def _events_in_use(self, camera_id: str) -> EventsConfig:
        entry = self._log.active(camera_id)
        if entry is not None and entry.rules is not None:
            return EventsConfig.model_validate(entry.rules.events)
        return self._drafts.catalog.profile(WINDOWS_SAFETY_CONFIG).config.events

    # ---------- Judge ----------

    def _problems(self, proposal: Proposal) -> list[ReleaseProblem]:
        """Run every check again. An empty list means it could be released now."""
        found: list[ReleaseProblem] = []

        def add(code: str, text: str) -> None:
            found.append(ReleaseProblem(code, text))

        active = self._log.active(proposal.camera_id)
        if (active.version if active else 0) != proposal.based_on:
            add("other_release", "Other rules were released since this was proposed. Try the draft against them first.")
        revision, receipt = self._revision(proposal), self._replays.receipt(proposal.receipt_id)
        if revision is None:
            add("draft_changed", STALE["draft_changed"])
        if receipt is None or receipt.digest != proposal.receipt_digest:
            add("receipt_unreadable", STALE["receipt_unreadable"])
        if revision is None or receipt is None or found and found[-1].code == "receipt_unreadable":
            return found
        for code in self._replays.stale(receipt):
            if code not in {item.code for item in found}:
                add(code, STALE[code])
        found += self._coverage_problems(receipt)
        if revision.content.base_name != WINDOWS_SAFETY_CONFIG:
            add("not_the_running_configuration", f"Cameras run {WINDOWS_SAFETY_CONFIG}. This draft started from "
                f"{revision.content.base_name}.")
            return found
        _, summary = self._drafts.check(revision.draft_id, revision.revision)
        if summary.state != "ready":
            reasons = " ".join(item.text for item in as_problems(summary) if item.rule is None or any(
                state.rule is item.rule and state.state == "blocked" for state in summary.rules))
            add("not_possible_now", f"The engine cannot run these rules now. {reasons}".strip())
            return found
        for text in mandatory_problems(self._installed(proposal.camera_id).config.events, revision.content.events):
            add("mandatory", text)
        if not found and (problem := self._problem_now(self._entry(
            proposal, revision, None, (active.version if active else 0) + 1, "check"))):
            add("cannot_be_used", problem)
        return found

    def _installed(self, camera_id: str) -> LoadedConfig:
        """Return the installed configuration as a camera would get it before any release."""
        profile = self._drafts.catalog.profile(WINDOWS_SAFETY_CONFIG)
        config = profile.config.model_copy(deep=True)
        config.camera.id, config.camera.resolution, config.context = camera_id, None, ContextConfig()
        return with_config(profile, config, zones=None, zones_path=None, workstations=(), workstation_paths=())

    @staticmethod
    def _coverage_problems(receipt: Receipt) -> list[ReleaseProblem]:
        found, part = [], receipt.result.coverage
        seconds = part.end_s - part.start_s
        if seconds < MIN_SECONDS:
            found.append(ReleaseProblem(
                "too_short", f"The replay covers {seconds:.0f} seconds. A release needs at least {MIN_SECONDS:.0f}."))
        if part.pictures_with_people < MIN_PICTURES_WITH_PEOPLE:
            found.append(ReleaseProblem(
                "too_few_people", f"People were seen in {part.pictures_with_people} pictures of the replay. A release needs "
                f"{MIN_PICTURES_WITH_PEOPLE}, or it proves nothing."))
        lost = sum(gap.end_s - gap.start_s for gap in part.gaps) / max(seconds, 1e-6) + part.failed_pictures / max(part.pictures, 1)
        if lost > MAX_LOST_SHARE:
            found.append(ReleaseProblem("too_many_breaks", f"{lost:.0%} of the replay had no usable pictures."))
        for code in _REFUSED_LIMITATIONS:
            if code in receipt.result.limitations:
                found.append(ReleaseProblem(code, LIMITATIONS[code]))
        return found

    # ---------- Ask and decide ----------

    def propose(self, draft_id: str, number: int, receipt_id: str, *, note: str = "") -> Proposal:
        """Ask for the release of an own draft version. Nothing changes by asking."""
        self._context.require(Permission.RULES_DRAFT)
        revision, receipt = self._drafts.load(draft_id, number), self._replays.receipt(receipt_id)
        if revision is None or receipt is None:
            raise ReleaseRefused([ReleaseProblem("no_draft", "There is no such draft or result.")])
        if not self._drafts.owns(revision):
            raise AuthorizationError(Permission.RULES_DRAFT, "only its owner can propose this draft")
        if receipt.draft != revision.reference:
            raise ReleaseRefused([ReleaseProblem("other_receipt", "This result belongs to another draft version.")])
        active = self._log.active(revision.content.camera_id)
        proposal = Proposal(
            proposal_id=uuid4().hex, camera_id=revision.content.camera_id, draft=revision.reference,
            draft_digest=revision.digest, receipt_id=receipt_id, receipt_digest=receipt.digest,
            based_on=active.version if active else 0, by_id=self._context.user_id or self._context.actor_label,
            by=self._context.actor_label, at=utcnow(), note=note.strip()[:500])
        if problems := self._problems(proposal):
            raise ReleaseRefused(problems)
        write_once(self._folder / proposal.proposal_id / "proposal.json", proposal.model_dump(mode="json"))
        return proposal

    def _open(self, proposal_id: str) -> Proposal:
        proposal = self._proposal(proposal_id)
        self._may_publish(proposal.camera_id)
        if (self._folder / proposal_id / "refused.json").exists():
            raise ReleaseRefused([ReleaseProblem("refused", "This proposal was refused.")])
        return proposal

    def _decide(self, proposal: Proposal, kind: Literal["approved", "refused"], reason: str) -> Decision:
        decision = Decision(
            proposal_id=proposal.proposal_id, kind=kind, by=self._context.actor_label, at=utcnow(), reason=reason)
        try:
            write_once(self._folder / proposal.proposal_id / f"{kind}.json", decision.model_dump(mode="json"))
        except FileExistsError:
            raise ReleaseConflict("Somebody already decided about this proposal.") from None
        return decision

    def approve(self, proposal_id: str, reason: str) -> Decision:
        """Approve a proposal that could be released now. This does not release it."""
        proposal, reason = self._open(proposal_id), self._reason(reason)
        if self._published(proposal):
            raise ReleaseConflict("This was already released.")
        if problems := self._problems(proposal):
            raise ReleaseRefused(problems)
        return self._decide(proposal, "approved", reason)

    def refuse(self, proposal_id: str, reason: str) -> Decision:
        """Refuse a proposal, also after an approval. It can never be released then."""
        proposal, reason = self._open(proposal_id), self._reason(reason)
        if self._published(proposal):
            raise ReleaseConflict("This was already released. Go back to an earlier release instead.")
        return self._decide(proposal, "refused", reason)

    # ---------- Release and go back ----------

    def _entry(
        self, proposal: Proposal, revision: Revision, approval: Decision | None, version: int, reason: str,
    ) -> Entry:
        content, active = revision.content, self._log.active(proposal.camera_id)
        facts = self._drafts.camera_facts(proposal.camera_id)
        assert facts.width is not None and facts.height is not None
        return Entry(
            camera_id=proposal.camera_id, version=version, action="published", rules=ReleasedRules(
                camera_id=proposal.camera_id, base_name=content.base_name, width=facts.width, height=facts.height,
                events=content.events.model_dump(mode="json"), zones=content.zones, workstations=content.workstations,
                telemetry=content.telemetry),
            previous=active.version if active else None, previous_digest=active.digest if active else None,
            proposal_id=proposal.proposal_id, draft=proposal.draft, receipt_id=proposal.receipt_id, author=proposal.by,
            approved_by=approval.by if approval else None, approved_at=approval.at if approval else None,
            by=self._context.actor_label, at=utcnow(), reason=reason, scene=self._scene(proposal, revision))

    def _scene(self, proposal: Proposal, revision: Revision) -> Scene | None:
        """Return what the rules were tried with, not what the camera sees now. So a later look can notice the difference."""
        receipt = self._replays.receipt(proposal.receipt_id)
        return None if receipt is None else receipt.scene or self._replays.scene(revision.content, receipt.created_at)

    def publish(self, proposal_id: str, expected: int, reason: str) -> Entry:
        """Make an approved proposal the active release of its camera.

        ``expected`` is the active version the person saw, 0 for none. Doing it twice releases it once.
        """
        proposal, reason = self._open(proposal_id), self._reason(reason)
        if (done := self._published(proposal)) is not None:
            return done
        approval = self._read(proposal_id, "approved.json", Decision)
        if approval is None or approval.kind != "approved":
            raise ReleaseRefused([ReleaseProblem("not_approved", "This proposal is not approved.")])
        active = self._log.active(proposal.camera_id)
        if (active.version if active else 0) != expected:
            raise ReleaseConflict("Other rules were released in the meantime. Look at them first.")
        if problems := self._problems(proposal):
            raise ReleaseRefused(problems)
        revision = self._revision(proposal)
        assert revision is not None
        entry = self._entry(proposal, revision, approval, expected + 1, reason)
        self._log.add(entry)
        return entry

    def roll_back(self, camera_id: str, version: int, expected: int, reason: str) -> Entry:
        """Make the rules of an earlier release active again, as a new release. Version 0 is the installed configuration."""
        self._may_publish(camera_id)
        reason, history = self._reason(reason), self._log.history(camera_id)
        active = history[-1] if history else None
        if active is None or active.version != expected:
            raise ReleaseConflict("Other rules were released in the meantime. Look at them first.")
        source = next((item for item in history if item.version == version), None)
        if version and (source is None or source.rules is None):
            raise ReleaseRefused([ReleaseProblem("no_release", "There are no rules in this release.")])
        rules = source.rules if source else None
        if rules == active.rules:
            raise ReleaseRefused([ReleaseProblem("already_active", "These rules are already active.")])
        entry = Entry(
            camera_id=camera_id, version=expected + 1, action="rolled_back" if rules else "installed_rules", rules=rules,
            restores=version or None, previous=active.version, previous_digest=active.digest, by=self._context.actor_label,
            at=utcnow(), reason=reason, draft=source.draft if source else None, author=source.author if source else None,
            scene=self._scene_of(source, history) if source else None)
        if rules is not None and (problem := self._problem_now(entry)):
            raise ReleaseRefused([ReleaseProblem("cannot_be_used", problem)])
        self._log.add(entry)
        return entry

    def _scene_of(self, entry: Entry, history: list[Entry]) -> Scene | None:
        try:
            return scene_of(entry, history, self._settings)
        except ValueError:
            # The check that follows says so.
            return None

    def why_unused(self, camera_id: str) -> str | None:
        """Say why the next start would not use the active release, although releases are switched on."""
        entry = self.active(camera_id)
        return None if entry is None or entry.rules is None else self._problem_now(entry)

    def _problem_now(self, entry: Entry) -> str | None:
        """Check a release against the camera, the installed configuration, and the model files of today."""
        if problem := scene_problem(entry, self._log.history(entry.camera_id), self._settings, self._drafts.catalog.folder):
            return problem
        facts = self._drafts.camera_facts(entry.camera_id)
        if not facts.width or not facts.height:
            return "No finished recording says how large the pictures of this camera are."
        size = facts.width, facts.height
        applied = apply_release(self._installed(entry.camera_id), entry, size)
        if applied.problem:
            return applied.problem
        config = applied.loaded.config
        models = self._drafts.models_for(config)
        if missing := [item.name for item in models if not item.found]:
            return f"Model files are not on this computer: {', '.join(missing)}."
        scope = resolve_run_scope(applied.loaded, size, TimestampSource.CLI, capabilities_of(config, models))
        return f"The engine cannot run these rules now: {'; '.join(scope.blocked_details)}." if scope.blocked else None


def authorized_rule_releases(
    context: AuthContext, repository: Repository, *, drafts: RuleDrafts | None = None, replays: RuleReplays | None = None,
    settings: Settings | None = None,
) -> RuleReleases:
    """Return the releases for one account. Call it for every action with a freshly checked account."""
    resolved = settings or get_settings()
    if resolved.is_public_demo:
        raise AuthorizationError(Permission.RULES_PUBLISH, "the public demo has no rule releases")
    context.require(Permission.ZONES_READ)
    context.require(Permission.RUNS_READ)
    mine = drafts or authorized_rule_drafts(context, repository)
    return RuleReleases(
        context, repository.scoped_to(context.camera_scope), mine,
        replays or authorized_rule_replays(context, repository, drafts=mine), release_folder(resolved), resolved)


def release_of_run(run: StoredRun) -> dict[str, Any] | None:
    """Return which release a recording was made with: camera, version, and fingerprint. ``None`` means installed rules."""
    name = run.manifest.outputs.get("rule_release")
    if name is None:
        return None
    try:
        root = run.output_dir.resolve()
        path = (root / name).resolve()
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_relative_to(root) else None
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---------- Show ----------


def _releases() -> RuleReleases:
    """Check the account again for every action, not only when the page was drawn."""
    return authorized_rule_releases(enforce_dashboard_auth(), load_repository())


def _apply(
    permission: Permission, action: str, target: str, change: Callable[[RuleReleases], Any], done: Callable[[Any], str],
) -> None:
    """Do one step, record it, and show the result after the page is drawn again."""
    auth = enforce_dashboard_auth()
    service = get_dashboard_auth_service() if auth.is_authenticated else None

    def record(outcome: Literal["success", "failure"], **more: object) -> None:
        if service is not None and not service.read_only:
            service.record_audit_event(
                actor=auth, action=action, outcome=outcome, target_type="rule_release", target_id=target, metadata=more,
                fail_closed=False)

    try:
        require_backend_permission(auth, permission)
        result = change(_releases())
    except ReleaseRefused as exc:
        record("failure", reasons=[item.code for item in exc.problems])
        for problem in exc.problems:
            st.error(problem.text)
    except (PermissionError, ValueError, OSError) as exc:
        record("failure", reasons=[type(exc).__name__])
        st.error(f"Not done: {exc}")
    else:
        record("success")
        st.session_state[f"{_KEY}flash"] = done(result)
        st.rerun()


_SETTING = "LUMEN_RULE_RELEASES"
_ACTIONS = {"published": "Released", "rolled_back": "Went back to version {}", "installed_rules": "Went back to the installed rules"}


def _entry_text(entry: Entry | None) -> str:
    if entry is None or entry.rules is None:
        return f"the installed rules of {WINDOWS_SAFETY_CONFIG}"
    return f"release {entry.version}"


def render_propose(revision: Revision, receipt: Receipt | None) -> None:
    """Let the owner of a draft ask for its release."""
    if receipt is None:
        st.caption("Try this version on a recording first. The result is needed to ask for a release.")
        return
    note = st.text_input("Why should it be released?", key=f"{_KEY}note_{receipt.receipt_id}", max_chars=500)
    if st.button("Ask for release", key=f"{_KEY}ask", icon=":material/outgoing_mail:"):
        _apply(Permission.RULES_DRAFT, "rule_release.proposed", revision.reference, lambda mine: mine.propose(
            revision.draft_id, revision.revision, receipt.receipt_id, note=note),
            lambda _: "An administrator can decide now. Nothing that runs was changed.")


def _render_proposal(view: ProposalView, expected: int, *, decide: bool) -> None:
    from lumen.dashboard.app_pages.rule_builder import difference_rows

    proposal = view.proposal
    words = {"waiting": "Waiting", "approved": "Approved, not released", "refused": "Refused", "published": "Released"}
    with st.expander(f"{words[view.state]} · {proposal.at:%Y-%m-%d %H:%M} UTC · {own(proposal.by)}",
                     expanded=view.state in {"waiting", "approved"}):
        if proposal.note:
            st.text(proposal.note)
        for item in view.lost:
            st.warning(item)
        if view.changes:
            data_table(pd.DataFrame(difference_rows(view.changes)), key=f"{_KEY}changes_{proposal.proposal_id}", wrap=True,
                       alt="What the release would change")
        if view.zones:
            st.caption(f"Zones: {', '.join(view.zones)}.")
        if view.receipt is not None:
            result = view.receipt.result
            st.caption(" ".join([
                t(f"Tried on {own(view.receipt.run_id)}: {result.coverage.end_s - result.coverage.start_s:.0f} seconds, people in "
                  f"{result.coverage.pictures_with_people:,} pictures."),
                *(t(f"{t(RULE_NAMES[item.rule])}: {'–' if item.baseline is None else item.baseline} before, "
                    f"{'–' if item.proposed is None else item.proposed} after.") for item in result.rules if item.state == "compared")]))
            for code in result.limitations:
                st.caption(LIMITATIONS[code])
        for problem in view.problems:
            st.error(problem.text)
        for decision in (view.approval, view.refusal):
            if decision is not None:
                st.caption(f"{decision.kind.capitalize()} by {decision.by}, {decision.at:%Y-%m-%d %H:%M} UTC: {decision.reason}")
        if not decide or view.state in {"refused", "published"}:
            return
        reason = st.text_input("Reason", key=f"{_KEY}reason_{proposal.proposal_id}", max_chars=500)
        first, second = st.columns(2, gap="medium")
        target = proposal.proposal_id
        with first:
            if view.state == "waiting":
                if st.button("Approve", key=f"{_KEY}approve_{target}", disabled=bool(view.problems)):
                    _apply(Permission.RULES_PUBLISH, "rule_release.approved", target, lambda mine: mine.approve(target, reason),
                           lambda _: "Approved. It is not released yet.")
            elif st.button("Release", type="primary", key=f"{_KEY}publish_{target}", disabled=bool(view.problems)):
                _apply(Permission.RULES_PUBLISH, "rule_release.published", target,
                       lambda mine: mine.publish(target, expected, reason),
                       lambda entry: f"Released as version {entry.version}. It is used from the next start of the camera.")
        with second:
            if st.button("Refuse", key=f"{_KEY}refuse_{target}"):
                _apply(Permission.RULES_PUBLISH, "rule_release.refused", target, lambda mine: mine.refuse(target, reason),
                       lambda _: "Refused.")


def render_releases(camera_id: str) -> None:
    """Show what a camera uses, what is proposed, and the way back."""
    context = enforce_dashboard_auth()
    if flash := st.session_state.pop(f"{_KEY}flash", None):
        st.success(flash)
    releases = _releases()
    with panel(
        "Rules in use", eyebrow="Releases", key="rule_release_panel",
        description=f"What {camera_id} starts with. A release counts from the next start of live detection, never in between.",
    ):
        try:
            history = releases.history(camera_id)
            proposals = releases.proposals(camera_id)
        except ReleaseConflict as problem:
            st.error(f"{problem} The installed rules are used until this is repaired.")
            return
        active = history[-1] if history else None
        st.markdown(f"**Next start:** {_entry_text(active)}")
        if active is not None and active.rules is not None and not get_settings().rule_releases:
            st.warning(f"Releases are switched off on this computer, so the installed rules are used. Set {_SETTING}=true and "
                       "restart Lumen to use them.")
        elif problem := releases.why_unused(camera_id):
            st.warning(f"The next start uses the installed rules instead: {problem}")
        decide = context.can(Permission.RULES_PUBLISH)
        for view in proposals[:10]:
            _render_proposal(view, active.version if active else 0, decide=decide)
        if not proposals:
            st.caption("Nobody asked for a release yet.")
        if not history:
            return
        data_table(pd.DataFrame([{
            "Version": f"{item.version}", "What": _ACTIONS[item.action].format(item.restores),
            "When": f"{item.at:%Y-%m-%d %H:%M} UTC", "By": item.by, "Approved by": item.approved_by or "–",
            "Draft by": item.author or "–", "Reason": item.reason,
        } for item in reversed(history)]), key=f"{_KEY}history", wrap=True, alt="All releases of this camera")
        if not decide or active is None:
            return
        with st.expander("Go back"):
            earlier = [item.version for item in reversed(history[:-1]) if item.rules is not None and item.rules != active.rules]
            options = [*earlier, *([0] if active.rules is not None else [])]
            if not options:
                st.caption("There is nothing else to go back to.")
                return
            chosen = st.selectbox(
                "Use again", options, key=f"{_KEY}back_{active.version}",
                format_func=lambda item: t(f"Release {item}" if item else "The installed rules"))
            reason = st.text_input("Reason", key=f"{_KEY}back_reason_{active.version}", max_chars=500)
            if st.button("Go back", key=f"{_KEY}back", icon=":material/undo:"):
                _apply(Permission.RULES_PUBLISH, "rule_release.rolled_back", camera_id,
                       lambda mine: mine.roll_back(camera_id, chosen, active.version, reason),
                       lambda entry: f"Version {entry.version} is active from the next start of the camera.")


__all__ = [
    "Proposal", "ProposalView", "ReleaseRefused", "RuleReleases", "authorized_rule_releases", "release_of_run",
    "render_propose", "render_releases",
]
