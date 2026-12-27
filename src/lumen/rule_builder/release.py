"""Released rules of a camera: a list that only grows. Its newest entry is what the next run uses.

There is no separate pointer that could disagree with the list. Two people cannot both write the next entry, and a crash
leaves either the old list or the new one.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import ConfigDict, Field, ValidationError

from lumen.camera.scene import SCENE_PROBLEMS, Scene, scene_at, scene_problems
from lumen.config import (
    AppConfig,
    ConfigError,
    EventsConfig,
    LoadedConfig,
    RuleReleaseRef,
    Settings,
    get_settings,
    with_config,
)
from lumen.events.coverage import resolve_run_scope
from lumen.pipeline.preflight import configured_capabilities
from lumen.rule_builder.draft import RULE_NAMES
from lumen.schemas import (
    EventType,
    LumenModel,
    MachineTelemetryFile,
    TimestampSource,
    WorkstationProfile,
    ZonesFile,
)

logger = logging.getLogger(__name__)

#: A rule the installation demands may be tuned, but not until it practically never speaks.
_MANDATORY_LIMITS = {
    "persistence_s": 60.0, "threshold_s": 900.0, "cooldown_s": 900.0, "min_confidence": 0.9, "min_wrist_visibility": 0.9,
    "debounce_frames": 900,
}


class ReleaseConflict(ValueError):
    """Somebody else released or decided in the meantime."""


class _ReleaseModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ReleasedRules(_ReleaseModel):
    """Exactly what was approved: rules with the zones, workstations, and machine states they were checked with."""

    camera_id: str
    base_name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    events: dict[str, Any]
    zones: ZonesFile | None = None
    workstations: tuple[WorkstationProfile, ...] = ()
    telemetry: MachineTelemetryFile | None = None

    @property
    def digest(self) -> str:
        text = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Entry(_ReleaseModel):
    """One release. ``rules`` is ``None`` when the camera went back to the installed configuration."""

    schema_version: Literal["1.0"] = "1.0"
    camera_id: str
    version: int = Field(ge=1)
    action: Literal["published", "rolled_back", "installed_rules"]
    rules: ReleasedRules | None
    #: The version whose rules these are, for a rollback.
    restores: int | None = None
    previous: int | None = None
    previous_digest: str | None = None
    proposal_id: str | None = None
    draft: str | None = None
    receipt_id: str | None = None
    author: str | None = None
    approved_by: str | None = None
    approved_at: datetime | None = None
    by: str
    at: datetime
    reason: str = Field(min_length=1, max_length=500)
    #: The position of the camera and the zones the rules were tried with. Older entries do not name them.
    scene: Scene | None = None

    @property
    def digest(self) -> str:
        # Without a scene the fingerprint is the one older versions of Lumen wrote.
        return hashlib.sha256(self.stored_json.encode("utf-8")).hexdigest()

    @property
    def stored_json(self) -> str:
        return self.model_dump_json(exclude=None if self.scene else {"scene"})

    @property
    def reference(self) -> RuleReleaseRef | None:
        return None if self.rules is None else RuleReleaseRef(
            camera_id=self.camera_id, version=self.version, digest=self.digest)


def write_once(target: Path, body: dict[str, Any]) -> None:
    """Write a file that must not exist yet, completely or not at all."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f"{uuid4().hex}.tmp"
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(body, ensure_ascii=False, indent=1))
            handle.flush()
            # After a power cut the file must be complete before its name exists.
            os.fsync(handle.fileno())
        if os.name == "nt":
            os.rename(temporary, target)
        else:
            os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


class ReleaseLog:
    """The entries of all cameras, without any idea of who may see or write them."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def _camera(self, camera_id: str) -> Path:
        # A camera name can hold characters a folder cannot.
        return self._folder / hashlib.sha256(camera_id.encode("utf-8")).hexdigest()[:32]

    def add(self, entry: Entry) -> None:
        """Append an entry. Only one of several writers of the same version succeeds."""
        history = self.history(entry.camera_id)
        newest = history[-1] if history else None
        if entry.version != (newest.version if newest else 0) + 1 or entry.previous_digest != (newest.digest if newest else None):
            raise ReleaseConflict("Other rules were released in the meantime. Look at them first.")
        try:
            write_once(self._camera(entry.camera_id) / f"{entry.version:06d}.json",
                       {"digest": entry.digest, "entry": json.loads(entry.stored_json)})
        except FileExistsError:
            raise ReleaseConflict("Other rules were released in the meantime. Look at them first.") from None

    def history(self, camera_id: str) -> list[Entry]:
        """Return all entries, oldest first. A damaged or missing one raises, because then nobody knows what is active."""
        folder = self._camera(camera_id)
        found: list[Entry] = []
        for path in sorted(folder.glob("[0-9]*.json")) if folder.is_dir() else ():
            try:
                body = json.loads(path.read_text(encoding="utf-8"))
                entry = Entry.model_validate(body["entry"])
            except (OSError, ValueError, KeyError, TypeError, ValidationError):
                raise ReleaseConflict(f"Release {path.stem.lstrip('0')} of {camera_id} cannot be read.") from None
            if entry.digest != body.get("digest") or entry.camera_id != camera_id or entry.version != len(found) + 1 or (
                path.stem != f"{entry.version:06d}") or (
                entry.previous_digest != (found[-1].digest if found else None)
            ):
                raise ReleaseConflict(f"The releases of {camera_id} were changed outside Lumen.")
            found.append(entry)
        return found

    def context_files(self, entry: Entry) -> tuple[Path | None, list[Path], Path | None]:
        """Keep the zones, workstations, and machine states of a release as files a run can name.

        The rules carry their own copy, so a missing file changes nothing. It only lets others load the same settings.
        """
        assert entry.rules is not None
        folder = self._camera(entry.camera_id) / f"files-{entry.version:06d}"

        def keep(name: str, value: LumenModel | None) -> Path | None:
            if value is None:
                return None
            path = folder / f"{name}.yaml"
            if not path.exists():
                with contextlib.suppress(FileExistsError):
                    # JSON is also YAML.
                    write_once(path, value.model_dump(mode="json"))
            return path

        stations = [keep(f"workstation-{number}", item) for number, item in enumerate(entry.rules.workstations, 1)]
        return keep("zones", entry.rules.zones), [path for path in stations if path], keep("machine-states", entry.rules.telemetry)

    def active(self, camera_id: str) -> Entry | None:
        """Return the newest entry, or ``None`` when nothing was ever released."""
        history = self.history(camera_id)
        return history[-1] if history else None


# ---------- What a run uses ----------


def mandatory_problems(installed: EventsConfig, released: EventsConfig) -> list[str]:
    """Say where released rules would switch off or silence what the installation demands."""
    found = []
    for rule in installed.required_rules:
        after = getattr(released, rule.value)
        if rule not in released.required_rules or not after.enabled:
            found.append(f"{RULE_NAMES[rule]} must run at this installation.")
            continue
        before = getattr(installed, rule.value)
        for name, limit in _MANDATORY_LIMITS.items():
            value = getattr(after, name, None)
            if value is not None and value > limit and value > getattr(before, name):
                found.append(f"{RULE_NAMES[rule]} must run at this installation, and {name.replace('_', ' ')} of {value:g} "
                             f"would silence it (at most {limit:g}).")
    return found


@dataclass(frozen=True)
class Applied:
    """The settings of one run, and why released rules are not among them, if so."""

    loaded: LoadedConfig
    entry: Entry | None = None
    problem: str | None = None


def apply_release(
    installed: LoadedConfig, entry: Entry, size: tuple[int, int],
    files: tuple[Path | None, list[Path], Path | None] = (None, [], None),
) -> Applied:
    """Put released rules into the installed configuration of a camera.

    Models, speed, evidence, and everything else stay the installed ones. If the rules cannot run here, the installed
    configuration is used unchanged, with a reason. Monitoring never stops because of a release.
    """
    rules = entry.rules
    if rules is None:
        return Applied(installed)
    if rules.camera_id != installed.config.camera.id:
        return Applied(installed, problem="The released rules belong to another camera.")
    if (rules.width, rules.height) != size:
        return Applied(installed, problem=(
            f"The released rules were approved for pictures of {rules.width}x{rules.height}, but the camera sends "
            f"{size[0]}x{size[1]}."))
    try:
        events = EventsConfig.model_validate(rules.events)
        if problems := mandatory_problems(installed.config.events, events):
            return Applied(installed, problem=" ".join(problems))
        config = installed.config.model_copy(deep=True)
        config.events = events
        config.context.zones_file, config.context.workstation_files, config.context.machine_telemetry_file = files
        config = AppConfig.model_validate(config.model_dump(mode="json"))
        loaded = with_config(
            replace(installed, machine_telemetry=rules.telemetry, machine_telemetry_path=files[2]), config,
            comment=f"Released rules {entry.version} ({entry.digest[:12]})", zones=rules.zones, zones_path=files[0],
            workstations=rules.workstations, workstation_paths=tuple(files[1]))
    except (ConfigError, ValidationError):
        return Applied(installed, problem="The released rules do not fit this version of Lumen or its configuration.")
    # They were approved as a whole and are no override of the installed ones.
    loaded = replace(loaded, declared_rule_scope=None, rule_release=entry.reference)
    scope = resolve_run_scope(
        loaded, size, TimestampSource.CLI, configured_capabilities(config, has_phone_override=False, has_ppe_override=False))
    if scope.blocked:
        return Applied(installed, problem=f"The released rules cannot run here: {'; '.join(scope.blocked_details)}.")
    return Applied(loaded, entry)


def scene_of(entry: Entry, history: Sequence[Entry], settings: Settings) -> Scene:
    """Return the scene the rules of a release were tried with.

    An older entry does not name it. Then it is the scene of the moment of its approval, and any zones file of the camera may be
    the one that was used. Raises ``ValueError`` when the approved positions cannot be read.
    """
    source = entry
    while source.scene is None and source.restores is not None and 0 < source.restores < source.version:
        source = history[source.restores - 1]
    if source.scene is not None:
        return source.scene
    return scene_at(settings, entry.camera_id, source.approved_at or source.at, zones=source.rules.zones if source.rules else None)


def scene_problem(entry: Entry, history: Sequence[Entry], settings: Settings, configs: Path) -> str | None:
    """Say why the rules of a release do not belong to what the camera sees now. ``configs`` is the folder of the configuration."""
    if entry.rules is None:
        return None
    try:
        scene = scene_of(entry, history, settings)
    except ValueError as exc:
        logger.warning("%s", exc)
        return SCENE_PROBLEMS["position_unreadable"]
    return " ".join(item.text for item in scene_problems(settings, entry.camera_id, scene, configs)) or None


def release_folder(settings: Settings) -> Path:
    return settings.effective_output_dir.resolve() / "rule-releases"


def rules_for_run(installed: LoadedConfig, size: tuple[int, int], settings: Settings | None = None) -> Applied:
    """Return the settings a run of this camera starts with. Call it once, when the run starts.

    Without ``LUMEN_RULE_RELEASES``, without a release, and in the public demo these are the installed settings, untouched.
    Nothing that is wrong with a release stops a run.
    """
    resolved = settings or get_settings()
    if not resolved.rule_releases or resolved.is_public_demo:
        return Applied(installed)
    log = ReleaseLog(release_folder(resolved))
    try:
        history = log.history(installed.config.camera.id)
        entry = history[-1] if history else None
        if entry is None or entry.rules is None:
            return Applied(installed)
        # What was true when somebody approved or released it is never enough: the camera may have been turned since.
        problem = scene_problem(entry, history, resolved, installed.path.parent)
        found = Applied(installed, problem=problem) if problem else apply_release(installed, entry, size, log.context_files(entry))
    except (ReleaseConflict, OSError) as exc:
        found = Applied(installed, problem=str(exc) or type(exc).__name__)
    if found.problem:
        logger.warning("released rules are not used: %s", found.problem)
    return found


def differences_that_silence(before: EventsConfig, after: EventsConfig) -> list[str]:
    """Name what would not be watched any more, so that nobody approves it by accident."""
    found = []
    for rule in EventType:
        first, second = getattr(before, rule.value), getattr(after, rule.value)
        if first.enabled and not second.enabled:
            found.append(f"{RULE_NAMES[rule]} would be off.")
    dropped: Sequence[str] = [item for item in before.possible_missing_ppe.required_items
                              if item not in after.possible_missing_ppe.required_items]
    if before.possible_missing_ppe.enabled and after.possible_missing_ppe.enabled and dropped:
        found.append(f"Nobody would check for a missing {' or '.join(dropped)} any more.")
    if not before.possible_missing_ppe.zones_only and after.possible_missing_ppe.zones_only:
        found.append("Helmets and vests would be checked only inside zones.")
    return found
