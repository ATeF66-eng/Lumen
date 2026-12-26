"""A draft of rule settings: a complete copy of a configuration in which only rule fields were changed.

Everything outside the form stays exactly as it was in the starting configuration. The zones, workstations, and machine
states a draft was made for are copied into it, so a saved revision always means the same.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from annotated_types import Ge, Gt, Le, Lt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from lumen.config import AppConfig, EventsConfig, LoadedConfig, with_config
from lumen.schemas import (
    EventType,
    LumenModel,
    MachineTelemetryFile,
    WorkstationProfile,
    ZonesFile,
)

DRAFT_SCHEMA_VERSION = "1.0"
#: No rule waits longer than a day. Longer times are typing mistakes.
MAX_SECONDS = 86_400.0
MAX_FRAMES = 100_000

Unit = Literal["seconds", "frames", "share", "items", "yes_no", "speed"]


@dataclass(frozen=True)
class FormField:
    """How one setting is shown. Its type and limits come from the configuration itself."""

    label: str
    unit: Unit
    help: str


_SEEN = "How long it must be seen without a longer break before an observation begins."
_COOLDOWN = "After an observation ended, the same person or place gives no new one for this long."
_FORGET = "Pictures without it before an open observation ends."
_FIRST = "Pictures in a row before an observation begins."

#: What a person can change, for each rule. Every other field is kept and shown as kept.
FORM: dict[EventType, dict[str, FormField]] = {
    EventType.ZONE_ENTRY: {
        "debounce_frames": FormField("Inside for", "frames", _FIRST),
        "hysteresis_frames": FormField("Ends after being outside for", "frames", _FORGET),
        "cooldown_s": FormField("Pause before the next one", "seconds", _COOLDOWN),
    },
    EventType.RESTRICTED_ZONE_ENTRY: {
        "debounce_frames": FormField("Inside for", "frames", _FIRST),
        "hysteresis_frames": FormField("Ends after being outside for", "frames", _FORGET),
        "cooldown_s": FormField("Pause before the next one", "seconds", _COOLDOWN),
    },
    EventType.POSSIBLE_PHONE_USE: {
        "persistence_s": FormField("Seen for", "seconds", _SEEN),
        "gap_tolerance_s": FormField("Breaks that do not matter, up to", "seconds",
                                     "A hand or a turn often hides a phone for a moment."),
        "min_wrist_visibility": FormField("Wrist visible at least", "share",
                                          "Wrists the pose model is less sure of are not used."),
        "cooldown_s": FormField("Pause before the next one", "seconds", _COOLDOWN),
    },
    EventType.POSSIBLE_MISSING_PPE: {
        "required_items": FormField("Items to check", "items", "Each item is checked for every person."),
        "min_confidence": FormField("Model sure at least", "share", "Weaker helmet and vest boxes are not used."),
        "persistence_s": FormField("Seen for", "seconds", _SEEN),
        "debounce_gap_frames": FormField("Breaks that do not matter, up to", "frames",
                                         "Pictures in between in which the missing item was not seen."),
        "hysteresis_frames": FormField("Ends after not being seen for", "frames", _FORGET),
        "cooldown_s": FormField("Pause before the next one", "seconds", _COOLDOWN),
        "zones_only": FormField("Only inside zones", "yes_no", "Off: everywhere in the picture."),
    },
    EventType.UNEXPECTED_ABSENCE: {
        "threshold_s": FormField("Empty for", "seconds", "Counts only inside the hours of the workstation."),
    },
    EventType.INACTIVITY_CANDIDATE: {
        "threshold_s": FormField("Almost no movement for", "seconds", "The person must stay inside the station."),
        "movement_threshold": FormField("Counts as no movement below", "speed", "Person heights in one second."),
        "require_pose": FormField("Body pose must be visible", "yes_no", "Safer: unclear pictures decide nothing."),
        "cooldown_s": FormField("Pause before the next one", "seconds", _COOLDOWN),
    },
}

RULE_NAMES: dict[EventType, str] = {
    EventType.ZONE_ENTRY: "Zone entry", EventType.RESTRICTED_ZONE_ENTRY: "Restricted zone entry",
    EventType.POSSIBLE_PHONE_USE: "Possible phone use", EventType.POSSIBLE_MISSING_PPE: "Possible missing helmet or vest",
    EventType.UNEXPECTED_ABSENCE: "Unexpected absence", EventType.INACTIVITY_CANDIDATE: "Possible inactivity",
}


@dataclass(frozen=True)
class Problem:
    """Something that stands in the way, and what to do about it."""

    code: str
    text: str
    fix: str = ""
    rule: EventType | None = None


class DraftError(ValueError):
    """The draft cannot be made or saved like this."""

    def __init__(self, problems: Sequence[Problem]) -> None:
        self.problems = tuple(problems)
        super().__init__(" ".join(item.text for item in problems))


class _DraftModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Request(_DraftModel):
    """Something asked of a rule beyond its settings. The engine may not be able to do it."""

    rule: EventType
    #: Exactly these zones. ``None`` leaves it to the rule.
    zone_ids: tuple[str, ...] | None = None
    #: Only while the machine of the workstation runs.
    machine_state: Literal["running"] | None = None


class DraftContent(_DraftModel):
    """Everything a revision means. The configuration is complete, not a list of changes."""

    name: str = Field(min_length=1, max_length=120)
    camera_id: str = Field(min_length=1, max_length=200)
    #: The configuration it started from, by the name in the catalog, and its fingerprint and rules at that time.
    base_name: str
    base_hash: str
    base_events: dict[str, Any]
    base_config: dict[str, Any]
    config: dict[str, Any]
    zones: ZonesFile | None = None
    workstations: tuple[WorkstationProfile, ...] = ()
    telemetry: MachineTelemetryFile | None = None
    requests: tuple[Request, ...] = ()
    note: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _usable(self) -> DraftContent:
        config = AppConfig.model_validate(self.config)
        if config.camera.id != self.camera_id:
            raise ValueError("the configuration belongs to another camera")
        return self

    @property
    def app_config(self) -> AppConfig:
        return AppConfig.model_validate(self.config)

    @property
    def events(self) -> EventsConfig:
        return self.app_config.events

    def loaded(self) -> LoadedConfig:
        """Return it in the form the pipeline uses. No file is read or written."""
        config = self.app_config
        blank = LoadedConfig(
            config=config, path=Path(self.base_name), config_hash="", zones=self.zones, zones_path=config.context.zones_file,
            workstations=self.workstations, workstation_paths=tuple(config.context.workstation_files),
            machine_telemetry=self.telemetry, machine_telemetry_path=config.context.machine_telemetry_file,
        )
        return with_config(blank, config)


class Revision(_DraftModel):
    """One saved version. It is never changed; saving again makes the next one."""

    schema_version: Literal["1.0"] = DRAFT_SCHEMA_VERSION
    draft_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    revision: int = Field(ge=1)
    owner_id: str
    owner_name: str
    saved_at: datetime
    content: DraftContent
    copied_from: str | None = None

    @property
    def digest(self) -> str:
        """Fingerprint of the draft, its number, and everything in it."""
        text = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @property
    def reference(self) -> str:
        return f"{self.draft_id}@{self.revision}"


# ---------- Making and changing ----------


def start(
    loaded: LoadedConfig, base_name: str, *, name: str, camera_id: str, zones: ZonesFile | None, zones_file: Path | None,
    workstations: Sequence[WorkstationProfile] = (), workstation_files: Sequence[Path] = (), note: str = "",
) -> DraftContent:
    """Start a draft from a configuration. Zones of another camera are never carried over."""
    config = loaded.config.model_copy(deep=True)
    if camera_id != config.camera.id:
        config.camera.id = camera_id
        config.camera.resolution = None
        config.context.machine_telemetry_file = None
    same_camera = camera_id == loaded.config.camera.id
    config.context.zones_file = zones_file
    config.context.workstation_files = list(workstation_files)
    return DraftContent(
        name=name.strip(), camera_id=camera_id, base_name=base_name, base_hash=loaded.config_hash,
        base_events=loaded.config.events.model_dump(mode="json"), base_config=loaded.config.model_dump(mode="json"),
        config=config.model_dump(mode="json"), zones=zones, workstations=tuple(workstations),
        telemetry=loaded.machine_telemetry if same_camera else None, note=note.strip(),
    )


def _field_problems(rule: EventType, exc: ValidationError) -> list[Problem]:
    found = []
    for error in exc.errors(include_url=False):
        name = str(error["loc"][0]) if error["loc"] else ""
        label = FORM[rule][name].label if name in FORM[rule] else name or RULE_NAMES[rule]
        found.append(Problem("invalid_value", f"{RULE_NAMES[rule]}, {label}: {error['msg']}.", rule=rule))
    return found


def _too_long(rule: EventType, values: Mapping[str, Any]) -> list[Problem]:
    found = []
    for name, value in values.items():
        unit = FORM[rule][name].unit
        limit = {"seconds": MAX_SECONDS, "frames": MAX_FRAMES, "speed": 100.0}.get(unit)
        if limit is None or isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if not math.isfinite(value) or value > limit:
            found.append(Problem(
                "invalid_value", f"{RULE_NAMES[rule]}, {FORM[rule][name].label}: must be at most {limit:g} {unit}.",
                rule=rule))
    return found


def edit(
    content: DraftContent, changes: Mapping[EventType, Mapping[str, Any]], *, requests: Sequence[Request] | None = None,
    name: str | None = None, note: str | None = None,
) -> DraftContent:
    """Return the content with other rule settings. Only ``enabled`` and the fields of the form can change."""
    events = content.events.model_dump(mode="json")
    problems: list[Problem] = []
    for rule, values in changes.items():
        unknown = set(values) - set(FORM[rule]) - {"enabled"}
        if unknown:
            problems.append(Problem(
                "not_editable", f"{RULE_NAMES[rule]}: {', '.join(sorted(unknown))} cannot be changed here.", rule=rule))
            continue
        too_long = _too_long(rule, {key: value for key, value in values.items() if key != "enabled"})
        if too_long:
            problems += too_long
            continue
        merged = {**events[rule.value], **{key: list(value) if isinstance(value, tuple) else value
                                           for key, value in values.items()}}
        try:
            model = type(getattr(content.events, rule.value))
            events[rule.value] = model.model_validate(merged).model_dump(mode="json")
        except ValidationError as exc:
            problems += _field_problems(rule, exc)
    if problems:
        raise DraftError(problems)
    try:
        checked = EventsConfig.model_validate(events)
        updated = {
            **content.model_dump(mode="json"),
            "config": {**content.config, "events": checked.model_dump(mode="json")},
            "requests": [item.model_dump(mode="json") for item in (content.requests if requests is None else requests)],
        }
        if name is not None:
            updated["name"] = name.strip()
        if note is not None:
            updated["note"] = note.strip()
        return DraftContent.model_validate(updated)
    except ValidationError as exc:
        raise DraftError([
            Problem("invalid_draft", f"{str(error['msg']).removeprefix('Value error, ')}.")
            for error in exc.errors(include_url=False)]) from exc


@dataclass(frozen=True)
class Limits:
    """The smallest and largest value the configuration accepts."""

    low: float | None
    high: float | None
    #: Whether the smallest value itself is refused.
    above: bool = False


def limits_of(rule: EventType, name: str) -> Limits:
    """Read the limits of one field from the configuration, so they are written down only once."""
    model: type[BaseModel] = EventsConfig.model_fields[rule.value].annotation  # type: ignore[assignment]
    low = high = None
    above = False
    for item in model.model_fields[name].metadata:
        if isinstance(item, Ge | Gt):
            low, above = float(item.ge if isinstance(item, Ge) else item.gt), isinstance(item, Gt)
        elif isinstance(item, Le | Lt):
            high = float(item.le if isinstance(item, Le) else item.lt)
    return Limits(low, high, above)


def kept_fields(rule: EventType) -> tuple[str, ...]:
    """Name the settings of a rule that the form does not offer."""
    model: type[BaseModel] = EventsConfig.model_fields[rule.value].annotation  # type: ignore[assignment]
    return tuple(name for name in model.model_fields if name != "enabled" and name not in FORM[rule])


# ---------- What changed ----------


@dataclass(frozen=True)
class Difference:
    """One setting that is not the same."""

    rule: EventType | None
    name: str
    label: str
    before: Any
    after: Any
    unit: str = ""


def event_differences(before: EventsConfig, after: EventsConfig) -> tuple[Difference, ...]:
    """List every rule setting that differs, including those outside the form."""
    found = []
    first, second = before.model_dump(mode="json"), after.model_dump(mode="json")
    if first["required_rules"] != second["required_rules"]:
        found.append(Difference(
            None, "required_rules", "Rules that must run", first["required_rules"], second["required_rules"]))
    for rule in FORM:
        for name, value in second[rule.value].items():
            old = first[rule.value].get(name)
            if old != value:
                field = FORM[rule].get(name)
                label = "On" if name == "enabled" else field.label if field else name.replace("_", " ")
                found.append(Difference(rule, name, label, old, value, field.unit if field else ""))
    return tuple(found)


def compare(before: DraftContent, after: DraftContent) -> tuple[Difference, ...]:
    """List what differs between two drafts."""
    found = list(event_differences(before.events, after.events))

    def places(content: DraftContent) -> list[str]:
        return [f"{zone.name} {[tuple(point) for point in zone.polygon]}" for zone in content.zones.zones] if content.zones else []

    for name, label, old, new in (
        ("camera_id", "Camera", before.camera_id, after.camera_id),
        ("base", "Started from", before.base_name, after.base_name),
        ("zones", "Zones", places(before), places(after)),
        ("workstations", "Workstations", [item.model_dump(mode="json") for item in before.workstations],
         [item.model_dump(mode="json") for item in after.workstations]),
        ("requests", "Special wishes", [item.model_dump(mode="json") for item in before.requests],
         [item.model_dump(mode="json") for item in after.requests]),
    ):
        if old != new:
            found.append(Difference(None, name, label, old, new))
    return tuple(found)
