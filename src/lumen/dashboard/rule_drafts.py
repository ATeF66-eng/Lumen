"""Rule drafts for one signed-in account: which cameras it may use, and which drafts it may change.

Reading needs ``zones:read``. Writing needs ``rules:draft``, and only the owner can change or discard a draft. Nothing
here is read by live detection, by recordings, or by alerts.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.camera.scene import Scene, zones_digest, zones_problem
from lumen.config import (
    AppConfig,
    ConfigError,
    EventsConfig,
    LoadedConfig,
    Settings,
    get_settings,
    load_config,
    render_config_text,
)
from lumen.context.zones import ZoneError, read_zones_file
from lumen.dashboard.pipeline_config import (
    WINDOWS_SAFETY_CONFIG,
    at_source_fps,
    find_local_checkpoint,
    read_replacements,
)
from lumen.eval.review_eligibility import is_demonstration
from lumen.rule_builder.check import CameraFacts, CapabilitySummary, ModelFacts, check
from lumen.rule_builder.draft import (
    Difference,
    DraftContent,
    DraftError,
    Problem,
    Request,
    Revision,
    compare,
    edit,
    event_differences,
    start,
)
from lumen.rule_builder.store import DraftConflict, DraftStore, new_id
from lumen.schemas import (
    TRUSTED_TIMESTAMP_SOURCES,
    EventType,
    RunStatus,
    WorkstationProfile,
    ZonesFile,
    utcnow,
)
from lumen.storage import Repository

logger = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[3]
_RUNS = 1000
#: A draft holds a copy of its machine states. More than this belongs into a file of its own.
_MOST_STATES = 20_000


class Catalog:
    """The configurations, zones, and workstations of this installation, by name. Nothing else can be opened."""

    def __init__(self, configs: Path) -> None:
        self.folder = configs

    def profiles(self) -> dict[str, Path]:
        """Return configurations a camera could run with. Test settings with made-up detections are left out."""
        found = {}
        for path in sorted(self.folder.glob("*.yaml")):
            with suppress(OSError, yaml.YAMLError, AttributeError):
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
                if "camera" in data and "perception" in data and (
                    data["perception"].get("detector", {}).get("backend") != "fake"
                ):
                    found[path.name] = path
        return dict(sorted(found.items(), key=lambda item: (item[0] != WINDOWS_SAFETY_CONFIG, item[0])))

    def profile(self, name: str) -> LoadedConfig:
        path = self.profiles().get(name)
        if path is None:
            raise DraftError([Problem("unknown_configuration", f"There is no configuration named {name}.")])
        try:
            return load_config(path)
        except ConfigError as exc:
            raise DraftError([Problem("bad_configuration", f"This configuration cannot be loaded: {exc}")]) from exc

    def zones(self, camera_id: str) -> dict[str, ZonesFile]:
        """Return the zones files that were drawn for one camera."""
        found = {}
        for path in sorted((self.folder / "zones").glob("*.yaml")):
            with suppress(ZoneError):
                zones = read_zones_file(path)
                if zones.camera_id == camera_id:
                    found[path.name] = zones
        return found

    def workstations(self, camera_id: str) -> dict[str, WorkstationProfile]:
        found = {}
        for path in sorted((self.folder / "workstations").glob("*.yaml")):
            with suppress(OSError, yaml.YAMLError, ValidationError):
                profile = WorkstationProfile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
                if profile.camera_id == camera_id:
                    found[path.name] = profile
        return found

    def zone_cameras(self) -> set[str]:
        found = set()
        for path in (self.folder / "zones").glob("*.yaml"):
            with suppress(ZoneError):
                found.add(read_zones_file(path).camera_id)
        # The example shipped with Lumen is not a place of this site.
        return found - {"demo-cam"}


@lru_cache(maxsize=32)
def _file_facts(path: str, size: int, changed: int) -> tuple[str, tuple[str, ...] | None]:
    """Read the fingerprint and the classes of a model file once. It is loaded on the processor only."""
    sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    try:
        from ultralytics import YOLO

        names = YOLO(path).names
        return sha256, tuple(str(names[index]) for index in sorted(names))
    except Exception as exc:
        logger.warning("a model file did not say its classes: %s", type(exc).__name__)
        return sha256, None


def model_facts(config: AppConfig, roots: tuple[Path, ...]) -> tuple[ModelFacts, ...]:
    """Say which model files a configuration would really use here, and what they can see."""
    perception = config.perception
    steps: tuple[tuple[Literal["person", "pose", "phone", "ppe", "person_check"], Any, bool], ...] = (
        ("person", perception.detector, True), ("pose", perception.pose, perception.pose.enabled),
        ("phone", perception.phone_detection, True), ("ppe", perception.ppe, perception.ppe.enabled),
        ("person_check", perception.person_check, perception.person_check.enabled),
    )
    found = []
    for step, part, used in steps:
        if not used or not part.model or (part.backend or perception.detector.backend) == "fake":
            continue
        model = str(part.model)
        for root in roots:
            other = read_replacements(root).get(model)
            if isinstance(other, str) and (root / other).is_file():
                model = other
                break
        path = find_local_checkpoint(model, roots)
        if path is None:
            found.append(ModelFacts(step=step, name=Path(model).name, found=False))
            continue
        stat = path.stat()
        sha256, classes = _file_facts(str(path), stat.st_size, stat.st_mtime_ns)
        found.append(ModelFacts(step=step, name=path.name, found=True, sha256=sha256, classes=classes))
    return tuple(found)


class RuleDrafts:
    """What one account may do with drafts. Use :func:`authorized_rule_drafts`, and make a new one for every action."""

    def __init__(
        self, context: AuthContext, repository: Repository, folder: Path, catalog: Catalog, roots: tuple[Path, ...],
        models: Callable[[AppConfig, tuple[Path, ...]], tuple[ModelFacts, ...]],
    ) -> None:
        self._context, self._repository, self.catalog = context, repository, catalog
        self._store, self._roots, self._models = DraftStore(folder), roots, models

    # ---------- Who ----------

    @property
    def _me(self) -> str:
        return self._context.user_id or self._context.actor_label

    def _may_write(self, camera_id: str) -> None:
        self._context.require(Permission.RULES_DRAFT)
        if not self._context.can_access_camera(camera_id):
            raise AuthorizationError(Permission.RULES_DRAFT, "this account may not use this camera")

    def owns(self, revision: Revision) -> bool:
        """Whether this account may change a draft."""
        return revision.owner_id == self._me and self._context.can(Permission.RULES_DRAFT) and (
            self._context.can_access_camera(revision.content.camera_id))

    def _own(self, draft_id: str) -> Revision:
        self._context.require(Permission.RULES_DRAFT)
        revision = self.load(draft_id)
        if revision is None:
            raise DraftError([Problem("no_draft", "There is no such draft.")])
        self._may_write(revision.content.camera_id)
        if revision.owner_id != self._me:
            raise AuthorizationError(Permission.RULES_DRAFT, "only its owner can change this draft; make a copy instead")
        return revision

    # ---------- Read ----------

    def cameras(self) -> list[str]:
        """Return cameras with recordings or zones that this account may see."""
        found = {run.manifest.camera_id for run in self._repository.list_runs(limit=200)} | self.catalog.zone_cameras()
        return sorted(camera for camera in found if self._context.can_access_camera(camera))

    def load(self, draft_id: str, number: int | None = None) -> Revision | None:
        """Return the newest or one exact revision, if this account may see its camera."""
        revision = self._store.load(draft_id, number)
        return revision if revision and self._context.can_access_camera(revision.content.camera_id) else None

    def revisions(self, draft_id: str) -> list[int]:
        return self._store.numbers(draft_id) if self.load(draft_id) else []

    def all(self) -> list[Revision]:
        """Return the newest revision of each draft this account may see, newest first."""
        found = [revision for draft_id in self._store.ids() if (revision := self.load(draft_id)) is not None]
        return sorted(found, key=lambda item: (item.saved_at, item.draft_id), reverse=True)

    # ---------- Write ----------

    def new(
        self, name: str, camera_id: str, base_name: str, *, zones_name: str | None = None,
        workstation_names: Sequence[str] = (), note: str = "",
    ) -> Revision:
        """Create and save a draft from a configuration of the catalog."""
        self._may_write(camera_id)
        loaded = self.catalog.profile(base_name)
        if loaded.machine_telemetry and len(loaded.machine_telemetry.states) > _MOST_STATES:
            raise DraftError([Problem("too_many_states", "This configuration has too many machine states for a draft.")])
        zones, stations = self.catalog.zones(camera_id), self.catalog.workstations(camera_id)
        problems = []
        if zones_name is not None and zones_name not in zones:
            problems.append(Problem("unknown_zones", f"There is no zones file {zones_name} for this camera."))
        for item in workstation_names:
            if item not in stations:
                problems.append(Problem("unknown_workstation", f"There is no workstation file {item} for this camera."))
            elif zones_name is None or zones_name in zones and not set(stations[item].zone_ids) <= {
                zone.id for zone in zones[zones_name].zones
            }:
                problems.append(Problem(
                    "zone_missing", f"Workstation {stations[item].name} needs zones that are not in the zones file.",
                    "Choose the zones file it was made for."))
        if problems:
            raise DraftError(problems)
        try:
            content = start(
                loaded, base_name, name=name, camera_id=camera_id, zones=zones[zones_name] if zones_name else None,
                zones_file=Path("zones") / zones_name if zones_name else None,
                workstations=[stations[item] for item in workstation_names],
                workstation_files=[Path("workstations") / item for item in workstation_names], note=note,
            )
        except ValidationError as exc:
            raise DraftError([Problem("invalid_draft", "Give the draft a name of up to 120 characters.")]) from exc
        return self._add(content)

    def imported(self, name: str, base_name: str) -> Revision:
        """Create a draft that is exactly a configuration of the catalog, with its own camera and zones."""
        loaded = self.catalog.profile(base_name)
        self._may_write(loaded.config.camera.id)
        return self._add(start(
            loaded, base_name, name=name, camera_id=loaded.config.camera.id, zones=loaded.zones,
            zones_file=loaded.config.context.zones_file, workstations=loaded.workstations,
            workstation_files=loaded.config.context.workstation_files))

    def _add(self, content: DraftContent, *, copied_from: str | None = None) -> Revision:
        revision = Revision(
            draft_id=new_id(), revision=1, owner_id=self._me, owner_name=self._context.display_name, saved_at=utcnow(),
            content=content, copied_from=copied_from)
        self._store.add(revision)
        return revision

    def save(
        self, draft_id: str, expected: int, changes: Mapping[EventType, Mapping[str, Any]], *,
        requests: Sequence[Request] | None = None, name: str | None = None, note: str | None = None,
    ) -> Revision:
        """Save the next revision. ``expected`` is the revision the changes were made on."""
        current = self._own(draft_id)
        if current.revision != expected:
            raise DraftConflict("Somebody saved this draft in the meantime. Load it again.")
        content = edit(current.content, changes, requests=requests, name=name, note=note)
        if content == current.content:
            return current
        revision = current.model_copy(update={
            "revision": current.revision + 1, "content": content, "saved_at": utcnow(), "copied_from": None})
        self._store.add(revision)
        return revision

    def duplicate(self, draft_id: str, name: str, number: int | None = None) -> Revision:
        """Copy any draft this account may see into one of its own."""
        self._context.require(Permission.RULES_DRAFT)
        source = self.load(draft_id, number)
        if source is None:
            raise DraftError([Problem("no_draft", "There is no such draft.")])
        self._may_write(source.content.camera_id)
        return self._add(edit(source.content, {}, name=name), copied_from=source.reference)

    def discard(self, draft_id: str) -> None:
        """Remove an own draft from the list. Nothing that points to a revision breaks."""
        self._own(draft_id)
        self._store.discard(draft_id, by=self._context.actor_label, at=utcnow())

    # ---------- Judge ----------

    def camera_facts(self, camera_id: str) -> CameraFacts:
        """Take the size and speed of the pictures from the newest finished recording of a camera."""
        for offset in range(0, _RUNS, 200):
            page = self._repository.list_runs(limit=200, offset=offset)
            for run in page:
                manifest = run.manifest
                if manifest.camera_id == camera_id and manifest.status is RunStatus.COMPLETED and not is_demonstration(run):
                    return CameraFacts(
                        camera_id=camera_id, width=manifest.source_width, height=manifest.source_height,
                        source_fps=manifest.source_fps, clock=manifest.timestamp_source in TRUSTED_TIMESTAMP_SOURCES,
                        live=manifest.video_path.startswith("live://"), run_id=manifest.run_id)
            if len(page) < 200:
                break
        return CameraFacts(camera_id=camera_id)

    def prepared(self, content: DraftContent, facts: CameraFacts) -> LoadedConfig:
        """Return the settings as a run of this camera would use them."""
        loaded = content.loaded()
        # Recorded videos that are slower than the configuration get scaled numbers of pictures.
        if content.base_name == WINDOWS_SAFETY_CONFIG and not facts.live and facts.source_fps:
            return at_source_fps(loaded, facts.source_fps)
        return loaded

    def check(self, draft_id: str, number: int | None = None) -> tuple[Revision, CapabilitySummary]:
        """Resolve one revision against the camera and the model files as they are now."""
        self._context.require(Permission.ZONES_READ)
        revision = self.load(draft_id, number)
        if revision is None:
            raise DraftError([Problem("no_draft", "There is no such draft.")])
        facts = self.camera_facts(revision.content.camera_id)
        loaded = self.prepared(revision.content, facts)
        return revision, check(revision, loaded, facts, self.models_for(loaded.config), utcnow())

    def models_for(self, config: AppConfig) -> tuple[ModelFacts, ...]:
        """Say which model files a configuration would use on this computer."""
        return self._models(config, self._roots)

    def base_changed(self, content: DraftContent) -> bool:
        """Whether the configuration the draft started from is not the same any more."""
        try:
            return self.catalog.profile(content.base_name).config_hash != content.base_hash
        except DraftError:
            return True

    def zones_changed(self, content: DraftContent) -> bool:
        """Whether the saved zones are not the ones the draft was made for any more."""
        scene = Scene(at=utcnow(), zones=zones_digest(content.zones),
                      zones_file=str(content.app_config.context.zones_file or "").replace("\\", "/") or None)
        return zones_problem(content.camera_id, scene, self.catalog.folder) is not None

    @staticmethod
    def compare(before: Revision, after: Revision) -> tuple[Difference, ...]:
        return compare(before.content, after.content)

    @staticmethod
    def changes(revision: Revision) -> tuple[Difference, ...]:
        """List what the draft changes against the rules it started from."""
        return event_differences(EventsConfig.model_validate(revision.content.base_events), revision.content.events)

    @staticmethod
    def yaml_text(revision: Revision) -> str:
        """Return the complete configuration as text, to read or to keep."""
        content = revision.content
        return render_config_text(
            content.app_config, comment=f"Rule draft {revision.reference}. Not in use. Zones and workstations are separate files.")


def authorized_rule_drafts(
    context: AuthContext, repository: Repository, *, settings: Settings | None = None, configs: Path | None = None,
    models: Callable[[AppConfig, tuple[Path, ...]], tuple[ModelFacts, ...]] = model_facts,
) -> RuleDrafts:
    """Return the drafts for one account. Call it for every action with a freshly checked account."""
    resolved = settings or get_settings()
    if resolved.is_public_demo:
        raise AuthorizationError(Permission.RULES_DRAFT, "the public demo has no rule drafts")
    context.require(Permission.ZONES_READ)
    return RuleDrafts(
        context, repository.scoped_to(context.camera_scope), resolved.effective_output_dir.resolve() / "rule-drafts",
        Catalog(configs or _ROOT / "configs"), (resolved.usb_model_root.resolve(), _ROOT), models)


__all__ = ["Catalog", "RuleDrafts", "authorized_rule_drafts", "model_facts"]
