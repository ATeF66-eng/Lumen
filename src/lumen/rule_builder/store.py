"""Keep revisions of drafts as files that are written once and never changed."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from lumen.rule_builder.draft import Revision

logger = logging.getLogger(__name__)
_ID = re.compile(r"[0-9a-f]{32}")


class DraftConflict(ValueError):
    """Somebody else saved in the meantime."""


class DraftStore:
    """The files, without any idea of who may see them."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def _path(self, draft_id: str) -> Path | None:
        return self._folder / draft_id if _ID.fullmatch(draft_id) else None

    def add(self, revision: Revision) -> None:
        """Write a revision. Two people cannot both write the same number."""
        folder = self._path(revision.draft_id)
        assert folder is not None
        if self.discarded(revision.draft_id):
            raise DraftConflict("This draft was discarded.")
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{revision.revision:06d}.json"
        temporary = folder / f"{uuid4().hex}.tmp"
        body = {"digest": revision.digest, "revision": revision.model_dump(mode="json")}
        temporary.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
        try:
            if os.name == "nt":
                # Unlike elsewhere, this never replaces a file here.
                os.rename(temporary, target)
            else:
                os.link(temporary, target)
        except FileExistsError:
            raise DraftConflict("Somebody saved this draft in the meantime. Load it again.") from None
        finally:
            temporary.unlink(missing_ok=True)

    def numbers(self, draft_id: str) -> list[int]:
        folder = self._path(draft_id)
        if folder is None or not folder.is_dir():
            return []
        return sorted(int(path.stem) for path in folder.glob("*.json") if path.stem.isdigit())

    def load(self, draft_id: str, number: int | None = None) -> Revision | None:
        """Read one revision, or the newest. A file that was changed by hand is refused."""
        numbers = self.numbers(draft_id)
        folder = self._path(draft_id)
        if folder is None or not numbers or (number is not None and number not in numbers):
            return None
        path = folder / f"{numbers[-1] if number is None else number:06d}.json"
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
            revision = Revision.model_validate(body["revision"])
        except (OSError, ValueError, KeyError, TypeError, ValidationError):
            logger.warning("a rule draft cannot be read")
            return None
        if revision.digest != body.get("digest") or revision.draft_id != draft_id or path.stem != f"{revision.revision:06d}":
            logger.warning("a rule draft was changed outside Lumen")
            return None
        return revision

    def ids(self) -> list[str]:
        """Name the drafts that were not discarded."""
        if not self._folder.is_dir():
            return []
        return sorted(path.name for path in self._folder.iterdir()
                      if path.is_dir() and _ID.fullmatch(path.name) and not self.discarded(path.name))

    def discarded(self, draft_id: str) -> bool:
        folder = self._path(draft_id)
        return folder is not None and (folder / "discarded").exists()

    def discard(self, draft_id: str, *, by: str, at: datetime) -> None:
        """Hide a draft. Its revisions stay, because other results may point to them."""
        folder = self._path(draft_id)
        if folder is not None and folder.is_dir():
            (folder / "discarded").write_text(json.dumps({"by": by, "at": at.isoformat()}), encoding="utf-8")


def new_id() -> str:
    return uuid4().hex
