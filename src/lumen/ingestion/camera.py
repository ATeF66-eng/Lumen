"""Camera timestamp provenance.

Wall-clock time is used only when it can be established from an explicit CLI value or container
metadata. Otherwise records keep ``timestamp = null`` and carry a video-relative time instead.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import imageio_ffmpeg

from lumen.schemas import TimestampSource

logger = logging.getLogger(__name__)

_CREATION_TIME_RE = re.compile(r"creation_time\s*:\s*([0-9T:.\-+Z]+)")


@dataclass(frozen=True)
class TimestampAnchor:
    """The wall-clock anchor for a video, if one exists."""

    wall_clock: datetime | None
    source: TimestampSource
    warning: str | None = None


@dataclass(frozen=True)
class TimestampMapper:
    """Map video-relative seconds to wall-clock datetimes when an anchor exists."""

    anchor: TimestampAnchor

    @property
    def source(self) -> TimestampSource:
        """Timestamp source to write on records."""
        return self.anchor.source

    def at(self, video_time_s: float) -> datetime | None:
        """Return the wall-clock time for a video offset, or null if unknown."""
        if self.anchor.wall_clock is None:
            return None
        return self.anchor.wall_clock + timedelta(seconds=video_time_s)


def parse_iso_datetime(value: str) -> datetime:
    """Parse an ISO 8601 datetime that includes a timezone offset or ``Z``.

    Raises:
        ValueError: If the value is not ISO 8601 or has no timezone.
    """
    text = value.strip()
    if not text:
        raise ValueError("start time is empty")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"invalid ISO 8601 datetime: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            "start time must include a timezone offset or Z; refusing to guess a timezone"
        )
    return parsed.astimezone(UTC)


def _find_ffmpeg() -> str | None:
    try:
        bundled = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # pragma: no cover - depends on local ffmpeg installation
        bundled = None
    if bundled and Path(bundled).exists():
        return bundled
    return shutil.which("ffmpeg")


def probe_container_creation_time(
    video_path: Path,
    *,
    ffmpeg_exe: str | None = None,
) -> datetime | None:
    """Read ``creation_time`` from container metadata using ffmpeg.

    Returns ``None`` when ffmpeg is unavailable, the metadata is missing, or the metadata lacks a
    timezone. A naive creation time is never assumed to be UTC.
    """
    executable = ffmpeg_exe or _find_ffmpeg()
    if not executable:
        logger.debug("ffmpeg not available; cannot probe container creation_time")
        return None
    try:
        completed = subprocess.run(
            [executable, "-hide_banner", "-i", str(video_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(
            "container metadata probe failed",
            extra={"context": {"video": str(video_path), "error": str(exc)}},
        )
        return None

    output = f"{completed.stdout}\n{completed.stderr}"
    match = _CREATION_TIME_RE.search(output)
    if match is None:
        return None
    raw = match.group(1)
    try:
        parsed = parse_iso_datetime(raw)
    except ValueError:
        logger.warning(
            "container creation_time has no usable timezone; ignoring it",
            extra={"context": {"video": str(video_path), "creation_time": raw}},
        )
        return None
    return parsed


def resolve_timestamp_anchor(
    cli_start_time: str | None,
    video_path: Path,
    *,
    container_creation_time: datetime | None = None,
    probe_container: bool = True,
) -> TimestampAnchor:
    """Resolve the approved timestamp order: CLI, container metadata, video-relative.

    Args:
        cli_start_time: Optional ISO 8601 value with a timezone.
        video_path: Source video used for container metadata probing.
        container_creation_time: Pre-probed value, mainly for tests.
        probe_container: Set false to skip ffmpeg probing in tests or offline environments.

    Returns:
        A :class:`TimestampAnchor` describing the wall-clock anchor and its provenance.
    """
    if cli_start_time is not None:
        return TimestampAnchor(
            wall_clock=parse_iso_datetime(cli_start_time),
            source=TimestampSource.CLI,
        )

    if container_creation_time is not None:
        if container_creation_time.tzinfo is None or container_creation_time.utcoffset() is None:
            logger.warning(
                "ignoring naive container creation_time; refusing to guess a timezone",
                extra={"context": {"video": str(video_path)}},
            )
        else:
            return TimestampAnchor(
                wall_clock=container_creation_time.astimezone(UTC),
                source=TimestampSource.CONTAINER_METADATA,
            )
    elif probe_container:
        probed = probe_container_creation_time(video_path)
        if probed is not None:
            return TimestampAnchor(
                wall_clock=probed,
                source=TimestampSource.CONTAINER_METADATA,
            )

    warning = (
        "no wall-clock timestamp is available; records use timestamp=null and "
        "video-relative time, and wall-clock-dependent rules will not run"
    )
    logger.warning(warning, extra={"context": {"video": str(video_path)}})
    return TimestampAnchor(
        wall_clock=None,
        source=TimestampSource.VIDEO_RELATIVE,
        warning=warning,
    )
