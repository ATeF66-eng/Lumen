"""Bilingual English and Arabic candidate alert templates for Demo Mode (D2/D3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lumen.schemas import Event, EventType

LanguageCode = Literal["en", "ar"]

SEVERITY_BY_EVENT_TYPE: dict[EventType, str] = {
    EventType.RESTRICTED_ZONE_ENTRY: "high",
    EventType.POSSIBLE_PHONE_USE: "medium",
    EventType.POSSIBLE_MISSING_PPE: "medium",
    EventType.UNEXPECTED_ABSENCE: "medium",
    EventType.ZONE_ENTRY: "low",
    EventType.INACTIVITY_CANDIDATE: "low",
}

_EN_CANDIDATE_DISCLAIMER = "Candidate for review — operator verification required."
_AR_CANDIDATE_DISCLAIMER = "تنبيه مرشح للمراجعة البشرية — يتطلب تحقق المشغّل ولا يُعد حكماً تلقائياً."

_EN_TEMPLATES: dict[EventType, tuple[str, str]] = {
    EventType.RESTRICTED_ZONE_ENTRY: (
        "Restricted zone entry candidate",
        "Temporary track #{track} entered restricted zone '{zone}' in {area} ({camera}).",
    ),
    EventType.POSSIBLE_PHONE_USE: (
        "Possible phone use candidate",
        "Possible handheld phone observed near track #{track} in {area} ({camera}).",
    ),
    EventType.POSSIBLE_MISSING_PPE: (
        "Possible missing PPE candidate",
        "Possible missing PPE ({missing}) for track #{track} in {area} ({camera}).",
    ),
    EventType.UNEXPECTED_ABSENCE: (
        "Unexpected workstation absence candidate",
        "Configured station '{zone}' appears unoccupied during scheduled window in {area} ({camera}).",
    ),
    EventType.ZONE_ENTRY: (
        "Zone entry observation",
        "Temporary track #{track} entered zone '{zone}' in {area} ({camera}).",
    ),
    EventType.INACTIVITY_CANDIDATE: (
        "Stationary inactivity candidate",
        "Low-movement interval observed at '{zone}' during active machine state in {area} ({camera}).",
    ),
}

_AR_TEMPLATES: dict[EventType, tuple[str, str]] = {
    EventType.RESTRICTED_ZONE_ENTRY: (
        "تنبيه دخول منطقة محظورة — مرشح للمراجعة البشرية",
        "تم رصد المسار المؤقت #{track} داخل المنطقة المحظورة '{zone}' في {area} ({camera}).",
    ),
    EventType.POSSIBLE_PHONE_USE: (
        "احتمال استخدام هاتف — مرشح للمراجعة البشرية",
        "تم رصد مؤشر لاحتمال وجود هاتف قرب المسار #{track} في {area} ({camera}).",
    ),
    EventType.POSSIBLE_MISSING_PPE: (
        "احتمال نقص معدات الوقاية — مرشح للمراجعة البشرية",
        "تم رصد مؤشر لنقص معدات الوقاية ({missing}) للمسار #{track} في {area} ({camera}).",
    ),
    EventType.UNEXPECTED_ABSENCE: (
        "غياب غير متوقع عن المحطة — مرشح للمراجعة البشرية",
        "تبدو المحطة '{zone}' شاغرة خلال وقت العمل المجدول في {area} ({camera}).",
    ),
    EventType.ZONE_ENTRY: (
        "ملاحظة دخول منطقة — مرشح للمراجعة البشرية",
        "دخل المسار المؤقت #{track} إلى المنطقة '{zone}' في {area} ({camera}).",
    ),
    EventType.INACTIVITY_CANDIDATE: (
        "فترة سكون مرشحة للمراجعة — مرشح للمراجعة البشرية",
        "لوحظت فترة قلة حركة عند '{zone}' أثناء تشغيل الماكينة في {area} ({camera}).",
    ),
}


@dataclass(frozen=True)
class RenderedAlertMessage:
    """Formatted bilingual alert message guaranteed to frame events as review candidates."""

    event_id: str
    camera_id: str
    display_name: str
    area: str
    event_type: EventType
    severity: str
    language: LanguageCode
    title: str
    body: str
    disclaimer: str
    timestamp_label: str
    rtl: bool


def severity_for_event(event_type: EventType) -> str:
    """Return display severity (``high``, ``medium``, or ``low``) for ``event_type``."""
    return SEVERITY_BY_EVENT_TYPE.get(event_type, "low")


def _missing_items_label(event: Event) -> str:
    items = event.params.get("missing_items")
    if isinstance(items, list) and items:
        return ", ".join(str(item) for item in items)
    return "helmet/vest"


def _event_timestamp_text(event: Event) -> str:
    if event.start_timestamp is not None:
        return event.start_timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")
    return f"video +{event.start_video_time_s:.1f}s"


def format_alert_message(
    event: Event,
    *,
    display_name: str,
    area: str,
    language: LanguageCode = "en",
) -> RenderedAlertMessage:
    """Format an :class:`Event` into an English or Arabic candidate notification message."""
    templates = _AR_TEMPLATES if language == "ar" else _EN_TEMPLATES
    disclaimer = _AR_CANDIDATE_DISCLAIMER if language == "ar" else _EN_CANDIDATE_DISCLAIMER
    title_tmpl, body_tmpl = templates[event.event_type]

    track_str = str(event.track_id) if event.track_id is not None else "n/a"
    zone_str = event.zone_id or "area"
    context = {
        "track": track_str,
        "zone": zone_str,
        "area": area,
        "camera": display_name,
        "missing": _missing_items_label(event),
    }
    return RenderedAlertMessage(
        event_id=event.event_id,
        camera_id=event.camera_id,
        display_name=display_name,
        area=area,
        event_type=event.event_type,
        severity=severity_for_event(event.event_type),
        language=language,
        title=title_tmpl.format(**context),
        body=body_tmpl.format(**context),
        disclaimer=disclaimer,
        timestamp_label=_event_timestamp_text(event),
        rtl=language == "ar",
    )
