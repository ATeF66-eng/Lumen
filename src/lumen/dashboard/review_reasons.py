"""The "what was wrong?" choice shared by the review forms."""

from __future__ import annotations

import streamlit as st

from lumen.dashboard.i18n import words_of
from lumen.schemas import DISMISSAL_REASONS, DismissalReason, Event, ReviewStatus

REASON_LABELS: dict[DismissalReason, str] = {
    DismissalReason.TABLET: "It was a tablet",
    DismissalReason.OTHER_OBJECT: "Another object (tool, paper)",
    DismissalReason.NOTHING_THERE: "Nothing was there",
    DismissalReason.PHONE_NOT_USED: "A real phone, not in use",
    DismissalReason.PHONE_OF_SOMEONE_ELSE: "Somebody else's phone",
    DismissalReason.PPE_WORN: "It was all being worn",
    DismissalReason.PPE_NOT_REQUIRED: "Not required here",
    DismissalReason.PERSON_MISSED: "Person there, not detected",
    DismissalReason.NOT_A_PERSON: "Not a person",
    DismissalReason.RULE_SETTING: "Wrong zone or rule setting",
    DismissalReason.OTHER: "Something else (add a note)",
}
REASON_REQUIRED = "Choose what was wrong before you dismiss this event."


def dismissal_reason_select(event: Event, *, key: str) -> DismissalReason | None:
    """Ask why the event is wrong. The answer decides how it can be used for training."""
    options = DISMISSAL_REASONS[event.event_type]
    current = event.dismissal_reason
    return st.selectbox(
        "If you dismiss it, what was wrong?",
        options,
        index=options.index(current) if current in options else None,
        format_func=words_of(REASON_LABELS),
        placeholder="Choose a reason",
        key=key,
        help="Only used with Dismiss. Without a note, the reason is saved as the note.",
    )


def note_with_reason(note: str, status: ReviewStatus, reason: DismissalReason | None) -> str:
    """Use the chosen reason as the note when a dismissal has no other text."""
    note = note.strip()
    if note or status is not ReviewStatus.DISMISSED or reason in (None, DismissalReason.OTHER):
        return note
    return REASON_LABELS[reason]
