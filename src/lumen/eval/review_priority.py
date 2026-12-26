"""Choose which waiting observations teach the models most, and say why.

Pure functions over stored observations and reviews. The order depends only on the data and the seed. It never
looks at who a person is, never changes an observation, and replaces no queue. Evidence that is missing stays
unknown and gives no points.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from lumen.schemas import DismissalReason, Event, EventType, ReviewStatus

LIST_SIZE = 20
#: Part of the list that is drawn by chance.
RANDOM_SHARE = 0.2
#: At most this many of one kind on one camera, and of one recording.
MAX_ALIKE = 4
MAX_PER_RUN = 6
_GAP_S = 30.0
_SAME_PLACE_GAP_S = 5.0
_MIN_DECIDED = 5
_MIN_WRONG_SHARE = 0.4
_MIN_FOR_LOWEST = 8
_CLOSE = 0.15
_SMALL_PHONE_PX = 24
_SMALL_PERSON_SHARE = 0.15
_RECENT = timedelta(minutes=10)

#: What each finding is worth. A person sets these, nothing is learned.
POINTS = {
    "models_disagree": 3.0, "often_wrong": 2.0, "close_call": 2.0, "barely_confirmed": 1.0, "new_here": 1.0,
    "conditions_changed": 1.0, "hard_to_see": 1.0,
}
#: How much a finding of one kind still counts after others like it were chosen.
_REPEAT_COST = {"camera": 0.5, "kind": 0.5, "hour": 0.25, "condition": 0.25}


@dataclass(frozen=True)
class Reason:
    """One finding, in words a reviewer understands."""

    code: str
    text: str


@dataclass(frozen=True)
class Condition:
    """A change that camera health noticed, such as darkness or a moved camera."""

    camera_id: str
    at: datetime
    subject: str


@dataclass(frozen=True)
class ReviewItem:
    """One incident that waits for a decision. ``event`` stands for all its records."""

    event: Event
    records: int
    reasons: tuple[Reason, ...]
    points: float
    #: Drawn by chance, without looking at the reasons.
    random: bool
    #: Findings that could not be checked.
    unknown: tuple[str, ...]


@dataclass(frozen=True)
class ReviewList:
    """The chosen items, and what the choice did to the mix."""

    items: tuple[ReviewItem, ...]
    waiting: int
    #: Incidents that were not offered, by reason.
    left_out: Mapping[str, int]
    #: Share of every kind and camera among all waiting incidents, the chosen ones, and the random ones.
    mix: tuple[tuple[str, str, float, float, float | None], ...]


@dataclass(frozen=True)
class Knowledge:
    """What is known besides the waiting observations. Everything is optional."""

    decided: Sequence[Event] = ()
    #: Picture height of a run, to judge how small a person is.
    heights: Mapping[str, int] = field(default_factory=dict)
    #: ``None`` when camera health cannot be read.
    conditions: Sequence[Condition] | None = None
    #: When health really watched a camera: camera, start, end. Outside of it nothing is known.
    watched: Sequence[tuple[str, datetime, datetime]] = ()
    #: Events on which two compared models gave different answers. ``None`` when no comparison can be read.
    disagreed: frozenset[str] | None = None


def _draw(seed: int, event_id: str) -> str:
    return hashlib.sha256(f"{seed}|{event_id}".encode()).hexdigest()


def _overlap(first: Sequence[float], second: Sequence[float]) -> float:
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    areas = sum((box[2] - box[0]) * (box[3] - box[1]) for box in (first, second))
    return shared / (areas - shared)


def _same_incident(first: Event, second: Event) -> bool:
    """Say whether two records show the same thing. ``second`` starts later."""
    gap = second.start_video_time_s - first.end_video_time_s
    if (first.zone_id, first.workstation_id) != (second.zone_id, second.workstation_id) or gap > _GAP_S:
        return False
    if first.track_id == second.track_id:
        return True
    # A lost track gets a new number while the person stands still.
    boxes = first.evidence.bbox, second.evidence.bbox
    return gap <= _SAME_PLACE_GAP_S and None not in boxes and _overlap(*boxes) >= 0.3


def incidents(events: Iterable[Event]) -> list[list[Event]]:
    """Join records of one incident: the same run, kind, and place, close in time."""
    groups: dict[tuple[str, str, EventType], list[Event]] = defaultdict(list)
    for event in events:
        groups[event.run_id, event.camera_id, event.event_type].append(event)
    found: list[list[Event]] = []
    for key in sorted(groups):
        open_ones: list[list[Event]] = []
        for event in sorted(groups[key], key=lambda item: (item.start_video_time_s, item.event_id)):
            home = next((one for one in reversed(open_ones) if any(_same_incident(old, event) for old in one)), None)
            if home is None:
                home = []
                open_ones.append(home)
                found.append(home)
            home.append(event)
            open_ones = [
                one for one in open_ones
                if event.start_video_time_s - max(old.end_video_time_s for old in one) <= _GAP_S
            ]
    return found


_WRONG = {
    DismissalReason.TABLET: "it was a tablet", DismissalReason.OTHER_OBJECT: "it was another object",
    DismissalReason.NOTHING_THERE: "nothing was there", DismissalReason.PHONE_NOT_USED: "the phone was not in use",
    DismissalReason.PHONE_OF_SOMEONE_ELSE: "it was somebody else's phone",
    DismissalReason.PPE_WORN: "it was all being worn", DismissalReason.PPE_NOT_REQUIRED: "it was not required there",
    DismissalReason.PERSON_MISSED: "the person was not detected", DismissalReason.NOT_A_PERSON: "it was not a person",
    DismissalReason.RULE_SETTING: "the zone or rule setting was wrong",
}
_CHANGED = {
    "dark": "the picture became dark or bright again", "overexposed": "the picture became too bright or normal again",
    "soft": "the picture lost or regained detail", "geometry": "the camera view changed",
    "view_changed": "the camera view changed", "shaking": "the camera shook",
    "suspected_obstruction": "something may have covered the view",
}


class _Judge:
    """Check one incident against what is known."""

    def __init__(self, waiting: Sequence[Event], known: Knowledge) -> None:
        self._known = known
        self._decided: dict[tuple[str, EventType], list[Event]] = defaultdict(list)
        for event in known.decided:
            if event.review_status in {ReviewStatus.CONFIRMED, ReviewStatus.DISMISSED}:
                self._decided[event.camera_id, event.event_type].append(event)
        scores: dict[tuple[EventType, str], list[float]] = defaultdict(list)
        for event in (*waiting, *known.decided):
            if event.confidence is not None:
                scores[event.event_type, event.confidence_basis].append(event.confidence)
        # The lowest quarter of the same kind of score. Scores of different kinds do not compare.
        self._low = {
            key: sorted(values)[len(values) // 4] for key, values in scores.items() if len(values) >= _MIN_FOR_LOWEST
        }
        self._changes: dict[str, list[Condition]] = defaultdict(list)
        for change in known.conditions or ():
            self._changes[change.camera_id].append(change)

    def __call__(self, event: Event) -> tuple[list[Reason], list[str]]:
        found: list[Reason] = []
        unknown: list[str] = []
        for check in (
            self._disagreement, self._often_wrong, self._close_call, self._barely, self._new_here, self._changed,
            self._hard_to_see,
        ):
            result = check(event)
            if isinstance(result, Reason):
                found.append(result)
            elif result is not None:
                unknown.append(result)
        return found, unknown

    def _disagreement(self, event: Event) -> Reason | str | None:
        if self._known.disagreed is None:
            return "whether two models disagree"
        if event.event_id in self._known.disagreed:
            return Reason("models_disagree", "Two compared models gave different answers here.")
        return None

    def _often_wrong(self, event: Event) -> Reason | str | None:
        decided = self._decided[event.camera_id, event.event_type]
        if len(decided) < _MIN_DECIDED:
            return None
        wrong = [item for item in decided if item.review_status is ReviewStatus.DISMISSED]
        if len(wrong) < _MIN_WRONG_SHARE * len(decided):
            return None
        causes = Counter(item.dismissal_reason for item in wrong if item.dismissal_reason in _WRONG)
        cause = min(causes, key=lambda item: (-causes[item], item.value)) if causes else None
        return Reason("often_wrong", (
            f"Reviewers dismissed {len(wrong)} of {len(decided)} observations like this on this camera"
            + (f", mostly because {_WRONG[cause]}." if cause is not None else ".")))

    def _close_call(self, event: Event) -> Reason | str | None:
        observed = event.params.get("observed_ppe")
        if isinstance(observed, dict):
            for item in ("helmet", "vest"):
                yes, no = observed.get(item), observed.get(f"no_{item}")
                if isinstance(yes, (int, float)) and isinstance(no, (int, float)) and abs(yes - no) <= _CLOSE:
                    return Reason("close_call", (
                        f"The model saw both a {item} ({yes:.0%}) and no {item} ({no:.0%}) on the same person."))
        if event.confidence is None:
            return "how sure the model was"
        limit = self._low.get((event.event_type, event.confidence_basis))
        if limit is not None and event.confidence <= limit:
            return Reason("close_call", f"The model was less sure than usual ({event.confidence:.0%}).")
        return None

    def _barely(self, event: Event) -> Reason | str | None:
        hits, window = event.params.get("confirmation_hits"), event.params.get("confirmation_window")
        if not isinstance(hits, int) or not isinstance(window, int) or window < 2:
            return None
        return Reason(
            "barely_confirmed", f"The object was seen in only {hits} of {window} pictures.",
        ) if hits <= 0.6 * window else None

    def _new_here(self, event: Event) -> Reason | str | None:
        if self._decided[event.camera_id, event.event_type]:
            return None
        return Reason("new_here", "Nobody has decided about this kind of observation on this camera yet.")

    def _changed(self, event: Event) -> Reason | str | None:
        moment = event.start_timestamp
        if self._known.conditions is None or moment is None or not any(
            camera == event.camera_id and start <= moment <= end for camera, start, end in self._known.watched
        ):
            return "whether the light or the camera changed"
        recent = [
            item for item in self._changes[event.camera_id]
            if item.subject in _CHANGED and timedelta() <= moment - item.at <= _RECENT
        ]
        if not recent:
            return None
        last = max(recent, key=lambda item: (item.at, item.subject))
        return Reason("conditions_changed", f"Shortly before, {_CHANGED[last.subject]}.")

    def _hard_to_see(self, event: Event) -> Reason | str | None:
        phone = event.params.get("phone_bbox")
        if isinstance(phone, (list, tuple)) and len(phone) == 4:
            width = phone[2] - phone[0]
            if width < _SMALL_PHONE_PX:
                return Reason("hard_to_see", f"The object is very small in the picture ({width:.0f} pixels wide).")
        box, height = event.evidence.bbox, self._known.heights.get(event.run_id)
        if box is None or not height:
            return "how large the person is in the picture"
        share = (box[3] - box[1]) / height
        if share < _SMALL_PERSON_SHARE:
            return Reason("hard_to_see", f"The person is small in the picture ({share:.0%} of its height).")
        return None


def _traits(event: Event, reasons: Sequence[Reason]) -> dict[str, str]:
    """The properties the list should vary in."""
    moment = event.start_timestamp
    return {
        "camera": event.camera_id, "kind": event.event_type.value,
        "hour": "unknown" if moment is None else f"{moment.hour // 4}",
        "condition": ",".join(sorted(
            reason.code for reason in reasons if reason.code in {"hard_to_see", "conditions_changed"})) or "usual",
    }


def choose(
    waiting: Sequence[Event],
    known: Knowledge = Knowledge(),  # noqa: B008 - frozen
    *,
    seed: int = 0,
    size: int = LIST_SIZE,
    usable: Callable[[Event], str | None] = lambda event: None,
) -> ReviewList:
    """Return the most useful incidents first, mixed with some drawn by chance.

    ``usable`` returns why an observation cannot be decided, for example because its evidence was deleted.
    """
    open_ids = {event.event_id for event in waiting}
    left_out: Counter[str] = Counter()
    judge = _Judge(waiting, known)
    offered: list[tuple[Event, int, list[Reason], list[str]]] = []
    for group in incidents([*waiting, *(event for event in known.decided if event.event_id not in open_ids)]):
        still_open = [event for event in group if event.event_id in open_ids]
        if not still_open:
            continue
        if len(still_open) < len(group):
            left_out["another record of the same incident was decided already"] += 1
            continue
        problems = {event.event_id: usable(event) for event in still_open}
        able = [event for event in still_open if problems[event.event_id] is None]
        if not able:
            left_out[next(iter(problems.values())) or ""] += 1
            continue
        judged = [(event, *judge(event)) for event in able]
        event, reasons, unknown = min(judged, key=lambda one: (
            -sum(POINTS[reason.code] for reason in one[1]), _draw(seed, one[0].event_id)))
        offered.append((event, len(still_open), reasons, unknown))

    by_chance = sorted(offered, key=lambda one: _draw(seed, f"random|{one[0].event_id}"))
    size = min(size, len(offered))
    lucky = by_chance[:min(size, max(1, round(size * RANDOM_SHARE)))] if size else []
    lucky_ids = {one[0].event_id for one in lucky}
    rest = [one for one in offered if one[0].event_id not in lucky_ids]
    used: dict[str, Counter[str]] = {trait: Counter() for trait in _REPEAT_COST}
    alike: Counter[tuple[str, str]] = Counter()
    per_run: Counter[str] = Counter()
    chosen: list[ReviewItem] = []

    def item(one, *, random: bool) -> ReviewItem:
        event, records, reasons, unknown = one
        ordered = tuple(sorted(reasons, key=lambda reason: (-POINTS[reason.code], reason.code)))
        return ReviewItem(event, records, ordered, sum(POINTS[r.code] for r in reasons), random, tuple(unknown))

    while rest and len(chosen) < size - len(lucky):
        free = [
            one for one in rest
            if alike[one[0].camera_id, one[0].event_type.value] < MAX_ALIKE and per_run[one[0].run_id] < MAX_PER_RUN
        ]
        if not free:
            break

        def worth(one) -> tuple[float, str]:
            event, _, reasons, _ = one
            cost = sum(
                _REPEAT_COST[trait] * used[trait][value] for trait, value in _traits(event, reasons).items())
            return -(sum(POINTS[reason.code] for reason in reasons) - cost), _draw(seed, event.event_id)

        best = min(free, key=worth)
        rest.remove(best)
        event = best[0]
        for trait, value in _traits(event, best[2]).items():
            used[trait][value] += 1
        alike[event.camera_id, event.event_type.value] += 1
        per_run[event.run_id] += 1
        chosen.append(item(best, random=False))

    drawn = [item(one, random=True) for one in lucky]
    # Spread the random ones evenly, so that nobody stops before reaching them.
    items: list[ReviewItem] = []
    step = max(1, (len(chosen) + len(drawn)) // max(1, len(drawn)))
    while chosen or drawn:
        if drawn and (not chosen or len(items) % step == step - 1):
            items.append(drawn.pop(0))
        else:
            items.append(chosen.pop(0))
    return ReviewList(tuple(items), len(offered), dict(sorted(left_out.items())), _mix(offered, items))


def _mix(offered, items: Sequence[ReviewItem]) -> tuple[tuple[str, str, float, float, float | None], ...]:
    everything = [one[0] for one in offered]
    picked = [one.event for one in items if not one.random]
    lucky = [one.event for one in items if one.random]
    rows = []
    for trait, value_of in (("kind", lambda event: event.event_type.value), ("camera", lambda event: event.camera_id)):
        counts = [Counter(value_of(event) for event in part) for part in (everything, picked, lucky)]
        for value in sorted(counts[0]):
            shares = [
                None if not part else count[value] / len(part)
                for count, part in zip(counts, (everything, picked, lucky), strict=True)
            ]
            rows.append((trait, value, shares[0] or 0.0, shares[1] or 0.0, shares[2]))
    return tuple(rows)
