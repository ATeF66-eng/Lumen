"""Chat assistant: answers from Lumen's own data through a few read-only tools.

It talks to any service with the common ``/chat/completions`` format. Nothing is sent until an
administrator configures a key. Pictures, video, review notes, file names, worker names, and worker
IDs are never sent, and no tool can change anything or count events per person.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx2 as httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import Settings
from lumen.dashboard.registry import PAGES, TOOL_PAGES, permission_for_page
from lumen.schemas import Event, EventType, ReviewStatus, utcnow
from lumen.storage import EventFilter, Repository

logger = logging.getLogger(__name__)

_MAX_ROUNDS = 6
_MAX_SCANNED = 2000
_HISTORY_MESSAGES = 8
_PAGES = {page.slug: page for page in (*PAGES, *TOOL_PAGES) if page.slug != "assistant"}
_HELP_FILE = Path(__file__).parent / "assets" / "assistant_help.md"


class AssistantError(RuntimeError):
    """A problem the user can read and act on."""


@dataclass
class Answer:
    """The reply and the pages the assistant suggests opening."""

    text: str
    pages: list[str] = field(default_factory=list)


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _EventQuery(_Arguments):
    event_type: EventType | None = Field(default=None, description="Only this type.")
    review_status: ReviewStatus | None = Field(default=None, description="Only this review state.")
    camera_id: str | None = Field(default=None, description="Only this camera ID.")
    days: int | None = Field(default=None, ge=1, le=3650, description="Only the last N days.")


class _ListEvents(_EventQuery):
    limit: int = Field(default=5, ge=1, le=10, description="How many of the newest to return.")


class _CountEvents(_EventQuery):
    group_by: Literal["event_type", "review_status", "camera_id", "day"] = Field(
        default="event_type", description="What to count by."
    )


class _GetEvent(_Arguments):
    event_id: str = Field(max_length=128)


class _ReadHelp(_Arguments):
    topic: str = Field(max_length=40)


class _SuggestPage(_Arguments):
    page: str = Field(max_length=40)


class _Nothing(_Arguments):
    pass


@cache
def help_topics() -> dict[str, str]:
    """Return the user guide, one text per topic."""
    parts = re.split(r"^## (\w+)\n", _HELP_FILE.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return {name: text.strip() for name, text in zip(parts[1::2], parts[2::2], strict=True)}


def _moment(event: Event) -> datetime:
    return event.start_timestamp or event.created_at


def _row(event: Event) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "type": event.event_type.value,
        "status": event.review_status.value,
        "camera": event.camera_id,
        # Uploaded videos have no trusted clock, so say when they were analyzed instead.
        "time_utc" if event.start_timestamp else "analyzed_utc": f"{_moment(event):%Y-%m-%d %H:%M}",
        "seconds": round(event.end_video_time_s - event.start_video_time_s, 1),
    }


class Assistant:
    """One user's assistant, limited to what that user may see."""

    def __init__(
        self,
        settings: Settings,
        repository: Repository,
        auth: AuthContext,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._repository = repository.scoped_to(auth.camera_scope)
        self._auth = auth
        self._transport = transport
        self._pages: list[str] = []
        self._tools: dict[str, tuple[str, type[_Arguments], Callable[[Any], Any]]] = {
            "read_help": (
                f"Read how to use Lumen. Topics: {', '.join(help_topics())}.",
                _ReadHelp, self._read_help,
            ),
            "suggest_page": (
                "Show the user a button to a page. Pages: "
                + ", ".join(slug for slug in _PAGES if auth.can(permission_for_page(slug))),
                _SuggestPage, self._suggest_page,
            ),
        }
        if auth.can(Permission.EVENTS_READ):
            self._tools |= {
                "list_events": ("List the newest matching events.", _ListEvents, self._list_events),
                "count_events": ("Count matching events by group.", _CountEvents, self._count_events),
                "get_event": ("Read one event in detail.", _GetEvent, self._get_event),
            }
        if auth.can(Permission.MODELS_MANAGE):
            self._tools["training_status"] = (
                "Read how many reviews each model has and its last training result.",
                _Nothing, self._training_status,
            )

    def _matching(self, query: _EventQuery) -> tuple[list[Event], bool]:
        since = None if query.days is None else utcnow() - timedelta(days=query.days)
        filters = EventFilter(
            event_type=query.event_type, review_status=query.review_status,
            camera_id=query.camera_id, limit=200,
        )
        events: list[Event] = []
        scanned, cursor = 0, None
        while True:
            page = self._repository.event_page(filters, cursor)
            scanned += len(page.events)
            events += [event for event in page.events if since is None or _moment(event) >= since]
            cursor = page.next_cursor
            if cursor is None or scanned >= _MAX_SCANNED:
                return sorted(events, key=_moment, reverse=True), cursor is not None

    def _list_events(self, query: _ListEvents) -> dict[str, Any]:
        events, partial = self._matching(query)
        return {
            "total": len(events), "only_part_was_searched": partial,
            "events": [_row(event) for event in events[: query.limit]],
        }

    def _count_events(self, query: _CountEvents) -> dict[str, Any]:
        events, partial = self._matching(query)
        groups = Counter(
            f"{_moment(event):%Y-%m-%d}" if query.group_by == "day"
            else str(getattr(event, query.group_by))
            for event in events
        )
        return {
            "total": len(events), "only_part_was_searched": partial,
            "counts": dict(groups.most_common(31)),
        }

    def _get_event(self, query: _GetEvent) -> dict[str, Any]:
        event = self._repository.get_event(query.event_id)
        if event is None:
            return {"error": "No such event."}
        return {
            **_row(event), "explanation": event.explanation,
            "confidence": event.confidence, "zone": event.zone_id,
            "dismissal_reason": event.dismissal_reason, "has_clip": bool(event.evidence.clip_path),
        }

    def _read_help(self, query: _ReadHelp) -> dict[str, Any]:
        text = help_topics().get(query.topic)
        return {"help": text} if text else {"error": "Unknown topic.", "topics": list(help_topics())}

    def _suggest_page(self, query: _SuggestPage) -> dict[str, Any]:
        if query.page not in _PAGES or not self._auth.can(permission_for_page(query.page)):
            return {"error": "The user cannot open that page."}
        if query.page not in self._pages:
            self._pages.append(query.page)
        return {"shown": _PAGES[query.page].title}

    def _training_status(self, _: _Nothing) -> dict[str, Any]:
        from lumen.dashboard.model_training import latest_jobs, model_in_use
        from lumen.eval.review_training import count_reviews

        jobs = latest_jobs()
        return {
            model: {
                "review_images": images, "recordings": recordings,
                "trained_model_in_use": "_reviews_" in model_in_use(model),
                "last_training": None if model not in jobs else {
                    "state": jobs[model].state, "result": jobs[model].step,
                },
            }
            for model, (images, recordings) in count_reviews(self._repository).items()
        }

    def _instructions(self) -> str:
        return (
            "You are the assistant inside Lumen, a local program that finds possible safety events in "
            "factory video for people to review. Answer in the user's language, in plain words, and "
            "briefly. Look facts up with the tools; never guess numbers, times, or features. If the "
            "tools do not have the answer, say so. Call read_help before explaining how to do "
            "something, and suggest the matching page. You can only read: you cannot review events, "
            "change settings, or start training, so explain where the user can do it. Events are "
            "candidates until a person confirms them; never call one a fact about a person. You have "
            "no worker names or IDs. Refuse to rank, score, or judge workers. You cannot see video or "
            f"pictures. Times are UTC. Today is {utcnow():%A %Y-%m-%d}. "
            f"The user's role is {self._auth.role.value}."
        )

    def _hide_names(self, text: str) -> str:
        """Replace registered names and identifiers so they do not leave this computer."""
        workers = self._repository.workers.list()
        replacements: dict[str, str] = {}
        for worker in workers:
            for value in (
                worker.worker_id.strip(),
                (worker.employee_number or "").strip(),
            ):
                if len(value) >= 2:
                    replacements[value] = "[worker-id]"
        for worker in workers:
            name = worker.name.strip()
            if len(name) >= 2:
                replacements[name] = "[worker]"
        if not replacements:
            return text
        # Build regex from every distinct registered spelling (not casefold()) so
        # colliding forms like "Groß" and "Gross" are both kept under re.IGNORECASE,
        # matching names + IDs longest-first in one pass. Secondary lookup maps keep
        # Unicode case variants from raising KeyError while exact lookup preserves tags.
        lower_lookup = {token.lower(): tag for token, tag in replacements.items()}
        fold_lookup = {token.casefold(): tag for token, tag in replacements.items()}
        pattern = re.compile(
            r"(?<!\w)(?:"
            + "|".join(re.escape(token) for token in sorted(replacements, key=len, reverse=True))
            + r")(?!\w)",
            flags=re.IGNORECASE,
        )

        def _replace(match: re.Match[str]) -> str:
            matched = match.group(0)
            return (
                replacements.get(matched)
                or lower_lookup.get(matched.lower())
                or fold_lookup.get(matched.casefold())
                or "[worker]"
            )

        return pattern.sub(_replace, text)

    def _run_tool(self, call: dict[str, Any]) -> str:
        try:
            _, arguments, run = self._tools[call["function"]["name"]]
            result = run(arguments.model_validate_json(call["function"].get("arguments") or "{}"))
        except (KeyError, TypeError):
            result = {"error": "Unknown tool."}
        except ValidationError as exc:
            result = {"error": "; ".join(
                f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in exc.errors()
            )}
        except Exception:
            logger.exception("assistant tool failed")
            result = {"error": "This information could not be read."}
        return json.dumps(result, ensure_ascii=False, default=str)

    def _request(self, client: httpx.Client, messages: list[dict[str, Any]]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._settings.assistant_model,
            "messages": messages,
            "tools": [
                {"type": "function", "function": {
                    "name": name, "description": text, "parameters": arguments.model_json_schema(),
                }}
                for name, (text, arguments, _) in self._tools.items()
            ],
            "max_completion_tokens": 1500,
        }
        if "gpt-oss" in self._settings.assistant_model:
            body["reasoning_effort"] = "low"
        try:
            response = client.post(
                f"{self._settings.assistant_base_url.rstrip('/')}/chat/completions", json=body
            )
        except httpx.HTTPError as exc:
            logger.warning("assistant request failed: %s", type(exc).__name__)
            raise AssistantError("The AI service could not be reached. Check the internet.") from None
        if response.status_code != 200:
            logger.warning("assistant service answered %s", response.status_code)
            raise AssistantError({
                400: "The AI service did not accept the question. Try different words.",
                401: "The AI service rejected the key. Check LUMEN_ASSISTANT_API_KEY.",
                403: "The AI service rejected the key. Check LUMEN_ASSISTANT_API_KEY.",
                404: "The AI service does not have this model. Check LUMEN_ASSISTANT_MODEL.",
                413: "The conversation is too long. Clear the chat and ask again.",
                429: "The free limit is reached. Wait a minute; the daily limit resets tomorrow.",
            }.get(response.status_code, "The AI service has a problem. Try again later."))
        try:
            message = response.json()["choices"][0]["message"]
            # Keep the tool calls whole: some services attach a signature they want back.
            return {
                "role": "assistant", "content": message.get("content") or "",
                **({"tool_calls": message["tool_calls"]} if message.get("tool_calls") else {}),
            }
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise AssistantError("The AI service sent an answer Lumen cannot read.") from None

    def ask(self, question: str, history: list[dict[str, str]]) -> Answer:
        """Answer one question. ``history`` holds earlier ``role`` and ``content`` pairs."""
        if not is_configured(self._settings):
            raise AssistantError("Assistant transfers are disabled pending owner approval.")
        self._pages = []
        earlier = [
            {"role": item["role"], "content": self._hide_names(item["content"])}
            for item in history[-_HISTORY_MESSAGES:]
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._instructions()}, *earlier,
            {"role": "user", "content": self._hide_names(question)},
        ]
        key = self._settings.assistant_api_key
        headers = {} if key is None else {"Authorization": f"Bearer {key.get_secret_value()}"}
        with httpx.Client(
            headers=headers, timeout=60.0, transport=self._transport, trust_env=False,
        ) as client:
            for _ in range(_MAX_ROUNDS):
                message = self._request(client, messages)
                calls = message.get("tool_calls")
                if not calls:
                    text = message["content"].strip()
                    if not text:
                        raise AssistantError("The AI service sent an empty answer. Ask again.")
                    # A picture link would make the browser contact another site.
                    return Answer(text.replace("![", "["), list(self._pages))
                messages.append(message)
                for call in calls:
                    messages.append({
                        "role": "tool", "tool_call_id": call.get("id", ""),
                        "content": self._run_tool(call),
                    })
        raise AssistantError("The question needed too many steps. Ask for less at once.")


def service_host(settings: Settings) -> str:
    """Name the site that receives questions."""
    return urlsplit(settings.assistant_base_url).hostname or "the AI service"


def is_configured(settings: Settings) -> bool:
    """A key is needed, except for a service on this computer."""
    return settings.external_transfer_allowed and (
        settings.assistant_api_key is not None
        or service_host(settings) in {"localhost", "127.0.0.1", "::1"}
    )


__all__ = ["Answer", "Assistant", "AssistantError", "is_configured", "service_host"]
