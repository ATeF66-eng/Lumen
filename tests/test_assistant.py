"""The assistant reads only what the user may see, and sends no names, notes, or IDs of workers."""

from __future__ import annotations

import json
from pathlib import Path

import httpx2 as httpx
import pytest
from pydantic import ValidationError

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Role, permissions_for_role
from lumen.config import Settings
from lumen.dashboard.assistant import (
    Assistant,
    AssistantError,
    help_topics,
    is_configured,
)
from lumen.schemas import ReviewStatus
from lumen.storage import Repository
from tests.helpers import make_event, make_manifest

KEY = "test-key-for-the-assistant"


def settings(**values) -> Settings:
    return Settings(
        _env_file=None, demo_mode="normal", development_external_transfer=True,
        assistant_api_key=KEY, **values,
    )


def user(role: Role = Role.ADMIN, **values) -> AuthContext:
    return AuthContext(
        user_id="u1", username="u1", display_name="U", role=role, auth_method="session",
        permissions=permissions_for_role(role), actor_label="u1", **values,
    )


def call(name: str, **arguments) -> dict:
    return {"content": None, "reasoning": "private", "tool_calls": [{
        "id": f"call-{name}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
        "extra_content": {"signature": "keep"},
    }]}


class Service:
    """A stand-in for the AI service that replays answers and records requests."""

    def __init__(self, *answers) -> None:
        self.answers = list(answers)
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Bearer {KEY}"
        self.bodies.append(json.loads(request.content))
        answer = self.answers.pop(0)
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": {"message": KEY}})
        return httpx.Response(200, json={"choices": [{"message": answer}]})

    def tool_results(self) -> list[dict]:
        return [
            json.loads(item["content"]) for item in self.bodies[-1]["messages"]
            if item["role"] == "tool"
        ]


@pytest.fixture
def stored(repository: Repository, tmp_path: Path) -> Repository:
    repository.save_run(
        make_manifest(), tmp_path, events=[make_event(event_id="e1"), make_event(event_id="e2")],
    )
    repository.review_event("e1", ReviewStatus.CONFIRMED, note="Secret note about Mona Adel.")
    repository.workers.add("Mona Adel", actor="test")
    return repository


def assistant(repository: Repository, service: Service, auth: AuthContext | None = None) -> Assistant:
    return Assistant(
        settings(), repository, auth or user(), transport=httpx.MockTransport(service)
    )


def test_answers_from_tools_and_hides_names_and_notes(stored: Repository) -> None:
    service = Service(
        call("count_events", group_by="review_status"),
        call("get_event", event_id="e1"),
        call("suggest_page", page="events-review"),
        {"content": "Two events. ![x](https://example.com/x.png)"},
    )
    answer = assistant(stored, service).ask(
        "What did mona adel do?", [{"role": "user", "content": "About Mona Adel", "pages": []}]
    )
    counts, event, _ = service.tool_results()
    assert counts["counts"] == {"confirmed": 1, "pending": 1}
    assert event["event_id"] == "e1"
    assert answer.pages == ["events-review"]
    assert "![" not in answer.text
    sent = json.dumps(service.bodies)
    assert "mona adel" not in sent.lower()
    assert "Secret note" not in sent
    assert "worker_id" not in sent
    # Some services need their tool calls back unchanged, but never the model's private reasoning.
    assert "signature" in sent
    assert "private" not in sent


def test_bad_tool_calls_are_reported_to_the_model(stored: Repository) -> None:
    service = Service(
        call("delete_events"), call("list_events", limit=500), call("read_help", topic="nothing"),
        {"content": "Sorry."},
    )
    assistant(stored, service).ask("Hi", [])
    assert all("error" in result for result in service.tool_results())


def test_tools_follow_the_users_role_and_cameras(stored: Repository) -> None:
    service = Service(
        call("list_events"), call("training_status"), call("suggest_page", page="workers"),
        {"content": "Nothing."},
    )
    auth = user(Role.REVIEWER, camera_grants=frozenset({"other-camera"}))
    answer = assistant(stored, service, auth).ask("Hi", [])
    events, training, page = service.tool_results()
    assert events["total"] == 0
    assert training == {"error": "Unknown tool."}
    assert "error" in page
    assert answer.pages == []


@pytest.mark.parametrize(
    ("answer", "message"),
    [(401, "rejected the key"), (429, "free limit"), (500, "Try again later"),
     ({"content": ""}, "empty answer"), ("text", "cannot read")],
)
def test_service_problems_are_explained_without_the_key(stored, answer, message) -> None:
    with pytest.raises(AssistantError, match=message) as error:
        assistant(stored, Service(answer)).ask("Hi", [])
    assert KEY not in str(error.value)


def test_endless_tool_calls_stop(stored: Repository) -> None:
    with pytest.raises(AssistantError, match="too many steps"):
        assistant(stored, Service(*[call("count_events")] * 6)).ask("Hi", [])


def test_a_key_must_not_travel_unencrypted() -> None:
    assert is_configured(settings())
    assert not is_configured(Settings(_env_file=None, assistant_api_key=" "))
    assert is_configured(
        Settings(
            _env_file=None, demo_mode="normal", development_external_transfer=True,
            assistant_base_url="http://localhost:11434/v1",
        )
    )
    with pytest.raises(ValidationError):
        settings(assistant_base_url="http://example.com/v1")


def test_the_guide_has_text_for_every_topic() -> None:
    assert {"live", "review", "training", "privacy"} <= set(help_topics())
    assert all(len(text) > 80 for text in help_topics().values())


def test_hides_short_names_and_worker_identifiers(repository: Repository, tmp_path: Path) -> None:
    import re

    repository.save_run(make_manifest(), tmp_path, events=[make_event(event_id="e1")])
    worker = repository.workers.add("Li", employee_number="LI-78265", actor="test")
    assert worker.worker_id == "W-001"
    service = Service({"content": "No data."})
    assistant(repository, service).ask(
        "Did Li or W-001 or LI-78265 visit the line list?",
        [{"role": "user", "content": "Check li and w-001 and li-78265"}],
    )
    sent = json.dumps(service.bodies)
    assert re.search(r"\bli\b", sent, flags=re.IGNORECASE) is None
    assert "w-001" not in sent.lower()
    assert "li-78265" not in sent.lower()
    assert "78265" not in sent
    assert "[worker]" in sent
    assert "[worker-id]" in sent
    assert "line list" in sent


def test_hides_unicode_names_without_keyerror(repository: Repository, tmp_path: Path) -> None:
    import re

    repository.save_run(make_manifest(), tmp_path, events=[make_event(event_id="e1")])
    repository.workers.add("Li", actor="test")
    repository.workers.add("İpek", actor="test")
    repository.workers.add("Groß", actor="test")
    service = Service({"content": "No data."})
    assistant(repository, service).ask(
        "Check İpek, ipek, İPEK, Groß, groß, GROẞ, Li, li, and Lİ on the line list.",
        [],
    )
    sent = json.dumps(service.bodies, ensure_ascii=False)
    for name in ("İpek", "ipek", "İPEK", "Groß", "groß", "GROẞ", "Lİ"):
        assert name not in sent
    assert re.search(r"\bli\b", sent, flags=re.IGNORECASE) is None
    assert sent.count("[worker]") == 9
    assert "line list" in sent


def test_hides_casefold_colliding_unicode_spellings(repository: Repository, tmp_path: Path) -> None:
    import re

    repository.save_run(make_manifest(), tmp_path, events=[make_event(event_id="e1")])
    repository.workers.add("Groß", actor="test")
    repository.workers.add("Gross", actor="test")
    service = Service({"content": "No data."})
    assistant(repository, service).ask(
        "Compare Groß, Gross, groß, gross, GROSS, and GROẞ; leave engrossed in the line list.",
        [{"role": "user", "content": "Earlier notes mentioned Groß, Gross, groß, and gross."}],
    )
    sent = json.dumps(service.bodies, ensure_ascii=False)
    for variant in ("Groß", "Gross", "groß", "gross", "GROSS", "GROẞ"):
        assert re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", sent) is None
    assert sent.count("[worker]") == 10
    assert "engrossed" in sent
    assert "line list" in sent


def test_casefold_collision_preserves_worker_vs_id_tags(
    repository: Repository, tmp_path: Path
) -> None:
    import re

    repository.save_run(make_manifest(), tmp_path, events=[make_event(event_id="e1")])
    repository.workers.add("Groß", employee_number="Gross", actor="test")
    service = Service({"content": "No data."})
    assistant(repository, service).ask(
        "Check Groß, groß, GROẞ, Gross, gross, and GROSS; engrossed stays.",
        [{"role": "user", "content": "History: Groß and Gross"}],
    )
    sent_messages = service.bodies[-1]["messages"]
    assert sent_messages[1]["content"] == "History: [worker] and [worker-id]"
    assert sent_messages[-1]["content"] == (
        "Check [worker], [worker], [worker], [worker-id], [worker-id], and [worker-id]; "
        "engrossed stays."
    )
    sent = json.dumps(service.bodies, ensure_ascii=False)
    for variant in ("Groß", "groß", "GROẞ", "Gross", "gross", "GROSS"):
        assert re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", sent) is None
    assert "engrossed" in sent
