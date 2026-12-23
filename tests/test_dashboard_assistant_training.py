"""Assistant and Train Models pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth.rbac import Permission, Role, has_permission
from lumen.config import get_settings
from lumen.dashboard import assistant, model_training
from lumen.dashboard.assistant import Answer
from lumen.dashboard.registry import permission_for_page
from lumen.schemas import DismissalReason, EventType, ReviewStatus
from lumen.storage import Repository
from tests.helpers import make_manifest
from tests.test_review_training import event

PAGES = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app_pages"


@pytest.fixture
def page(tmp_path: Path, database_url: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", database_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LUMEN_USB_MODEL_ROOT", str(tmp_path))
    get_settings.cache_clear()
    yield lambda name: AppTest.from_file(str(PAGES / f"{name}.py"), default_timeout=60).run()
    get_settings.cache_clear()


def button(app: AppTest, key: str):
    return next(item for item in app.button if item.key == key)


def test_roles() -> None:
    assert permission_for_page("train-models") is Permission.MODELS_MANAGE
    assert [role for role in Role if has_permission(role, Permission.MODELS_MANAGE)] == [
        Role.ENGINEER, Role.ADMIN,
    ]


def test_assistant_explains_setup_until_there_is_a_key(page, repository: Repository) -> None:
    app = page("assistant")
    assert not app.exception
    assert "LUMEN_ASSISTANT_API_KEY=your-key" in app.code[0].value
    assert not app.chat_input


def test_assistant_keeps_the_chat_and_clears_it(page, repository, monkeypatch) -> None:
    monkeypatch.setenv("LUMEN_ASSISTANT_API_KEY", "test")
    asked = []

    def ask(self, question, history):
        asked.append((question, len(history)))
        return Answer("Three events need review.", ["events-review"])

    monkeypatch.setattr(assistant.Assistant, "ask", ask)
    app = page("assistant")
    app.chat_input[0].set_value("What needs review?").run()
    app.chat_input[0].set_value("And today?").run()
    assert not app.exception
    assert asked == [("What needs review?", 0), ("And today?", 2)]
    assert len(app.chat_message) == 4
    assert button(app, "assistant_open_1_events-review").label == "Open Events & Review"
    button(app, "assistant_clear").click().run()
    assert not app.chat_message


def test_training_starts_only_with_enough_reviews(
    page, repository: Repository, tmp_path: Path, monkeypatch
) -> None:
    for index in range(4):
        item = event(EventType.POSSIBLE_PHONE_USE)
        frames = item.evidence.training_frames * 8
        item = item.model_copy(update={
            "event_id": f"evt-{index}", "run_id": f"run-{index}",
            "evidence": item.evidence.model_copy(update={"training_frames": frames}),
        })
        repository.save_run(make_manifest(run_id=f"run-{index}"), tmp_path / str(index), events=[item])
        repository.review_event(
            f"evt-{index}", ReviewStatus.DISMISSED, note="x", dismissal_reason=DismissalReason.TABLET
        )
    started = []
    app = page("train_models")
    assert not app.exception
    assert not button(app, "train_start_phone").disabled
    assert button(app, "train_start_ppe").disabled
    monkeypatch.setattr(
        "lumen.dashboard.model_training.subprocess.Popen",
        lambda command, **_: started.append(command) or (_ for _ in ()).throw(OSError()),
    )
    button(app, "train_start_phone").click().run()
    assert "phone" in started[0]
    assert "Could not start training" in app.error[0].value


def test_training_result_can_be_used_and_undone(page, repository, tmp_path, monkeypatch) -> None:
    folder = tmp_path / "out/review-training/jobs/1-phone"
    folder.mkdir(parents=True)
    (tmp_path / "models").mkdir()
    (tmp_path / "models/phone_reviews_1.pt").write_bytes(b"new")
    score = {"images": 10, "objects": 10, "found": 9, "false": 1}
    model_training._write(folder / "status.json", {
        "model": "phone", "state": "finished", "step": "Better", "progress": 1.0,
        "checkpoint": "models/phone_reviews_1.pt",
        "report": {
            "better": True, "reason": "Fewer mistakes", "reviews_current": score,
            "reviews_new": score, "general_current": score, "general_new": score,
        },
    })
    app = page("train_models")
    assert not app.exception
    button(app, "train_use_phone").click().run()
    assert model_training.model_in_use("phone") == "models/phone_reviews_1.pt"
    button(app, "train_revert_phone").click().run()
    assert not app.exception
    assert "reviews" not in model_training.model_in_use("phone")
