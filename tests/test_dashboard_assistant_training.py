"""Assistant and Train Models pages."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission, Role, has_permission, permissions_for_role
from lumen.auth.service import AuthService
from lumen.cli import app as cli_app
from lumen.config import get_settings
from lumen.dashboard import assistant, model_training
from lumen.dashboard.assistant import Answer
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.registry import permission_for_page
from lumen.schemas import DismissalReason, EventType, ReviewStatus
from lumen.storage import Repository
from lumen.storage.models import AuthSessionRow
from tests.helpers import make_manifest
from tests.test_review_training import event

PAGES = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app_pages"
_AUTH_SECRET = "synthetic-training-handoff-secret-32-chars-minimum"
_ADMIN_PASSWORD = "Synthetic-admin-password-42!"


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


def test_assistant_is_disabled_by_default(page, repository: Repository) -> None:
    app = page("assistant")
    assert not app.exception
    assert any("disabled pending owner approval" in item.value for item in app.info)
    assert not app.chat_input


def test_assistant_keeps_the_chat_and_clears_it(page, repository, monkeypatch) -> None:
    monkeypatch.setenv("LUMEN_ASSISTANT_API_KEY", "test")
    monkeypatch.setenv("LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER", "1")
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


def test_training_stays_closed_even_with_enough_reviews(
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
    monkeypatch.setattr("lumen.dashboard.model_training.subprocess.Popen", started.append)
    app = page("train_models")
    assert not app.exception
    assert button(app, "train_start_phone").disabled
    assert button(app, "train_start_ppe").disabled
    assert not started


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


def _seed_enough_phone_reviews(repository: Repository, tmp_path: Path) -> None:
    for index in range(4):
        item = event(EventType.POSSIBLE_PHONE_USE)
        frames = item.evidence.training_frames * 8
        item = item.model_copy(update={
            "event_id": f"evt-{index}", "run_id": f"run-{index}",
            "evidence": item.evidence.model_copy(update={"training_frames": frames}),
        })
        repository.save_run(
            make_manifest(run_id=f"run-{index}"), tmp_path / f"run-{index}", events=[item],
        )
        repository.review_event(
            f"evt-{index}", ReviewStatus.DISMISSED, note="x", dismissal_reason=DismissalReason.TABLET,
        )


def _create_training_users(repository: Repository) -> tuple[AuthService, AuthContext, str, str]:
    service = AuthService(repository.database, get_settings())
    bootstrap = AuthContext(
        user_id=None, username="bootstrap", display_name="Bootstrap",
        role=Role.ADMIN, permissions=permissions_for_role(Role.ADMIN),
        auth_method="session", actor_label="bootstrap",
    )
    service.create_user(
        username="trainer-admin", display_name="Trainer Admin",
        password=_ADMIN_PASSWORD, role=Role.ADMIN, actor=bootstrap,
    )
    other = service.create_user(
        username="other-exporter", display_name="Other Exporter",
        password=_ADMIN_PASSWORD, role=Role.ADMIN, actor=bootstrap,
    )
    other_actor = AuthContext(
        user_id=other.user_id, username=other.username, display_name=other.display_name,
        role=Role.ADMIN, permissions=permissions_for_role(Role.ADMIN),
        auth_method="session", actor_label=f"user:{other.username}",
    )
    _, other_export_key = service.create_api_key(
        user_id=other.user_id, name="other-export", actor=other_actor,
        scopes=[Permission.REVIEW_EXPORT],
    )
    issued = service.authenticate_password(
        identifier="trainer-admin", password=_ADMIN_PASSWORD, auth_method="dashboard",
    )
    admin_ctx = service.validate_session_token(issued.token)
    return service, admin_ctx, issued.token, other_export_key


def _configure_unlocked_training(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database_url: str,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DEPLOYMENT_PROFILE", "local")
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "1")
    monkeypatch.setenv("LUMEN_DEVELOPMENT_REVIEW_EXPORT", "1")
    monkeypatch.setenv("LUMEN_DATABASE_URL", database_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LUMEN_USB_MODEL_ROOT", str(tmp_path))
    monkeypatch.setenv("LUMEN_AUTH_ENABLED", "1")
    monkeypatch.setenv("LUMEN_AUTH_SECRET", _AUTH_SECRET)
    clear_auth_context_cache()
    get_settings.cache_clear()


def test_training_handoff_end_to_end_preserves_session_identity_over_env_api_key(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_unlocked_training(monkeypatch, tmp_path, repository.database_url)
    try:
        service, admin_ctx, session_token, other_export_key = _create_training_users(repository)
        _seed_enough_phone_reviews(repository, tmp_path)
        monkeypatch.setenv("LUMEN_REVIEW_EXPORT_API_KEY", other_export_key)

        # Install a tiny sitecustomize stub that mocks only ML training while running the
        # real `python -m lumen train-from-reviews` subprocess and real auth handoff.
        stub_dir = tmp_path / "stub_py"
        stub_dir.mkdir()
        (stub_dir / "sitecustomize.py").write_text(
            "import shutil\n"
            "from pathlib import Path\n"
            "import lumen.eval.review_learning as rl\n"
            "class _Report:\n"
            "    better = False\n"
            "    reason = 'Synthetic comparison complete.'\n"
            "    def to_dict(self):\n"
            "        s = {'images': 1, 'objects': 1, 'found': 1, 'false': 0}\n"
            "        return {'better': False, 'reason': self.reason, 'reviews_current': s,\n"
            "                'reviews_new': s, 'general_current': s, 'general_new': s}\n"
            "def _fake_learn(repository, model, *, current, confidence, base, work, split_file, progress):\n"
            "    progress('Synthetic done', 1.0)\n"
            "    return _Report(), Path(current)\n"
            "rl.learn_from_reviews = _fake_learn\n"
            "import lumen.dashboard.model_training as mt\n"
            "mt.learn_from_reviews = _fake_learn\n"
            "mt.resolve_local_checkpoints = lambda loaded, roots: loaded\n"
            "import lumen.dashboard.pipeline_config as pc\n"
            "pc.resolve_local_checkpoints = lambda loaded, roots: loaded\n",
            encoding="utf-8",
        )
        src_path = str(Path(__file__).resolve().parents[1] / "src")
        existing_py = os.environ.get("PYTHONPATH", "")
        monkeypatch.setenv(
            "PYTHONPATH",
            os.pathsep.join(part for part in (str(stub_dir), src_path, existing_py) if part),
        )

        captured_popen: dict[str, Any] = {}
        real_popen = subprocess.Popen

        def spy_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
            captured_popen["cmd"] = list(cmd)
            captured_popen["env"] = dict(kwargs.get("env") or {})
            return real_popen(cmd, **kwargs)

        monkeypatch.setattr(model_training.subprocess, "Popen", spy_popen)

        app = AppTest.from_file(str(PAGES / "train_models.py"), default_timeout=60)
        app.session_state["_lumen_dashboard_session_token"] = session_token
        app.run()
        assert not app.exception
        assert not button(app, "train_start_phone").disabled
        button(app, "train_start_phone").click().run()
        assert not app.exception
        assert any("training started" in item.value for item in app.success)

        # Wait briefly for the synthetic child subprocess to finish cleanly.
        jobs = model_training.latest_jobs()
        assert "phone" in jobs
        folder = jobs["phone"].folder
        assert (folder / "accepted.json").is_file()
        assert (folder / ".job_auth.consumed").is_file()
        assert not (folder / ".job_auth.json").exists()

        token = captured_popen["env"]["LUMEN_TRAINING_JOB_TOKEN"]
        assert token
        assert token not in " ".join(captured_popen["cmd"])
        assert "LUMEN_REVIEW_EXPORT_API_KEY" not in captured_popen["env"]
        for fname in ("status.json", "log.txt", "accepted.json"):
            content = (folder / fname).read_text(encoding="utf-8")
            assert token not in content
            assert _AUTH_SECRET not in content

        accepted = json.loads((folder / "accepted.json").read_text(encoding="utf-8"))
        assert accepted["accepted"] is True
        assert accepted["model"] == "phone"
        assert accepted["actor_user_id"] == admin_ctx.user_id
        assert accepted["actor_label"] == admin_ctx.actor_label

        export_audits = service.audit.list_events(action="reviews.training_export_requested")
        start_audits = service.audit.list_events(action="model.training_started")
        assert len(export_audits) == 1
        assert len(start_audits) == 1
        assert export_audits[0].actor_user_id == admin_ctx.user_id
        assert export_audits[0].actor_label == admin_ctx.actor_label
        assert start_audits[0].actor_user_id == admin_ctx.user_id
        assert start_audits[0].actor_label == admin_ctx.actor_label
    finally:
        clear_auth_context_cache()
        get_settings.cache_clear()


def test_dashboard_does_not_report_success_when_worker_rejects_job(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_unlocked_training(monkeypatch, tmp_path, repository.database_url)
    try:
        service, admin_ctx, session_token, _ = _create_training_users(repository)
        _seed_enough_phone_reviews(repository, tmp_path)

        real_popen = subprocess.Popen

        def rejecting_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
            # Child exits non-zero without writing accepted.json.
            import sys
            return real_popen(
                [sys.executable, "-c", "import sys; print('denied'); sys.exit(1)"],
                stdin=kwargs.get("stdin"), stdout=kwargs.get("stdout"), stderr=kwargs.get("stderr"),
            )

        monkeypatch.setattr(model_training.subprocess, "Popen", rejecting_popen)

        app = AppTest.from_file(str(PAGES / "train_models.py"), default_timeout=60)
        app.session_state["_lumen_dashboard_session_token"] = session_token
        app.run()
        assert not app.exception
        button(app, "train_start_phone").click().run()
        assert not app.exception
        assert not any("training started" in item.value for item in app.success)
        assert any("Not done:" in item.value for item in app.error)
        assert not service.audit.list_events(action="model.training_started")
        assert not service.audit.list_events(action="reviews.training_export_requested")
        assert model_training.running_job() is None
    finally:
        clear_auth_context_cache()
        get_settings.cache_clear()


def test_training_does_not_start_when_start_audit_fails(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_unlocked_training(monkeypatch, tmp_path, repository.database_url)
    try:
        service, _, session_token, _ = _create_training_users(repository)
        _seed_enough_phone_reviews(repository, tmp_path)

        stub_dir = tmp_path / "stub_audit_fail"
        stub_dir.mkdir()
        marker = tmp_path / "run_job_called.marker"
        (stub_dir / "sitecustomize.py").write_text(
            "import pathlib\n"
            "from lumen.auth import audit as _audit\n"
            "from lumen.dashboard import model_training as _mt\n"
            "_orig_add = _audit.add_security_audit_in_session\n"
            "def _fail_on_start(session, **kwargs):\n"
            "    if kwargs.get('action') == 'model.training_started':\n"
            "        raise _audit.SecurityAuditError('simulated start audit failure')\n"
            "    return _orig_add(session, **kwargs)\n"
            "_audit.add_security_audit_in_session = _fail_on_start\n"
            "def _forbidden_run_job(repository, model, folder):\n"
            f"    pathlib.Path({str(marker)!r}).write_text('called', encoding='utf-8')\n"
            "    raise AssertionError('run_job must not be called')\n"
            "_mt.run_job = _forbidden_run_job\n",
            encoding="utf-8",
        )
        src_path = str(Path(__file__).resolve().parents[1] / "src")
        existing_py = os.environ.get("PYTHONPATH", "")
        monkeypatch.setenv(
            "PYTHONPATH",
            os.pathsep.join(part for part in (str(stub_dir), src_path, existing_py) if part),
        )

        app = AppTest.from_file(str(PAGES / "train_models.py"), default_timeout=60)
        app.session_state["_lumen_dashboard_session_token"] = session_token
        app.run()
        assert not app.exception
        button(app, "train_start_phone").click().run()
        assert not app.exception
        assert not any("training started" in item.value for item in app.success)
        assert any("Not done:" in item.value for item in app.error)
        assert not marker.exists()
        assert not model_training.latest_jobs()
        assert not service.audit.list_events(action="reviews.training_export_requested")
        assert not service.audit.list_events(action="model.training_started")
    finally:
        clear_auth_context_cache()
        get_settings.cache_clear()


def test_job_grant_rejects_invalid_expired_mismatched_revoked_downgraded_and_reused(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_unlocked_training(monkeypatch, tmp_path, repository.database_url)
    runner = CliRunner()
    run_calls: list[str] = []

    def fake_run_job(repo: Repository, model: str, folder: Path | None) -> Any:
        run_calls.append(model)
        return type("Result", (), {"step": "done"})()

    monkeypatch.setattr("lumen.dashboard.model_training.run_job", fake_run_job)

    try:
        service, admin_ctx, _, other_export_key = _create_training_users(repository)
        monkeypatch.setenv("LUMEN_REVIEW_EXPORT_API_KEY", other_export_key)
        settings = get_settings()

        def new_job(name: str) -> Path:
            folder = tmp_path / "jobs" / name
            folder.mkdir(parents=True)
            return folder

        # 1. Valid grant succeeds, removes .job_auth.json, writes hash only & 0o600 mode.
        valid_dir = new_job("valid")
        token = model_training.issue_job_auth_grant(
            valid_dir, model="phone", actor=admin_ctx, settings=settings,
        )
        grant_file = valid_dir / ".job_auth.json"
        assert grant_file.is_file()
        assert token not in grant_file.read_text(encoding="utf-8")
        if os.name == "posix":
            assert stat.S_IMODE(grant_file.stat().st_mode) == 0o600
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, token)
        res = runner.invoke(cli_app, ["train-from-reviews", "--model", "phone", "--job", str(valid_dir)])
        assert res.exit_code == 0, res.output
        assert (valid_dir / "accepted.json").is_file()
        assert not grant_file.exists()
        assert run_calls == ["phone"]
        audits = service.audit.list_events(action="reviews.training_export_requested")
        assert len(audits) == 1 and audits[0].actor_user_id == admin_ctx.user_id

        # 2. Reuse is rejected even if a fresh .job_auth.json were placed back.
        model_training.issue_job_auth_grant(
            valid_dir, model="phone", actor=admin_ctx, settings=settings,
        )
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, token)
        reused = runner.invoke(cli_app, ["train-from-reviews", "--model", "phone", "--job", str(valid_dir)])
        assert reused.exit_code == 1
        assert "already been used" in reused.output
        assert run_calls == ["phone"]

        # 3. Missing --job when LUMEN_TRAINING_JOB_TOKEN is set fails (no fallback to API key).
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, "some-token")
        no_job = runner.invoke(cli_app, ["train-from-reviews", "--model", "phone"])
        assert no_job.exit_code == 1
        assert not run_calls[1:]

        # 4. Empty / whitespace token fails closed without falling back to API key.
        empty_dir = new_job("empty")
        model_training.issue_job_auth_grant(
            empty_dir, model="phone", actor=admin_ctx, settings=settings,
        )
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, "   ")
        empty_res = runner.invoke(cli_app, ["train-from-reviews", "--model", "phone", "--job", str(empty_dir)])
        assert empty_res.exit_code == 1
        assert not (empty_dir / "accepted.json").exists()

        # 5. Wrong token fails and deletes grant file.
        wrong_tok_dir = new_job("wrong-tok")
        model_training.issue_job_auth_grant(
            wrong_tok_dir, model="phone", actor=admin_ctx, settings=settings,
        )
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, "wrong-token")
        wrong_tok = runner.invoke(
            cli_app, ["train-from-reviews", "--model", "phone", "--job", str(wrong_tok_dir)]
        )
        assert wrong_tok.exit_code == 1
        assert not (wrong_tok_dir / ".job_auth.json").exists()
        assert not (wrong_tok_dir / "accepted.json").exists()

        # 6. Tampered signature fails.
        tampered_dir = new_job("tampered")
        tok = model_training.issue_job_auth_grant(
            tampered_dir, model="phone", actor=admin_ctx, settings=settings,
        )
        data = json.loads((tampered_dir / ".job_auth.json").read_text(encoding="utf-8"))
        data["sig"] = "0" * 64
        (tampered_dir / ".job_auth.json").write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, tok)
        tampered = runner.invoke(
            cli_app, ["train-from-reviews", "--model", "phone", "--job", str(tampered_dir)]
        )
        assert tampered.exit_code == 1
        assert not (tampered_dir / "accepted.json").exists()

        # 7. Mismatched model fails.
        wrong_model_dir = new_job("wrong-model")
        tok = model_training.issue_job_auth_grant(
            wrong_model_dir, model="phone", actor=admin_ctx, settings=settings,
        )
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, tok)
        wrong_model = runner.invoke(
            cli_app, ["train-from-reviews", "--model", "ppe", "--job", str(wrong_model_dir)]
        )
        assert wrong_model.exit_code == 1
        assert not (wrong_model_dir / "accepted.json").exists()

        # 8. Mismatched job dir fails.
        src_dir = new_job("src")
        dst_dir = new_job("dst")
        tok = model_training.issue_job_auth_grant(
            src_dir, model="phone", actor=admin_ctx, settings=settings,
        )
        (dst_dir / ".job_auth.json").write_text(
            (src_dir / ".job_auth.json").read_text(encoding="utf-8"), encoding="utf-8",
        )
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, tok)
        wrong_dir = runner.invoke(
            cli_app, ["train-from-reviews", "--model", "phone", "--job", str(dst_dir)]
        )
        assert wrong_dir.exit_code == 1
        assert not (dst_dir / "accepted.json").exists()

        # 9. Expired grant fails.
        exp_dir = new_job("expired")
        tok = model_training.issue_job_auth_grant(
            exp_dir, model="phone", actor=admin_ctx, settings=settings,
            ttl_seconds=10, now=datetime.now(UTC) - timedelta(seconds=30),
        )
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, tok)
        expired = runner.invoke(
            cli_app, ["train-from-reviews", "--model", "phone", "--job", str(exp_dir)]
        )
        assert expired.exit_code == 1
        assert not (exp_dir / "accepted.json").exists()

        # 10. Revoked session fails.
        rev_dir = new_job("revoked")
        tok = model_training.issue_job_auth_grant(
            rev_dir, model="phone", actor=admin_ctx, settings=settings,
        )
        assert admin_ctx.session_id is not None
        service.revoke_session_by_id(admin_ctx.session_id, actor=admin_ctx)
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, tok)
        revoked = runner.invoke(
            cli_app, ["train-from-reviews", "--model", "phone", "--job", str(rev_dir)]
        )
        assert revoked.exit_code == 1
        assert not (rev_dir / "accepted.json").exists()

        # 11. Downgraded role fails even with a live active session.
        issued_new = service.authenticate_password(
            identifier="trainer-admin", password=_ADMIN_PASSWORD, auth_method="dashboard",
        )
        fresh_ctx = service.validate_session_token(issued_new.token)
        down_dir = new_job("downgraded")
        tok = model_training.issue_job_auth_grant(
            down_dir, model="phone", actor=fresh_ctx, settings=settings,
        )
        assert admin_ctx.user_id is not None
        with repository.database.write_session() as db_sess:
            from lumen.storage.models import UserRow

            row = db_sess.get(UserRow, admin_ctx.user_id)
            assert row is not None
            row.role = Role.ENGINEER.value  # has MODELS_MANAGE, lacks REVIEW_EXPORT
            sess_row = db_sess.get(AuthSessionRow, fresh_ctx.session_id)
            assert sess_row is not None
            sess_row.revoked_at = None
        monkeypatch.setenv(model_training.TRAINING_JOB_TOKEN_ENV, tok)
        downgraded = runner.invoke(
            cli_app, ["train-from-reviews", "--model", "phone", "--job", str(down_dir)]
        )
        assert downgraded.exit_code == 1
        assert not (down_dir / "accepted.json").exists()

        assert run_calls == ["phone"]
        assert len(service.audit.list_events(action="reviews.training_export_requested")) == 1
    finally:
        clear_auth_context_cache()
        get_settings.cache_clear()
