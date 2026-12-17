"""Policy regressions for the database-backed, camera-scoped reviewer."""

from fastapi.testclient import TestClient

from lumen.api.app import create_app
from lumen.auth.rbac import Role
from lumen.auth.service import AuthService
from lumen.cli_auth import _cli_actor
from lumen.config import Settings
from lumen.dashboard import camera_wall_media
from tests.helpers import make_event, seed_run


def test_reviewer_cannot_read_or_review_unassigned_camera(repository, tmp_path, monkeypatch):
    settings = Settings(
        demo_mode="normal", auth_enabled=True, database_url=repository.database_url,
        auth_secret="integration-test-secret-of-sufficient-length",
    )
    auth = AuthService(repository.database, settings)
    auth.bootstrap_admin(username="admin", password="An existing admin password")
    reviewer = auth.create_user(
        username="reviewer", password="A camera review password", role=Role.REVIEWER,
    )
    auth.set_camera_grants(reviewer.user_id, ["cam01"], actor=_cli_actor())
    for number in (1, 2):
        camera = f"cam0{number}"
        run = f"run-{number}"
        seed_run(
            repository, tmp_path / run,
            [make_event(event_id=f"event-{number}", run_id=run, camera_id=camera)],
            run_id=run, camera_id=camera,
        )

    client = TestClient(create_app(settings=settings, repository=repository, auth_service=auth))
    login = client.post("/auth/login", json={
        "username": "reviewer", "password": "A camera review password",
    })
    assert login.status_code == 200
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert [row["camera_id"] for row in client.get("/runs", headers=headers).json()] == ["cam01"]
    assert client.get("/events?camera_id=cam02", headers=headers).json()["total"] == 0
    assert client.get("/events/event-2", headers=headers).status_code == 404
    assert client.get("/events/event-2/audit", headers=headers).status_code == 404
    body = {"review_status": "confirmed", "note": "Verified against evidence"}
    assert client.patch("/events/event-2/review", headers=headers, json=body).status_code == 404
    approved = client.patch("/events/event-1/review", headers=headers, json=body)
    assert approved.status_code == 200
    assert approved.json()["audit"]["actor"] == "user:reviewer"

    monkeypatch.setattr(camera_wall_media, "get_dashboard_auth_service", lambda _: auth)
    assert camera_wall_media.media_session_status(token, camera_id="cam01") == 204
    assert camera_wall_media.media_session_status(token, camera_id="cam02") == 403
    auth.set_camera_grants(reviewer.user_id, [], actor=_cli_actor())
    assert client.get("/runs", headers=headers).json() == []
    assert camera_wall_media.media_session_status(token, camera_id="cam01") == 403

def test_legacy_import_preserves_credentials_and_alias_rows(repository, tmp_path):
    import hashlib
    import json

    from lumen.auth.legacy import import_accounts
    from lumen.storage.models import WorkerAliasRow

    settings = Settings(
        demo_mode="normal", auth_enabled=True, database_url=repository.database_url,
        auth_secret="integration-test-secret-of-sufficient-length",
    )
    salt = bytes(range(16))
    password = "Previously enrolled password"
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=32768, r=8, p=1, maxmem=64 * 1024**2, dklen=32,
    )
    source = tmp_path / "accounts.json"
    source.write_text(json.dumps({"accounts": [{
        "username": "reviewer", "role": "reviewer", "cameras": ["cam01"],
        "password_hash": f"{salt.hex()}:{digest.hex()}",
    }]}), encoding="utf-8")
    assert import_accounts(repository.database, source, actor=_cli_actor()) == 1
    assert import_accounts(repository.database, source, actor=_cli_actor()) == 0
    auth = AuthService(repository.database, settings)
    result = auth.authenticate_password(identifier="reviewer", password=password)
    assert result.context.camera_scope == frozenset({"cam01"})
    event = make_event(event_id="legacy-alias").model_copy(update={"track_id": 11})
    seed_run(repository, tmp_path / "run-history", [event])
    with repository.database.write_session() as session:
        session.add(WorkerAliasRow(
            run_id=event.run_id, camera_id=event.camera_id, track_id=11, alias="station-a",
            updated_by="legacy-reviewer", updated_at="2026-06-05T12:00:00+00:00",
        ))
    repository.initialize()
    binding = repository.scoped_to(result.context.camera_scope).get_worker_alias(event.event_id)
    assert (binding.alias, binding.updated_by) == ("station-a", "legacy-reviewer")
    assert repository.scoped_to(frozenset()).get_worker_alias(event.event_id) is None

def test_read_legacy_run_config_without_rewriting_archive(tmp_path):
    from pathlib import Path

    import yaml

    from lumen.dashboard.data import load_run_config
    from lumen.storage import StoredRun
    from tests.helpers import make_manifest

    source = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    source.setdefault("evidence", {})["share_annotated_stream"] = True
    source.setdefault("output", {})["encode_queue"] = 2
    path = tmp_path / "config.yaml"
    original = yaml.safe_dump(source)
    path.write_text(original, encoding="utf-8")
    config = load_run_config(StoredRun(make_manifest(), tmp_path))
    assert config is not None and config.camera.id == source["camera"]["id"]
    assert path.read_text(encoding="utf-8") == original
