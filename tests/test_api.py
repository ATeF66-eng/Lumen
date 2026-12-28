"""FastAPI tests: filters, review/audit, auth, clips, health, and pipeline integration."""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lumen.api import create_app
from lumen.api.app import _REDACTED_RUN_ERROR
from lumen.auth import AuthService
from lumen.config import Settings, get_settings
from lumen.demo import run_demo
from lumen.schemas import EventType, ReviewStatus, RunManifest, RunStatus
from lumen.storage import Database, Repository
from lumen.storage.models import ClipRow
from tests.helpers import UTC_START, make_event, make_manifest, seed_run

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clear_api_key_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMEN_API_KEY", raising=False)
    monkeypatch.delenv("LUMEN_VIEWER_API_KEY", raising=False)
    monkeypatch.delenv("LUMEN_REVIEWER_API_KEY", raising=False)
    monkeypatch.delenv("LUMEN_ADMIN_API_KEY", raising=False)


def build_client(
    repository: Repository,
    tmp_path: Path,
    *,
    api_key: str | None = None,
    viewer_api_key: str | None = None,
    reviewer_api_key: str | None = None,
    admin_api_key: str | None = None,
) -> TestClient:
    settings = Settings(
        demo_mode="normal",
        database_url=repository.database_url,
        api_key=api_key,
        viewer_api_key=viewer_api_key,
        reviewer_api_key=reviewer_api_key,
        admin_api_key=admin_api_key,
        output_dir=tmp_path / "outputs",
        # These tests exercise explicit local development without users.
        allow_insecure_local_api=True,
    )
    return TestClient(
        create_app(settings=settings, repository=repository),
        client=("127.0.0.1", 50000),
    )


def test_health_is_open_and_warns_when_auth_is_disabled(
    repository: Repository, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="lumen.api.app"):
        client = build_client(repository, tmp_path)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["database"] == "ok"
    assert response.json()["version"]
    assert "local unauthenticated API development mode" in caplog.text


def test_health_reports_database_failure(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = build_client(repository, tmp_path)

    def fail() -> None:
        raise RuntimeError("database is down")

    monkeypatch.setattr(repository, "ping", fail)
    response = client.get("/health", headers={"X-Request-ID": "check-503"})
    assert response.status_code == 503
    assert response.headers["X-Request-ID"] == "check-503"
    assert "database unavailable" in response.json()["detail"]


def test_password_validation_errors_exclude_input_and_context(
    repository: Repository, tmp_path: Path,
) -> None:
    settings = Settings(
        demo_mode="normal", database_url=repository.database_url, output_dir=tmp_path / "outputs",
        auth_enabled=True, auth_secret="test-signing-secret-with-enough-characters",
    )
    auth = AuthService(repository.database, settings)
    auth.bootstrap_admin(username="admin", password="AdminPassword!123")
    client = TestClient(create_app(settings=settings, repository=repository, auth_service=auth))
    token = auth.authenticate_password(
        identifier="admin", password="AdminPassword!123", auth_method="api_bearer",
    ).token
    for path, body, field in (
        ("/auth/login", {"password": "sentinel"}, "username"),
        ("/auth/login", {"username": "admin", "password": "sentinel" * 130}, "password"),
        ("/admin/users", {"username": "newuser", "password": "sentinel"}, "password"),
        ("/auth/password", {"current_password": "sentinel", "new_password": "sentinel"}, "new_password"),
    ):
        response = client.post(path, json=body, headers={
            "X-Request-ID": "check-422", "Authorization": f"Bearer {token}",
        })
        assert response.status_code == 422
        assert response.headers["X-Request-ID"] == "check-422"
        assert "sentinel" not in response.text
        error, = response.json()["detail"]
        assert set(error) == {"loc", "msg", "type"}
        assert error["loc"] == ["body", field]


def test_unhandled_error_preserves_request_id_and_hides_details(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = build_client(repository, tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("sentinel_driver_detail")

    monkeypatch.setattr(repository, "list_events", fail)
    response = client.get("/events", headers={"X-Request-ID": "check-500"})
    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "check-500"
    assert response.json() == {"detail": "Internal Server Error"}
    assert "sentinel_driver_detail" not in caplog.text


@pytest.mark.parametrize("shared", [True, False])
def test_authenticated_purge_requires_shared_audit_database(
    repository: Repository, tmp_path: Path, shared: bool,
) -> None:
    clip = "clips/event-1.mp4"
    run_dir = tmp_path / "run-1"
    seed_run(repository, run_dir, [make_event(clip_path=clip)])
    audit_db = repository.database if shared else Database(f"sqlite:///{tmp_path / 'audit.db'}")
    try:
        audit_db.create_all()
        settings = Settings(
            demo_mode="normal", database_url=repository.database_url,
            auth_database_url=audit_db.database_url, admin_api_key="admin-key",
            output_dir=tmp_path / "outputs",
        )
        auth = AuthService(audit_db, settings)
        client = TestClient(create_app(settings=settings, repository=repository, auth_service=auth))
        headers = {"X-API-Key": "admin-key"}
        preview = client.post(
            "/retention/purge", headers=headers, json={"older_than_days": 0, "dry_run": True},
        )
        assert preview.status_code == 200
        assert preview.json()["events"] == 1
        response = client.post(
            "/retention/purge", headers=headers, json={"older_than_days": 0, "dry_run": False},
        )
        if shared:
            assert response.status_code == 200
            assert repository.get_event("event-1") is None
            assert len(auth.audit.list_events(action="admin.retention_purge")) == 1
        else:
            assert response.status_code == 503
            assert response.json() == {
                "detail": "retention purge requires shared operational and security-audit database",
            }
            assert repository.get_event("event-1") is not None
            assert (run_dir / clip).is_file()
            assert not auth.audit.list_events(action="admin.retention_purge")
    finally:
        if not shared:
            audit_db.dispose()


def test_api_key_protects_data_endpoints_but_not_health(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    client = build_client(repository, tmp_path, api_key="s3cret")

    assert client.get("/health").status_code == 200
    assert client.get("/events").status_code == 401
    assert client.get("/events", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/events", headers={"X-API-Key": "s3cret"}).status_code == 200

    response = client.patch(
        "/events/event-1/review",
        json={"review_status": "confirmed", "note": "Authenticated review."},
        headers={"X-API-Key": "s3cret"},
    )
    assert response.status_code == 200
    assert response.json()["audit"]["actor"] == "api"

    unauthorized = client.patch(
        "/events/event-1/review",
        json={"review_status": "dismissed", "note": "Checked the evidence."},
    )
    assert unauthorized.status_code == 401


def test_event_filters_detail_and_pagination(repository: Repository, tmp_path: Path) -> None:
    events = [
        make_event(event_id="e1", zone_id="zone-a"),
        make_event(
            event_id="e2",
            run_id="run-2",
            camera_id="cam02",
            zone_id="zone-a",
            start_timestamp=UTC_START + timedelta(hours=1),
        ),
        make_event(
            event_id="e3",
            zone_id="zone-b",
            start_timestamp=UTC_START + timedelta(days=1),
        ),
    ]
    seed_run(repository, tmp_path / "run-1", [events[0], events[2]])
    seed_run(
        repository,
        tmp_path / "run-2",
        [events[1]],
        run_id="run-2",
        camera_id="cam02",
    )
    repository.review_event("e1", ReviewStatus.CONFIRMED, note="Checked the evidence.", actor="local")
    client = build_client(repository, tmp_path)

    response = client.get("/events")
    assert response.status_code == 200
    assert response.json()["total"] == 3

    response = client.get("/events", params={"date": "2026-05-01"})
    assert {item["event_id"] for item in response.json()["items"]} == {"e1", "e2"}

    response = client.get("/events", params={"camera_id": "cam01"})
    assert {item["event_id"] for item in response.json()["items"]} == {"e1", "e3"}

    response = client.get("/events", params={"zone_id": "zone-b"})
    assert [item["event_id"] for item in response.json()["items"]] == ["e3"]

    response = client.get("/events", params={"event_type": EventType.ZONE_ENTRY.value})
    assert response.json()["total"] == 3

    response = client.get("/events", params={"review_status": "confirmed"})
    assert [item["event_id"] for item in response.json()["items"]] == ["e1"]

    response = client.get("/events", params={"run_id": "run-2"})
    assert [item["event_id"] for item in response.json()["items"]] == ["e2"]

    response = client.get(
        "/events",
        params={
            "date": "2026-05-01",
            "camera_id": "cam01",
            "zone_id": "zone-a",
            "event_type": "zone_entry",
            "review_status": "confirmed",
        },
    )
    assert response.json()["total"] == 1
    assert response.json()["items"][0]["event_id"] == "e1"

    response = client.get("/events", params={"limit": 1, "offset": 1})
    payload = response.json()
    assert payload["total"] == 3
    assert payload["limit"] == 1
    assert payload["offset"] == 1
    assert len(payload["items"]) == 1

    detail = client.get("/events/e1")
    assert detail.status_code == 200
    assert detail.json()["event_id"] == "e1"
    assert detail.json()["review_status"] == "confirmed"
    assert client.get("/events/missing").status_code == 404


def test_review_transitions_and_audit_history(repository: Repository, tmp_path: Path) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    client = build_client(repository, tmp_path)

    pending = client.patch(
        "/events/event-1/review",
        json={"review_status": "pending", "note": "Requested a queue reset."},
    )
    assert pending.status_code == 400
    assert "cannot be set back to pending" in pending.json()["detail"]

    confirmed = client.patch(
        "/events/event-1/review",
        json={"review_status": "confirmed", "note": "Person entered the zone."},
    )
    assert confirmed.status_code == 200
    payload = confirmed.json()
    assert payload["event"]["review_status"] == "confirmed"
    assert payload["event"]["review_note"] == "Person entered the zone."
    assert payload["audit"]["action"] == "review"
    assert payload["audit"]["actor"] == "local"
    assert payload["audit"]["previous_value"]["review_status"] == "pending"
    assert payload["audit"]["new_value"]["review_status"] == "confirmed"

    corrected = client.patch(
        "/events/event-1/review",
        json={"review_status": "dismissed", "note": "Not the configured zone."},
    )
    assert corrected.status_code == 200
    assert corrected.json()["audit"]["previous_value"]["review_status"] == "confirmed"
    assert corrected.json()["audit"]["new_value"]["review_status"] == "dismissed"

    history = client.get("/events/event-1/audit")
    assert history.status_code == 200
    entries = history.json()
    assert [entry["action"] for entry in entries] == ["review", "review"]
    assert [entry["note"] for entry in entries] == [
        "Person entered the zone.",
        "Not the configured zone.",
    ]
    assert entries[0]["audit_id"] < entries[1]["audit_id"]

    assert client.get("/events/missing/audit").status_code == 404
    assert (
        client.patch(
            "/events/missing/review",
            json={"review_status": "confirmed", "note": "Checked the evidence."},
        ).status_code
        == 404
    )
    invalid = client.patch("/events/event-1/review", json={"review_status": "bogus", "note": "Checked the evidence."})
    assert invalid.status_code == 422


@pytest.mark.parametrize("status", ["confirmed", "dismissed", "uncertain"])
def test_api_requires_rationale_for_every_review_decision(
    repository: Repository, tmp_path: Path, status: str
) -> None:
    original = make_event()
    seed_run(repository, tmp_path / "run-1", [original])
    client = build_client(repository, tmp_path, reviewer_api_key="review-key")
    headers = {"X-API-Key": "review-key"}
    url = f"/events/{original.event_id}/review"
    for fields in ({}, *({"note": note} for note in (None, "", " \t\n ", "x" * 2001, 123))):
        response = client.patch(url, json={"review_status": status, **fields}, headers=headers)
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["body", "note"]
    assert repository.get_event(original.event_id) == original
    assert repository.list_audit(original.event_id) == []

    rationale = "x" * 2000
    response = client.patch(
        url, json={"review_status": status, "note": f" \n{rationale}\t "}, headers=headers
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["event"]["review_status"] == status
    assert payload["event"]["review_note"] == rationale
    assert payload["audit"]["action"] == "review"
    assert payload["audit"]["note"] == rationale
    assert payload["audit"]["new_value"]["review_status"] == status
    assert payload["audit"]["actor"] == "api:reviewer"
    assert repository.list_audit(original.event_id)[0].actor == "api:reviewer"


def test_clip_serving_rejects_traversal_and_missing_files(
    repository: Repository, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    seed_run(
        repository,
        run_dir,
        [make_event(clip_path="clips/event-1.mp4", keyframe_paths=("keyframes/first.jpg",))],
    )
    client = build_client(repository, tmp_path)

    response = client.get("/clips/event-1")
    assert response.status_code == 200
    assert response.content == b"lumen-evidence"
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["content-type"] == "video/mp4"
    assert client.get("/clips/missing").status_code == 404

    with repository._database.session() as session:
        row = session.get(ClipRow, "event-1")
        assert row is not None
        row.path = "../secret.mp4"
    assert client.get("/clips/event-1").status_code == 404

    with repository._database.session() as session:
        row = session.get(ClipRow, "event-1")
        assert row is not None
        row.path = "clips/event-1.mp4"
    (run_dir / "clips" / "event-1.mp4").unlink()
    assert client.get("/clips/event-1").status_code == 404


def test_create_run_endpoint_and_duplicate_conflict(
    repository: Repository, tmp_path: Path
) -> None:
    client = build_client(repository, tmp_path)
    manifest = make_manifest(run_id="api-run")
    output_root = tmp_path / "outputs"

    response = client.post("/runs", json=manifest.model_dump(mode="json"))
    assert response.status_code == 201
    assert response.json()["run_id"] == "api-run"
    stored = repository.get_run("api-run")
    assert stored is not None
    assert stored.output_dir == (output_root / "api-run").resolve()

    # The client cannot choose the output root; an unknown query parameter is ignored.
    other = make_manifest(run_id="api-run-2")
    response = client.post(
        "/runs",
        json=other.model_dump(mode="json"),
        params={"output_dir": str(tmp_path / "outside")},
    )
    assert response.status_code == 201
    stored = repository.get_run("api-run-2")
    assert stored is not None
    assert stored.output_dir == (output_root / "api-run-2").resolve()
    assert stored.output_dir != (tmp_path / "outside").resolve()

    openapi = client.get("/openapi.json").json()
    parameters = openapi["paths"]["/runs"]["post"].get("parameters", [])
    assert all(parameter["name"] != "output_dir" for parameter in parameters)

    traversal = make_manifest(run_id="../escape")
    response = client.post("/runs", json=traversal.model_dump(mode="json"))
    assert response.status_code == 400
    assert "LUMEN_OUTPUT_DIR" in response.json()["detail"]

    duplicate = client.post("/runs", json=manifest.model_dump(mode="json"))
    assert duplicate.status_code == 409
    assert "already exists" in duplicate.json()["detail"]


def test_pipeline_persistence_is_readable_through_the_api(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        result = run_demo(
            config_path=ROOT / "configs" / "demo.yaml",
            output_dir=tmp_path / "demo",
            repository=repository,
        )
        stored, total = repository.list_events()
        assert total == 3
        zone_event = next(event for event in stored if event.event_type is EventType.ZONE_ENTRY)
        event_id = zone_event.event_id
        stored_run = repository.get_run("demo")
        assert stored_run is not None
        assert stored_run.manifest.status is RunStatus.COMPLETED

        client = build_client(repository, tmp_path)
        events = client.get("/events").json()
        assert events["total"] == 3
        assert {item["event_id"] for item in events["items"]} == {
            event.event_id for event in stored
        }

        detail = client.get(f"/events/{event_id}")
        assert detail.status_code == 200
        assert detail.json()["event_type"] == EventType.ZONE_ENTRY.value

        clip = client.get(f"/clips/{event_id}")
        assert clip.status_code == 200
        assert len(clip.content) > 0
        clip_path = zone_event.evidence.clip_path
        assert clip_path is not None
        assert clip.content == (result.run.output_dir / clip_path).read_bytes()

        reviewed = client.patch(
            f"/events/{event_id}/review",
            json={"review_status": "confirmed", "note": "Demo event reviewed."},
        )
        assert reviewed.status_code == 200
        audit = client.get(f"/events/{event_id}/audit").json()
        assert len(audit) == 1
        assert audit[0]["actor"] == "local"
    finally:
        get_settings.cache_clear()


def test_rbac_roles_enforced_across_endpoints(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-rbac", [make_event()])
    client = build_client(
        repository,
        tmp_path,
        viewer_api_key="view-key",
        reviewer_api_key="rev-key",
        admin_api_key="adm-key",
    )

    assert client.get("/events", headers={"X-API-Key": "view-key"}).status_code == 200
    assert (
        client.patch(
            "/events/event-1/review",
            json={"review_status": "confirmed", "note": "Checked the evidence."},
            headers={"X-API-Key": "view-key"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/retention/purge",
            json={"older_than_days": 30, "dry_run": True},
            headers={"X-API-Key": "rev-key"},
        ).status_code
        == 403
    )

    reviewed = client.patch(
        "/events/event-1/review",
        json={"review_status": "confirmed", "note": "Reviewer role check."},
        headers={"X-API-Key": "rev-key"},
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["audit"]["actor"] == "api:reviewer"

    purge_res = client.post(
        "/retention/purge",
        json={"older_than_days": 0, "dry_run": True},
        headers={"X-API-Key": "adm-key"},
    )
    assert purge_res.status_code == 200
    assert purge_res.json()["dry_run"] is True


def test_machine_telemetry_api_round_trip(repository: Repository, tmp_path: Path) -> None:
    client = build_client(
        repository,
        tmp_path,
        viewer_api_key="view-key",
        admin_api_key="adm-key",
    )
    payload = {
        "workstation_id": "press_1",
        "camera_id": "cam01",
        "state": "waiting",
        "timestamp": "2026-12-03T10:00:00Z",
        "source": "kai",
        "cycle_id": "cyc-42",
    }
    forbidden = client.post(
        "/telemetry/machine-state",
        json=payload,
        headers={"X-API-Key": "view-key"},
    )
    assert forbidden.status_code == 403

    created = client.post(
        "/telemetry/machine-state",
        json=payload,
        headers={"X-API-Key": "adm-key"},
    )
    assert created.status_code == 201
    assert created.json()["state"] == "waiting"

    listed = client.get(
        "/telemetry/machine-states",
        params={"workstation_id": "press_1"},
        headers={"X-API-Key": "view-key"},
    )
    assert listed.status_code == 200
    assert len(listed.json()["items"]) == 1
    assert listed.json()["items"][0]["cycle_id"] == "cyc-42"


def test_create_app_refuses_public_demo_mode(tmp_path: Path) -> None:
    settings = Settings(
        demo_mode="public",
        demo_output_dir=tmp_path / "demo_public",
        database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        output_dir=tmp_path / "outputs",
    )
    with pytest.raises(RuntimeError, match="disabled in public demonstration mode"):
        create_app(settings=settings)


def test_create_app_refuses_missing_demo_mode_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'operational.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="disabled in public demonstration mode"):
            create_app()
    finally:
        get_settings.cache_clear()


def test_blank_api_key_does_not_enable_or_authenticate(
    repository: Repository,
    tmp_path: Path,
) -> None:
    from pydantic import SecretStr

    from lumen.api.auth import _resolve_key

    settings = Settings(
        demo_mode="normal",
        database_url=repository.database_url,
        output_dir=tmp_path / "outputs",
        api_key="   ",  # type: ignore[arg-type]
    )
    assert settings.has_auth_configured is False
    client = TestClient(create_app(settings=settings, repository=repository))
    assert client.get("/health").status_code == 200

    constructed = Settings.model_construct(
        demo_mode="normal",
        database_url=repository.database_url,
        output_dir=tmp_path / "outputs",
        api_key=SecretStr("   "),
        viewer_api_key=None,
        reviewer_api_key=None,
        admin_api_key=None,
    )
    assert constructed.has_auth_configured is False
    assert _resolve_key(constructed, "   ") is None


def test_token_shaped_request_id_is_replaced_before_logging_or_returning(
    repository: Repository,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sentinel_key = "lmn_k_" + "a" * 52
    app = create_app(
        settings=Settings(
            demo_mode="normal",
            database_url=repository.database_url,
            output_dir=tmp_path / "outputs",
            allow_insecure_local_api=True,
        ),
        repository=repository,
    )

    @app.get("/boom-test")
    def _boom() -> dict[str, str]:
        raise RuntimeError("boom")

    client = TestClient(app, raise_server_exceptions=False)
    for candidate in (sentinel_key, f"req-{sentinel_key}"):
        with caplog.at_level("ERROR"):
            response = client.get("/boom-test", headers={"X-Request-ID": candidate})
        assert response.status_code == 500
        assert response.headers["X-Request-ID"] != candidate
        assert sentinel_key not in response.headers["X-Request-ID"]
        assert sentinel_key not in caplog.text


@pytest.mark.parametrize("privacy_locked", [False, True])
def test_list_runs_redacts_historical_manifest_errors_without_mutating_db(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    privacy_locked: bool,
) -> None:
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0" if privacy_locked else "1")
    secret_user = "legacy-cam-user"
    secret_password = "legacy-cam-password-sentinel"
    secret_token = "sig-token-sentinel-987654"
    secret_url = (
        f"rtsp://{secret_user}:{secret_password}@cam.internal.example:554/stream1"
        f"?token={secret_token}"
    )
    secret_error = (
        f"psycopg.OperationalError: connection failed for {secret_url} "
        "host=db.internal.example user=db_secret_user password=db_password_sentinel"
    )
    clean_video_path = "data/raw/clean.mp4"
    running_error = "sqlite driver sentinel: password=running_err_secret"

    failed_manifest = RunManifest.model_validate(
        {
            **make_manifest(
                run_id="legacy-failed",
                started_at=UTC_START,
            ).model_dump(),
            "status": RunStatus.FAILED,
            "video_path": secret_url,
            "error": secret_error,
        }
    )
    running_with_error = RunManifest.model_validate(
        {
            **make_manifest(
                run_id="running-with-error",
                started_at=UTC_START + timedelta(minutes=1),
            ).model_dump(),
            "status": RunStatus.RUNNING,
            "video_path": clean_video_path,
            "error": running_error,
        }
    )
    clean_manifest = make_manifest(
        run_id="clean-completed",
        started_at=UTC_START + timedelta(minutes=2),
        status=RunStatus.COMPLETED,
    ).model_copy(update={"video_path": clean_video_path, "error": None})

    repository.save_run(failed_manifest, tmp_path / "legacy-failed")
    repository.save_run(running_with_error, tmp_path / "running-with-error")
    repository.save_run(clean_manifest, tmp_path / "clean-completed")

    settings = Settings(
        _env_file=None,
        demo_mode="normal",
        database_url=repository.database_url,
        output_dir=tmp_path / "outputs",
        deployment_profile="local",
        allow_insecure_local_api=True,
    )
    assert settings.privacy_locked is privacy_locked
    client = TestClient(
        create_app(settings=settings, repository=repository),
        client=("127.0.0.1", 50000),
    )

    response = client.get("/runs")
    assert response.status_code == 200

    for forbidden in (
        secret_user,
        secret_password,
        secret_token,
        secret_url,
        "psycopg.OperationalError",
        "db.internal.example",
        "db_secret_user",
        "db_password_sentinel",
        "sqlite driver sentinel",
        "running_err_secret",
    ):
        assert forbidden not in response.text

    payload = response.json()
    validated = {item["run_id"]: RunManifest.model_validate(item) for item in payload}
    assert set(validated) == {"legacy-failed", "running-with-error", "clean-completed"}

    assert validated["legacy-failed"].video_path == "stream://redacted"
    assert validated["legacy-failed"].error == _REDACTED_RUN_ERROR

    expected_clean_source = "recording://withheld" if privacy_locked else clean_video_path
    assert validated["running-with-error"].video_path == expected_clean_source
    assert validated["running-with-error"].error == _REDACTED_RUN_ERROR

    assert validated["clean-completed"].video_path == expected_clean_source
    assert validated["clean-completed"].error is None

    stored_failed = repository.get_run("legacy-failed")
    assert stored_failed is not None
    assert stored_failed.manifest.video_path == secret_url
    assert stored_failed.manifest.error == secret_error

    stored_running_err = repository.get_run("running-with-error")
    assert stored_running_err is not None
    assert stored_running_err.manifest.error == running_error
