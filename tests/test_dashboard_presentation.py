"""Keep recorded ML, replay scenarios, and QA runs distinct in dashboard views."""

from base64 import b64encode
from datetime import timedelta
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from lumen.config import Settings, get_settings
from lumen.dashboard import live_media
from lumen.dashboard.data import (
    TIMESTAMP_SOURCE_LABELS,
    RunSource,
    format_wall_clock,
    recorded_ml_runs,
    run_source,
)
from lumen.dashboard.demo_data import load_demo_wall_tiles, wall_summary
from lumen.schemas import ModelInfo, RunStatus, TimestampSource
from lumen.storage import Repository, StoredRun
from tests.helpers import UTC_START, make_event, make_manifest

APP_PATH = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
FAKE_MODEL = ModelInfo(name="fake-detector", backend="fake", device="cpu")


@pytest.mark.parametrize(
    ("timestamp_source", "models", "video_path", "expected"),
    [
        (TimestampSource.CLI, [], "media.mp4", RunSource.UNKNOWN),
        (TimestampSource.CLI, [FAKE_MODEL], "lumen-demo.mp4", RunSource.WORKFLOW_TEST),
        (TimestampSource.SYNTHETIC, [FAKE_MODEL], "media.mp4", RunSource.ILLUSTRATIVE),
        (TimestampSource.SYNTHETIC, [ModelInfo(name="yolo11n.pt", backend="ultralytics", device="cpu")],
         "media.mp4", RunSource.RECORDED_REHEARSAL),
        (TimestampSource.CLI, [ModelInfo(name="bytetrack", backend="ultralytics")],
         "media.mp4", RunSource.UNKNOWN),
        (TimestampSource.CLI, [], "live://camera/cam01", RunSource.LIVE),
    ],
)
def test_legacy_provenance_uses_manifest_metadata(timestamp_source, models, video_path, expected):
    manifest = make_manifest().model_copy(update={
        "timestamp_source": timestamp_source, "models": models, "video_path": video_path,
    })
    assert run_source(StoredRun(manifest, Path("."))) is expected


def save_run(repository, root, run_id, *, recorded_ml=False, fake=False, camera="cam01", days=0):
    run_root = root / run_id
    run_root.mkdir()
    (run_root / "annotated.mp4").write_bytes(b"test fixture")
    manifest = make_manifest(
        run_id=run_id, camera_id=camera, recorded_ml=recorded_ml,
        started_at=UTC_START + timedelta(days=days),
    )
    manifest.outputs["annotated_video"] = "annotated.mp4"
    if fake:
        manifest.timestamp_source = TimestampSource.CLI
        manifest.models = [FAKE_MODEL]
    events = (
        [] if recorded_ml else [make_event(
            event_id=f"{run_id}-event", run_id=run_id, camera_id=camera,
            start_timestamp=UTC_START.replace(microsecond=123456),
        )]
    )
    repository.save_run(manifest, run_root, events=events)


def test_camera_wall_filters_before_limiting_and_counts_distinct_cameras(repository, tmp_path):
    save_run(repository, tmp_path, "illustrative", camera="demo-cam", days=8)
    save_run(repository, tmp_path, "webcam-workflow-test", fake=True, days=7)
    save_run(repository, tmp_path, "recorded-a", recorded_ml=True, days=1)
    save_run(repository, tmp_path, "recorded-b", recorded_ml=True)
    _, wall = load_demo_wall_tiles(
        repository, max_tiles=2, recorded_presentation=True,
    )
    assert [tile.run_id for tile in wall] == ["recorded-a", "recorded-b"]
    assert wall_summary(wall) == (1, 2, "Recorded ML analysis")
    _, replay = load_demo_wall_tiles(
        repository, session_path=tmp_path / "missing.json", max_tiles=4,
    )
    assert wall_summary(replay) == (2, 4, "Mixed sources")
    assert wall_summary(replay[:1]) == (1, 1, "Illustrative content")
    assert wall_summary(replay[1:2]) == (1, 1, "Fake-backend workflow test")
    assert len(repository.list_runs()) == 4


def test_operational_default_excludes_running_zero_frame_and_non_recorded_runs(repository, tmp_path):
    save_run(repository, tmp_path, "real", recorded_ml=True)
    save_run(repository, tmp_path, "newer-fake", fake=True, days=1)
    real = repository.get_run("real")
    assert real is not None
    for update in ({"status": RunStatus.RUNNING}, {"processed_frames": 0}):
        other = StoredRun(real.manifest.model_copy(update=update), real.output_dir)
        assert recorded_ml_runs([other]) == []
    assert recorded_ml_runs(repository.list_runs()) == [real]
    assert TIMESTAMP_SOURCE_LABELS[TimestampSource.CONTAINER_METADATA] == "Video file metadata"
    assert format_wall_clock(UTC_START.replace(microsecond=123456)) == "2026-05-01 08:00:00 UTC"


def test_page_selection_is_retained_and_operational_counts_stay_scoped(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    save_run(repository, tmp_path, "recorded-old", recorded_ml=True)
    save_run(repository, tmp_path, "recorded-new", recorded_ml=True, days=1)
    save_run(repository, tmp_path, "fake-test", fake=True, days=2)
    save_run(repository, tmp_path, "illustrative", camera="demo-cam", days=3)
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run()
        assert at.metric[0].value == "0"

        at.switch_page("app_pages/events_review.py").run()
        assert at.selectbox(key="run_selector").value == "recorded-new"
        assert any("No candidate observations were generated" in item.value for item in at.markdown)
        assert any(item.label == "Annotated run video" for item in at.expander)
        at.selectbox(key="run_selector").select("illustrative").run()
        assert any("Illustrative workflow scenario" in item.value for item in at.warning)
        assert any("08:00:00 UTC" in item.value for item in at.markdown)
        assert not any(".123456" in item.value for item in at.markdown)

        at.switch_page("app_pages/analytics_reports.py").run()
        assert at.selectbox(key="analytics_run_selector").value == "recorded-new"
        assert at.metric[0].value == "0"
        at.get("segmented_control")[0].set_value("All recent recorded ML runs").run()
        assert at.metric[0].value == "0"
        at.get("segmented_control")[0].set_value("Selected run").run()
        at.selectbox(key="analytics_run_selector").select("fake-test").run()
        assert any("test processing" in item.value for item in at.warning)
        assert not any("Frame processing latency" in item.value for item in at.subheader)
        assert "Zone entry observation" in at.table[0].value["Rule"].tolist()

        at.switch_page("app_pages/system_health.py").run()
        assert at.selectbox(key="system_health_run_selector").value == "recorded-new"
        at.selectbox(key="system_health_run_selector").select("recorded-old").run()
        at.switch_page("app_pages/events_review.py").run()
        assert at.selectbox(key="run_selector").value == "illustrative"
        at.switch_page("app_pages/system_health.py").run()
        assert at.selectbox(key="system_health_run_selector").value == "recorded-old"
        at.switch_page("app_pages/analytics_reports.py").run()
        assert at.selectbox(key="analytics_run_selector").value == "fake-test"

        at.switch_page("app_pages/live_monitoring.py").run()
        assert any("Live feed unavailable" in item.value for item in at.info)
        assert any(item.value == "Live AI Camera" for item in at.subheader)
        assert not at.selectbox
        assert not at.get("video")
        assert not at.get("iframe")
        assert all("<video" not in item.value and "data-evidence" not in item.value for item in at.html)
        assert any(item.proto.label == "Review historical analyses" for item in at.get("page_link"))

        at.switch_page("app_pages/upload_run.py").run()
        assert not any("Latest run results" in item.value for item in at.subheader)

        at.switch_page("app_pages/zones_workstations.py").run()
        assert any(item.proto.label == "Open Draw Zones" for item in at.get("page_link"))
        assert not at.exception
    finally:
        get_settings.cache_clear()


def test_browser_live_grant_with_unavailable_upstream_keeps_canvas_hidden():
    playwright = pytest.importorskip("playwright.sync_api")
    dashboard = AppTest.from_string(
        'from lumen.dashboard.app_pages.live_monitoring import render_live_feed\n'
        'render_live_feed(("/_lumen/live/test-grant", "test-proof"))'
    ).run()
    (player,) = dashboard.html
    requests = []

    def route_request(route):
        path = route.request.url
        if path.endswith("/"):
            route.fulfill(content_type="text/html", body=player.value)
        elif path.endswith("/test-grant"):
            requests.append(route.request.method)
            route.fulfill(status=204 if route.request.method == "POST" else 502)
        else:
            route.fulfill(status=404)

    with playwright.sync_playwright() as runner, runner.chromium.launch() as browser:
        page = browser.new_page()
        page.route("http://lumen.test/**", route_request)
        page.goto("http://lumen.test/")
        playwright.expect(page.get_by_role("status")).to_contain_text("Live feed unavailable")
        playwright.expect(page.locator("canvas")).to_be_hidden()
        playwright.expect(page.locator("video")).to_have_count(0)
        assert requests == ["POST", "GET"]


@pytest.mark.parametrize(
    ("external_transfer", "enabled", "url", "token", "message"),
    [
        (False, False, "", None, "disabled"),
        (False, True, "http://worker/video", "test-token", "disabled"),
        (True, True, "", "test-token", "worker address"),
        (True, True, "http://worker/video", None, "worker credential"),
        (True, True, "", None, "worker address and worker credential"),
    ],
)
def test_unconfigured_live_camera_has_an_explicit_status(
    monkeypatch, external_transfer, enabled, url, token, message,
):
    settings = Settings(
        _env_file=None,
        demo_mode="normal",
        development_external_transfer=external_transfer,
        dashboard_live_stream_enabled=enabled,
        live_stream_upstream_url=url,
        live_stream_upstream_token=token,
    )
    monkeypatch.setattr(live_media, "get_settings", lambda: settings)
    dashboard = AppTest.from_string(
        "from lumen.dashboard.app_pages.live_monitoring import render_live_feed\n"
        "from lumen.dashboard.live_media import issue_live_media, live_media_configuration_issue\n"
        'render_live_feed(issue_live_media("session"), configuration_issue=live_media_configuration_issue())'
    ).run()
    assert dashboard.info[0].value == "Live feed unavailable"
    assert message in dashboard.caption[0].value
    # The drawing is fine, but no live player may be mounted.
    assert not any("lumen-live-camera" in item.value for item in dashboard.html)


def test_browser_decodes_frames_and_recovers_after_stall():
    playwright = pytest.importorskip("playwright.sync_api")
    dashboard = AppTest.from_string(
        "from lumen.dashboard.app_pages.live_monitoring import render_live_feed\n"
        'render_live_feed(("/_lumen/live/test-grant", "test-proof"))'
    ).run()
    image = BytesIO()
    Image.new("RGB", (12, 8), "red").save(image, format="JPEG")
    jpeg = image.getvalue()
    frame = (
        f"--lumen-frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode()
        + jpeg + b"\r\n"
    )

    with playwright.sync_playwright() as runner, runner.chromium.launch() as browser:
        page = browser.new_page()
        page.route("http://lumen.test/", lambda route: route.fulfill(
            content_type="text/html", body=dashboard.html[0].value,
        ))
        page.add_init_script("""
            window.streamCount = 0;
            window.fetch = async (_url, options) => {
              if (options.method === "POST") return new Response(null, {status: 204});
              return new Response(new ReadableStream({
                start(controller) {
                  window.streamCount += 1;
                  window.pushBytes = encoded => controller.enqueue(
                    Uint8Array.from(atob(encoded), char => char.charCodeAt(0)));
                  options.signal.addEventListener("abort", () => controller.close(), {once: true});
                }
              }), {headers: {"Content-Type": "multipart/x-mixed-replace; boundary=lumen-frame"}});
            };
        """)
        page.goto("http://lumen.test/")
        status = page.get_by_role("status")
        canvas = page.locator("canvas")
        page.wait_for_function("window.streamCount === 1")
        page.evaluate("data => window.pushBytes(data)", b64encode(frame[:30]).decode())
        playwright.expect(canvas).to_be_hidden()
        page.evaluate("data => window.pushBytes(data)", b64encode(frame[30:]).decode())
        playwright.expect(status).to_have_text("Streaming")
        playwright.expect(canvas).to_be_visible()
        assert canvas.evaluate("canvas => [canvas.width, canvas.height]") == [12, 8]
        assert canvas.evaluate("canvas => canvas.getContext('2d').getImageData(0, 0, 1, 1).data[0]") > 200
        playwright.expect(status).to_have_text("Live feed unavailable", timeout=7000)
        playwright.expect(canvas).to_be_hidden()
        page.wait_for_function("window.streamCount === 2")
        page.evaluate("data => window.pushBytes(data)", b64encode(frame).decode())
        playwright.expect(status).to_have_text("Streaming")
        playwright.expect(canvas).to_be_visible()
