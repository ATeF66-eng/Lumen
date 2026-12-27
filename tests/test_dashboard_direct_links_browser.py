"""Opt-in Chromium checks against the isolated HTTPS Compose review environment."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import pytest


@pytest.fixture(scope="module")
def review():
    origin = os.getenv("LUMEN_REVIEW_DASHBOARD_URL")
    if not origin:
        pytest.skip("Set LUMEN_REVIEW_DASHBOARD_URL to run HTTPS browser integration checks")
    assert urlsplit(origin).scheme == "https"
    playwright = pytest.importorskip("playwright.sync_api")
    credentials = json.loads(os.environ["LUMEN_REVIEW_ACCOUNTS"])
    spki = os.getenv("LUMEN_REVIEW_CERT_SPKI")
    arguments = [f"--ignore-certificate-errors-spki-list={spki}"] if spki else []
    with playwright.sync_playwright() as runner:
        browser = runner.chromium.launch(args=arguments)
        print(f"Chromium {browser.version}")
        yield browser, origin.rstrip("/"), credentials, playwright.expect
        browser.close()


def _sign_in(page, username: str, password: str) -> None:
    page.get_by_label("Username or email").fill(username)
    page.get_by_label("Password", exact=True).fill(password)
    page.get_by_role("button", name="Sign in", exact=True).click()


def _capture(page, name: str) -> None:
    directory = os.getenv("LUMEN_REVIEW_SCREENSHOTS")
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=path / f"{name}.png", animations="disabled")


@pytest.mark.parametrize(
    ("role", "width", "height"),
    [("admin", 1440, 900), ("operator", 1366, 768), ("admin", 1024, 768), ("viewer", 1024, 768)],
)
def test_overview_review_workspace(review, role, width, height):
    browser, origin, credentials, expect = review
    page = browser.new_page(viewport={"width": width, "height": height})
    prefix = f"{width}x{height}-{role}"
    try:
        assert page.goto(origin).status == 200
        _sign_in(page, *credentials[role])
        expect(page.get_by_role("heading", name="Overview", exact=True)).to_be_visible()
        expect(page.get_by_text("Recorded video sources analyzed")).to_be_visible()
        review_link = page.get_by_role("button", name="Open Events & Review", exact=True)
        expect(review_link).to_be_in_viewport()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        _capture(page, f"{prefix}-overview")

        review_link.click()
        expect(page).to_have_url(f"{origin}/events-review")
        expect(page.get_by_role("heading", name="Events & Review", exact=True)).to_be_visible()
        page.get_by_role("combobox", name="Analysis to review").click()
        page.get_by_role("option", name="Illustrative workflow scenario", exact=False).first.click()
        expect(page.get_by_text("fake-backend demonstration", exact=False)).to_be_visible()
        expect(page.get_by_role("heading", name="Selected run summary")).to_be_visible()
        expect(page.get_by_role("heading", name="Candidate events")).to_be_visible()
        expect(page.get_by_role("heading", name="Unexpected workstation absence")).to_be_visible()
        expect(page.get_by_text("Camera: demo-cam · Location: Assembly station A")).to_be_visible()
        expect(page.get_by_text("Automated observation — pending human review")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        _capture(page, f"{prefix}-events")
        page.locator(".st-key-events-card").evaluate(
            "(panel) => panel.scrollIntoView({block: 'start'})"
        )
        queue_table = page.locator(".st-key-events_table table")
        expect(queue_table.get_by_role("columnheader", name="Confidence")).to_be_visible()
        assert queue_table.evaluate("table => table.scrollWidth <= table.parentElement.clientWidth")
        _capture(page, f"{prefix}-queue")

        expect(page.get_by_text("Observed at 2026-01-01 08:00:16 UTC")).to_be_visible()
        page.wait_for_function(
            """() => document.querySelector('.st-key-evidence-card video')?.readyState >= 2"""
        )
        expect(page.get_by_role("heading", name="Audit history")).to_be_visible()
        technical = page.locator("details").filter(has_text="Technical & pipeline details")
        expect(technical).to_have_count(0)
        if role == "viewer":
            expect(page.get_by_text("Read-only access", exact=False)).to_be_visible()
            expect(page.get_by_role("button", name="Confirm", exact=True)).to_have_count(0)
            expect(page.get_by_label("Review note (required)")).to_have_count(0)
        else:
            for label in ("Confirm", "Dismiss", "Uncertain"):
                button = page.get_by_role("button", name=label, exact=True)
                expect(button).to_be_visible()
                assert button.evaluate(
                    """button => {
                        const range = document.createRange();
                        range.selectNodeContents(button);
                        const text = range.getBoundingClientRect();
                        const box = button.getBoundingClientRect();
                        return text.left >= box.left && text.right <= box.right;
                    }"""
                )
            page.get_by_role("button", name="Confirm", exact=True).click()
            expect(page.get_by_text("Enter a non-empty rationale", exact=False)).to_be_visible()
            expect(page.get_by_role("heading", name="Unexpected workstation absence")).to_be_visible()

        page.locator(".st-key-evidence-card").evaluate(
            "(panel) => panel.scrollIntoView({block: 'start'})"
        )
        _capture(page, f"{prefix}-workspace")

    finally:
        page.close()


def test_review_opens_a_specific_illustrative_observation(review):
    browser, origin, credentials, expect = review
    page = browser.new_page(viewport={"width": 1024, "height": 768})
    try:
        assert page.goto(f"{origin}/events-review").status == 200
        _sign_in(page, *credentials["admin"])
        page.get_by_role("combobox", name="Analysis to review").click()
        page.get_by_role("option", name="Illustrative workflow scenario", exact=False).first.click()
        control = page.get_by_role("combobox", name="Select observation")
        expect(control).to_have_value(
            "1. Unexpected workstation absence · Assembly station A · 08:00:16 UTC"
        )
        control.click()
        page.get_by_role("option", name="Possible phone use", exact=False).click()
        expect(control).to_have_value("2. Possible phone use · Location not recorded · 08:00:08 UTC")
        expect(page.get_by_role("heading", name="Possible phone use", exact=True)).to_be_visible()
        expect(page.get_by_text("Camera: demo-cam · Location: Location not recorded")).to_be_visible()
        _capture(page, "1024x768-admin-phone-observation")
    finally:
        page.close()


@pytest.mark.parametrize(
    ("slug", "title", "width", "height", "sidebar", "columns"),
    [
        pytest.param(
            slug,
            title,
            width,
            height,
            sidebar,
            columns,
            id=f"{slug}-{width}x{height}-{sidebar}",
        )
        for slug, title in [
            ("demo-camera-wall", "Camera Wall"),
            ("detection-tracking", "Detection & Tracking"),
        ]
        for width, height, sidebar, columns in [
            (1024, 768, "expanded", 2),
            (1024, 768, "collapsed", 4),
            (1366, 768, "expanded", 4),
            (1440, 900, "expanded", 4),
            (390, 844, "collapsed", 1),
        ]
    ]
    + [
        ("system-health", "System Health", 1024, 768, "expanded", 2),
    ],
)
def test_responsive_kpi_rows(review, slug, title, width, height, sidebar, columns):
    browser, origin, credentials, expect = review
    page = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="reduce")
    try:
        assert page.goto(f"{origin}/{slug}").status == 200
        _sign_in(page, *credentials["viewer"])
        expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible()
        collapse = page.get_by_role("button", name="Collapse sidebar")
        expand = page.get_by_role("button", name="Expand sidebar")
        if sidebar == "collapsed" and collapse.is_visible():
            collapse.click()
        expect(expand if sidebar == "collapsed" else collapse).to_be_visible()

        row = page.locator(
            '[data-testid="stElementContainer"]:has(.lumen-kpi-row-marker)'
            ' + [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"]'
        )
        values = row.get_by_test_id("stMetricValue")
        expect(values).to_have_count(4)
        page.evaluate("document.fonts.ready")
        # Wait for Streamlit's sidebar animation to finish moving the KPI row.
        page.wait_for_function(
            """() => document.getAnimations().every(animation =>
                animation.playState !== 'running' || !Number.isFinite(animation.effect?.getTiming().iterations)
            )"""
        )
        metrics = row.evaluate(
            """row => {
                const box = element => element.getBoundingClientRect().toJSON();
                const cards = Array.from(row.children, box);
                const text = [...row.querySelectorAll(
                    '[data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] p, .stMarkdownBadge'
                )].map(element => {
                    const card = element.closest('[data-testid="stColumn"]');
                    const range = document.createRange();
                    range.selectNodeContents(element);
                    if (element.matches('.stMarkdownBadge')) {
                        // The decorative icon has different font metrics than the badge label.
                        range.selectNodeContents(element.lastChild);
                    }
                    return {
                        text: range.toString().trim(),
                        box: box(element),
                        card: box(card),
                        fragments: Array.from(range.getClientRects(), rect => rect.toJSON()),
                        overflow: getComputedStyle(element).textOverflow,
                        parentOverflow: getComputedStyle(element.parentElement).textOverflow,
                    };
                });
                const valueStyle = getComputedStyle(row.querySelector('[data-testid="stMetricValue"]'));
                return {
                    row: box(row), cards, text,
                    containerType: getComputedStyle(row.parentElement).containerType,
                    fontSize: valueStyle.fontSize,
                    fontWeight: valueStyle.fontWeight,
                };
            }"""
        )
        assert metrics["containerType"] == "inline-size"
        assert metrics["fontSize"] == "30px"
        assert metrics["fontWeight"] == "800"
        row_box = metrics["row"]
        cards = metrics["cards"]
        assert len({round(card["x"]) for card in cards}) == columns, metrics
        assert len({round(card["y"]) for card in cards}) == 4 // columns, metrics
        assert [(round(card["top"]), card["left"]) for card in cards] == sorted(
            (round(card["top"]), card["left"]) for card in cards
        )
        assert all(
            row_box["left"] - 1 <= card["left"] < card["right"] <= row_box["right"] + 1
            for card in cards
        )
        for index, card in enumerate(cards):
            for other in cards[index + 1 :]:
                assert card["right"] <= other["left"] + 1 or card["bottom"] <= other["top"] + 1
        assert len(metrics["text"]) >= 8
        for item in metrics["text"]:
            assert item["text"] and item["fragments"]
            assert "ellipsis" not in (item["overflow"], item["parentOverflow"]), item
            for fragment in item["fragments"]:
                for bounds in (item["box"], item["card"]):
                    assert (
                        bounds["left"] - 1 <= fragment["left"] < fragment["right"] <= bounds["right"] + 1
                    ), item
                    assert (
                        bounds["top"] - 1 <= fragment["top"] < fragment["bottom"] <= bounds["bottom"] + 1
                    ), item

        if slug == "demo-camera-wall":
            expect(row.get_by_text("Recorded ML analysis", exact=True)).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.get_by_test_id("stMain").evaluate("main => main.scrollWidth <= main.clientWidth")
        print(
            f"{slug} {width}x{height} {sidebar}: {columns} columns, "
            f"row {row_box['width']:g}px, cards {cards[0]['width']:g}px, "
            f"values {values.all_text_contents()}"
        )
        row.evaluate("(row) => row.scrollIntoView({block: 'center', behavior: 'instant'})")
        _capture(page, f"{width}x{height}-{sidebar}-{slug}-kpi")
    finally:
        page.close()


def test_live_monitoring_shows_the_camera_and_then_the_alerts(review):
    """This page has no row of numbers: the camera comes first, and the alerts below it."""
    browser, origin, credentials, expect = review
    page = browser.new_page(viewport={"width": 1024, "height": 768}, reduced_motion="reduce")
    try:
        assert page.goto(f"{origin}/live-monitoring").status == 200
        _sign_in(page, *credentials["viewer"])
        expect(page.get_by_role("heading", name="Live Monitoring", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name="Collapse sidebar")).to_be_visible()
        camera = page.locator(".st-key-live_monitoring_camera")
        alerts = page.locator(".st-key-live_safety_alerts")
        expect(camera.get_by_role("heading", name="Live AI Camera", exact=True)).to_be_visible()
        expect(alerts.get_by_role("heading", name="Live safety alerts", exact=True)).to_be_visible()
        _settled(page)
        expect(page.get_by_test_id("stMetric")).to_have_count(0)

        first, second = camera.bounding_box(), alerts.bounding_box()
        main = page.get_by_test_id("stMain").bounding_box()
        assert first and second and main
        assert first["y"] + first["height"] <= second["y"] + 1
        for box in (first, second):
            assert main["x"] - 1 <= box["x"] and box["x"] + box["width"] <= main["x"] + main["width"] + 1
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.get_by_test_id("stMain").evaluate("main => main.scrollWidth <= main.clientWidth")
        _capture(page, "1024x768-expanded-live-monitoring")
    finally:
        page.close()


@pytest.mark.parametrize("language", ["English", "العربية"])
@pytest.mark.parametrize("width", [360, 390])
def test_the_menu_can_be_closed_on_a_phone(review, width, language):
    """The search and the theme button are in the same corner. They must not lie over the button that closes the menu."""
    browser, origin, credentials, expect = review
    page = browser.new_page(viewport={"width": width, "height": 844}, reduced_motion="reduce")
    try:
        page.goto(origin)
        _sign_in(page, *credentials["viewer"])
        menu, close = page.get_by_test_id("stSidebar"), page.get_by_test_id("stSidebarCollapseButton").get_by_role("button")
        for wanted in (language, "English"):
            # The menu closes by itself when the page after the sign-in arrives, so that has to be over.
            expect(page.get_by_test_id("stExpandSidebarButton")).to_be_visible()
            _settled(page)
            page.get_by_test_id("stExpandSidebarButton").click()
            expect(close).to_be_visible()
            menu.get_by_text(wanted, exact=True).click()
            expect(page.locator(".stApp")).to_have_css("direction", "ltr" if wanted == "English" else "rtl")
            _settled(page)
            # The languages are at the end of the menu, and the button is at its top.
            close.scroll_into_view_if_needed()
            covered = close.evaluate("""button => {
                const box = button.getBoundingClientRect();
                return [[.5, .5], [.1, .5], [.9, .5]].some(([x, y]) => !button.contains(
                    document.elementFromPoint(box.x + box.width * x, box.y + box.height * y)));
            }""")
            assert not covered
            close.click()
            expect(page.get_by_test_id("stExpandSidebarButton")).to_be_visible()
            # With the menu closed they work again.
            page.locator(".st-key-lumen_palette button:visible").click(trial=True)
            page.locator(".lumen-theme-switch").click(trial=True)
    finally:
        page.close()


def _settled(page) -> None:
    """Wait until Streamlit is done and the page kept its height for half a second."""
    page.wait_for_function(
        """async () => {
            const main = document.querySelector('[data-testid="stMain"]');
            const before = main.scrollHeight;
            await new Promise(done => setTimeout(done, 500));
            return !document.querySelector('[data-testid="stStatusWidget"]') && main.scrollHeight === before;
        }"""
    )


def _sample_fullscreen_frame(frame):
    return frame.evaluate(
        """async frame => {
            const samples = [];
            const start = performance.now();
            do {
                await new Promise(requestAnimationFrame);
                const { x, y, width, height } = frame.getBoundingClientRect();
                samples.push({
                    position: getComputedStyle(frame).position,
                    x, y, width, height, viewportWidth: innerWidth, viewportHeight: innerHeight,
                });
            } while (samples.length < 12 || performance.now() - start < 300);
            return samples;
        }"""
    )


@pytest.mark.parametrize(
    ("width", "height", "motion"),
    [
        (1440, 900, "no-preference"),
        (1366, 768, "no-preference"),
        (1024, 768, "no-preference"),
        (1024, 768, "reduce"),
    ],
)
def test_analytics_fullscreen_stays_viewport_sized(review, width, height, motion):
    browser, origin, credentials, expect = review
    page = browser.new_page(viewport={"width": width, "height": height}, reduced_motion=motion)
    try:
        assert page.goto(f"{origin}/analytics-reports").status == 200
        _sign_in(page, *credentials["viewer"])
        heading = page.get_by_role("heading", name="Analytics & Reports", exact=True)
        expect(heading).to_be_visible()
        run_picker = page.get_by_role("combobox", name="Analysis", exact=True)
        assert page.evaluate(
            "(motion) => matchMedia(`(prefers-reduced-motion: ${motion})`).matches", motion
        )

        for name, source in (
            ("distribution", "Illustrative workflow scenario"),
            ("timeline", "Illustrative workflow scenario"),
            ("latency", "Recorded ML analysis"),
        ):
            # The list closes when the page scrolls, so scroll first and open it then, as a person does.
            run_picker.scroll_into_view_if_needed()
            _settled(page)
            run_picker.click()
            page.get_by_role("option", name=source, exact=False).first.click()
            expect(run_picker).to_have_value(re.compile(source))
            panel = page.locator(f".st-key-analytics_{name}_panel")
            frame = panel.get_by_test_id("stFullScreenFrame")
            expect(frame).to_be_visible()
            # The choice above draws the page again. Whatever moves until then would move the panel under the header.
            _settled(page)
            panel.evaluate("(panel) => panel.scrollIntoView({block: 'center', behavior: 'instant'})")
            # The pointer still is where the choice was made, which can be on the panel now. At rest means without it.
            page.mouse.move(1, height - 1)
            page.wait_for_timeout(400)
            rest_shadow = panel.evaluate("panel => getComputedStyle(panel).boxShadow")
            frame.hover()
            if motion == "no-preference":
                expect(panel).not_to_have_css("box-shadow", rest_shadow)
            else:
                expect(panel).to_have_css("animation-name", "none")
                expect(panel).to_have_css("transition-property", "none")

            original_box = panel.bounding_box()
            original_frame = frame.bounding_box()
            assert original_box and original_frame
            left_space = original_box["x"]
            right_edge = left_space + original_box["width"]
            outside_x = 1 if left_space >= width - right_edge else width - 2
            assert outside_x < left_space or outside_x > right_edge

            # The bar with the button slides in for a quarter of a second after the pointer arrived.
            expect(frame.get_by_test_id("stElementToolbar")).to_have_css("opacity", "1")
            page.wait_for_timeout(200)
            frame.get_by_role("button", name="Fullscreen:", exact=False).click()
            opened = _sample_fullscreen_frame(frame)
            page.mouse.move(outside_x, height // 2)
            moved = _sample_fullscreen_frame(frame)
            for phase, samples in (("opened", opened), ("pointer moved", moved)):
                for sample in samples:
                    assert sample["position"] == "fixed", (name, phase, sample)
                    actual = (sample["x"], sample["y"], sample["width"], sample["height"])
                    viewport = (0, 0, sample["viewportWidth"], sample["viewportHeight"])
                    assert actual == pytest.approx(viewport, abs=1), (name, phase, sample)

            _capture(page, f"{width}x{height}-{motion}-{name}-fullscreen")
            page.keyboard.press("Escape")
            expect(frame).not_to_have_css("position", "fixed")
            expect(frame).to_be_in_viewport()
            restored = frame.bounding_box()
            assert restored
            for dimension in ("width", "height"):
                assert restored[dimension] == pytest.approx(original_frame[dimension], abs=1), name
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            print(f"{width}x{height} {motion} {name}: viewport-sized and restored after Escape")

        expect(heading).to_be_visible()
        heading.scroll_into_view_if_needed()
        _capture(page, f"{width}x{height}-{motion}-analytics")
    finally:
        page.close()


@pytest.mark.parametrize(
    ("role", "slug", "title", "permitted"),
    [
        ("admin", "events-review", "Events & Review", True),
        ("admin", "upload-run", "Upload & Run", True),
        ("operator", "analytics-reports", "Analytics & Reports", True),
        ("operator", "draw-zones", "Draw Zones", False),
        ("viewer", "settings-access", "Settings & Access", True),
        ("viewer", "upload-run", "Upload & Run", False),
    ],
)
def test_direct_link_login_and_page_permissions(review, role, slug, title, permitted):
    browser, origin, credentials, expect = review
    destination = f"{origin}/{slug}"
    page = browser.new_page()
    try:
        network = []
        handshakes = []
        page.on(
            "response",
            lambda response: (
                network.append((urlsplit(response.url).path, response.status))
                if response.url.startswith(f"{origin}/")
                else None
            ),
        )
        cdp = page.context.new_cdp_session(page)
        cdp.send("Network.enable")
        cdp.on(
            "Network.webSocketHandshakeResponseReceived",
            lambda event: handshakes.append(event["response"]["status"]),
        )
        cdp.on(
            "Network.webSocketCreated",
            lambda event: network.append((urlsplit(event["url"]).path, "WebSocket")),
        )
        assert page.goto(destination).status == 200
        expect(page.get_by_label("Username or email")).to_be_visible()
        heading = page.get_by_role("heading", name=title, exact=True)
        expect(heading).to_have_count(0)
        expect(page.get_by_role("button", name="Sign out")).to_have_count(0)
        expect(page).to_have_url(destination)
        _capture(page, f"{role}-{slug}-login")

        if role == "admin" and slug == "events-review":
            _sign_in(page, "invalid-direct-link-user", "invalid-password")
            expect(page.get_by_text("invalid username or password")).to_be_visible()
            expect(page).to_have_url(destination)
            expect(heading).to_have_count(0)
            _capture(page, "admin-events-review-invalid")

        _sign_in(page, *credentials[role])
        expect(page.get_by_role("button", name="Sign out")).to_be_visible()
        expect(page).to_have_url(destination)
        if permitted:
            expect(heading).to_be_visible()
        else:
            expect(page.get_by_text(f"Access denied: role {role}", exact=False)).to_be_visible()
            expect(heading).to_have_count(0)
        _capture(page, f"{role}-{slug}-{'permitted' if permitted else 'denied'}")
        assert ("/_stcore/health", 200) in network
        assert ("/_stcore/host-config", 200) in network
        assert ("/_stcore/stream", "WebSocket") in network
        assert 101 in handshakes
        assert all(path.startswith("/_stcore/") for path, _ in network if "/_stcore/" in path)
        assert any(path.startswith("/static/js/") and status == 200 for path, status in network)
        print(
            f"{role} {slug}: 200, root probes 200, WebSocket 101, "
            f"{'permitted' if permitted else 'RBAC denial'}"
        )

        page.get_by_role("button", name="Sign out").click()
        expect(page.get_by_label("Username or email")).to_be_visible()
        expect(heading).to_have_count(0)
        page.goto(destination)
        expect(page.get_by_label("Username or email")).to_be_visible()
        expect(heading).to_have_count(0)
    finally:
        page.context.close()


@pytest.mark.parametrize(
    ("path", "next_value"),
    [
        ("/", None),
        ("/unknown-review-page", None),
        ("/", "/unknown-review-page"),
        ("/", "https://example.invalid/events-review"),
        ("/", "//example.invalid/events-review"),
        ("/", "/events-review/../settings-access"),
    ],
)
def test_missing_or_unrecognized_destination_uses_overview(review, path, next_value):
    browser, origin, credentials, expect = review
    page = browser.new_page()
    try:
        query = f"?{urlencode({'next': next_value})}" if next_value else ""
        assert page.goto(f"{origin}{path}{query}").status == 200
        expect(page.get_by_label("Username or email")).to_be_visible()
        if path != "/":
            notice = page.get_by_role("dialog")
            expect(notice.get_by_text("Page not found", exact=True)).to_be_visible()
            assert urlsplit(page.url).path == "/"
            _capture(page, "unknown-page-fallback")
            page.keyboard.press("Escape")
            expect(notice).to_have_count(0)
        _sign_in(page, *credentials["admin"])
        expect(page.get_by_role("heading", name="Overview", exact=True)).to_be_visible()
        assert urlsplit(page.url).netloc == urlsplit(origin).netloc
        assert urlsplit(page.url).path == "/"
        if path == "/" and next_value is None:
            _capture(page, "overview")
            page.get_by_role("link", name="Analytics & Reports", exact=True).click()
            expect(
                page.get_by_role("heading", name="Analytics & Reports", exact=True)
            ).to_be_visible()
            expect(page).to_have_url(f"{origin}/analytics-reports")
        page.get_by_role("button", name="Sign out").click()
        expect(page.get_by_label("Username or email")).to_be_visible()
    finally:
        page.context.close()


def test_nested_probes_and_api_routing(review):
    browser, origin, credentials, _ = review
    api_origin = os.environ["LUMEN_REVIEW_API_URL"].rstrip("/")
    assert urlsplit(api_origin).scheme == "https"
    context = browser.new_context()
    try:
        for endpoint in ("health", "host-config"):
            root = context.request.get(f"{origin}/_stcore/{endpoint}")
            assert root.status == 200
            alias = context.request.get(
                f"{origin}/events-review/_stcore/{endpoint}", max_redirects=0
            )
            assert alias.status == 307
            assert alias.headers["location"] == f"/_stcore/{endpoint}"
            nested = context.request.get(f"{origin}/events-review/_stcore/{endpoint}")
            assert (nested.status, nested.body()) == (200, root.body())
        assert context.request.get(f"{origin}/unregistered/_stcore/health").status == 404
        assert context.request.get(f"{api_origin}/health").status == 200
        assert context.request.get(f"{api_origin}/runs").status == 401
        username, password = credentials["viewer"]
        login = context.request.post(
            f"{api_origin}/auth/login", data={"username": username, "password": password}
        )
        assert login.status == 200
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        assert context.request.get(f"{api_origin}/runs", headers=headers).status == 200
        assert context.request.post(f"{api_origin}/auth/logout", headers=headers).ok
        assert context.request.get(f"{api_origin}/runs", headers=headers).status == 401
        print("Nested probes: 307 to root, then 200. API: health 200, runs 401/200/401.")
    finally:
        context.close()
