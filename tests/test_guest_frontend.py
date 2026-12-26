"""The visitor camera in the browser: its arithmetic, run with Node, and promises in its source."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ASSETS = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/assets"
CAMERA = (ASSETS / "guest-camera.js").read_text(encoding="utf-8")
EFFECTS = (ASSETS / "effects.js").read_text(encoding="utf-8")


def run(script: str):
    """Run ``script`` after guest-quality.js and return what it passes to ``done``."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    source = (
        (ASSETS / "guest-quality.js").read_text(encoding="utf-8")
        + "\nconst { PROFILES, fit, Pacer, AutoQuality, starting, backoff } = globalThis.lumenGuestQuality;"
        + "\nconst done = (value) => console.log(JSON.stringify(value));\n" + script
    )
    result = subprocess.run(
        [node, "-"], input=source, capture_output=True, encoding="utf-8", timeout=30, check=False
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_pictures_keep_their_shape_and_are_never_enlarged() -> None:
    sizes = run(
        "done([[1280,720,'medium'],[720,1280,'medium'],[640,480,'high'],[1920,1080,'low'],"
        "[1080,1920,'high'],[1280,960,'medium'],[2560,720,'medium']].map((c) => fit(...c)))"
    )
    assert sizes == [
        [960, 540], [540, 960], [640, 480], [640, 360], [720, 1280], [720, 540], [960, 270],
    ]


@pytest.mark.parametrize("under_way", [0, 1, 2])
def test_the_total_rate_stays_at_the_profile(under_way: int) -> None:
    taken = run(
        "const pacer = new Pacer(); let taken = 0;"
        f"for (let now = 0; now < 10000; now += 4) if (!pacer.wait(now, 12, {under_way}, 3)) taken += 1;"
        "done(taken)"
    )
    assert 118 <= taken <= 121


def test_no_burst_after_a_pause_and_no_more_than_the_allowed_requests() -> None:
    assert run(
        "const pacer = new Pacer(); pacer.wait(0, 10, 0, 3); let taken = 0;"
        "for (let now = 5000; now < 5500; now += 1) if (!pacer.wait(now, 10, 0, 3)) taken += 1;"
        "done([taken, new Pacer().wait(0, 10, 3, 3) > 0])"
    ) == [6, True]


SIMULATION = """
const auto = new AutoQuality(), log = [];
const live = (from, to, delay, share = 1, failing = false) => {
  let owed = 0;
  for (let now = from; now < to; now += 100) {
    owed += PROFILES[auto.level].fps * share / 10;
    while (owed >= 1) { owed -= 1; auto.result(now, delay); }
    if (failing && now % 1000 === 0) auto.failure(now);
    if (now % 1000 === 0) { const change = auto.decide(now); if (change) log.push([now / 1000, change]); }
  }
};
"""


def test_quality_goes_down_after_seconds_and_up_after_a_long_good_time() -> None:
    log = run(SIMULATION + "live(0, 30000, 900); live(30000, 90000, 80); done(log)")
    down = [item for item in log if item[0] < 30]
    up = [item for item in log if item[0] >= 30]
    assert [level for _, level in down] == ["low"]
    assert 4 <= down[0][0] <= 12
    assert [level for _, level in up] == ["medium", "high"]
    assert up[0][0] >= 42


def test_failures_and_a_low_rate_also_lower_the_quality() -> None:
    assert run(SIMULATION + "live(0, 20000, 80, 1, true); done(log)")[0][1] == "low"
    assert run(SIMULATION + "live(0, 20000, 80, 0.4); done(log)")[0][1] == "low"


def test_quality_does_not_keep_switching() -> None:
    # The connection is fine for medium but not for high, for five minutes.
    changes = run(
        SIMULATION + "for (let now = 0; now < 300000; now += 1000)"
        "live(now, now + 1000, auto.level === 'high' ? 900 : 90); done(log)"
    )
    raised = [when for when, level in changes if level == "high"]
    assert 1 <= len(raised) <= 4
    gaps = [later - before for before, later in zip(raised, raised[1:], strict=False)]
    assert gaps == sorted(gaps)


def test_the_first_seconds_do_not_count() -> None:
    assert run(SIMULATION + "live(0, 4000, 3000, 0.2); live(4000, 9000, 60); done(log)") == []


def test_starting_point_and_backoff() -> None:
    levels, waits = run(
        "done([[starting(undefined), starting({saveData: true}), starting({effectiveType: '3g'}),"
        "starting({effectiveType: '4g'})].map((s) => [s.level, s.highest]),"
        "[1, 2, 3, 4, 5, 6, 20].map((n) => backoff(n, 0.5))])"
    )
    assert levels == [["medium", "high"], ["low", "low"], ["low", "high"], ["medium", "high"]]
    assert waits == [500, 1000, 2000, 4000, 8000, 8000, 8000]


def test_connection_words_come_from_the_network_alone() -> None:
    assert run(
        "const slow = new AutoQuality(); slow.result(0, 2000); slow.trip(40);"
        "const far = new AutoQuality(); far.result(0, 100); far.trip(600);"
        "done([new AutoQuality().connection(0), slow.connection(0), far.connection(0)])"
    ) == [None, "good", "weak"]


def test_the_browser_keeps_no_pictures_and_asks_for_no_sound() -> None:
    for word in ("localStorage", "sessionStorage", "indexedDB", "caches."):
        assert word not in CAMERA
    assert re.findall(r"audio: (\w+)", CAMERA) == ["false"]
    assert "autoplay" not in CAMERA.lower()
    # The camera is opened in two places, and both only follow a click.
    assert CAMERA.count("getUserMedia({") == 1
    # The proof stays out of addresses.
    assert "dataset.proof" not in re.search(r"fetch\(`([^`]*)`", CAMERA).group(1)


def test_counting_goes_on_after_a_pause() -> None:
    # Lumen drops pictures with an old number. Starting at zero again would stop all results.
    assert "mine.frame = mine.shown = view.frame;" in CAMERA


def test_every_reason_has_its_own_words() -> None:
    reasons = set(re.findall(r"^    (\w+): \[\"", CAMERA.split("const REASONS")[1].split("};")[0], re.M))
    assert reasons >= {
        "expired", "idle", "training", "live", "disabled", "admin", "failed", "moved", "signed_out",
        "full", "busy", "too_many", "unavailable", "ended",
    }
    errors = CAMERA.split("const CAMERA_ERRORS")[1].split("};")[0]
    for name in ("NotAllowedError", "NotFoundError", "NotReadableError", "OverconstrainedError"):
        assert name in errors


def test_decorations_rest_while_a_camera_is_on() -> None:
    assert 'dataset.lumenCamera = "on"' in CAMERA
    assert 'dataset.lumenCamera === "on"' in EFFECTS
    assert "#lumen-live-camera canvas:not([hidden])" in EFFECTS
    assert 'calm.addEventListener?.("change"' in EFFECTS
