"""The installed app keeps only public files, never a page or data of Lumen, and can be removed everywhere again."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image
from starlette.applications import Starlette
from starlette.testclient import TestClient

from lumen.config import Settings, get_settings
from lumen.dashboard import app_install
from lumen.dashboard.registry import PAGES

FOLDER = Path(app_install.__file__).parent / "assets/app"
NODE = shutil.which("node")


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(app_install, "_enabled", False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def client():
    with TestClient(Starlette(routes=app_install.app_install_routes())) as found:
        yield found


def switch_off(monkeypatch) -> None:
    monkeypatch.setenv("LUMEN_APP_INSTALL", "false")
    get_settings.cache_clear()


def test_the_manifest_and_every_file_it_names(client) -> None:
    answer = client.get("/_lumen/app/manifest.webmanifest")
    assert answer.headers["content-type"] == "application/manifest+json" and answer.headers["cache-control"] == "no-cache"
    manifest = answer.json()
    assert (manifest["start_url"], manifest["scope"], manifest["display"]) == ("/", "/", "standalone")
    assert {icon["purpose"] for icon in manifest["icons"]} == {"any", "maskable"}
    for icon in manifest["icons"]:
        picture = client.get(icon["src"])
        assert picture.status_code == 200 and "immutable" in picture.headers["cache-control"]
        size = Image.open(io.BytesIO(picture.content)).size
        assert icon["sizes"] == f"{size[0]}x{size[1]}"
    # The mark stays inside the part that every phone shows.
    mask = Image.open(FOLDER / "icon-maskable-512.png").convert("RGB")
    blue = mask.getpixel((1, 1))
    outside = [mask.getpixel((x, y)) for x in range(0, 512, 8) for y in range(0, 512, 8) if (x - 256) ** 2 + (y - 256) ** 2 > 205 ** 2]
    assert set(outside) == {blue}


def test_only_the_listed_files_are_served(client) -> None:
    good = f"/_lumen/app/{app_install.version()}"
    assert client.get(f"{good}/offline.html").status_code == 200
    for path in (f"{good}/install.js", f"{good}/worker.js/x", "/_lumen/app/older/offline.html", f"{good}/..%2f..%2fapp.py", "/_lumen/app/x"):
        assert client.get(path).status_code == 404, path


def test_the_offline_page_says_nothing_about_the_site(client) -> None:
    text = client.get(f"/_lumen/app/{app_install.version()}/offline.html").text
    assert "No connection" in text and "لا يوجد اتصال" in text
    assert "http" not in text and "fetch(" not in text


def test_the_worker_keeps_two_public_files(client) -> None:
    answer = client.get("/_lumen/app/worker.js")
    assert answer.headers["service-worker-allowed"] == "/" and answer.headers["cache-control"] == "no-cache"
    config = json.loads(answer.text.split("\n", 1)[0].removeprefix("const CONFIG = ").removesuffix(";"))
    assert [name.rsplit("/", 1)[-1] for name in config["files"]] == ["offline.html", "icon-192.png"]
    assert set(config["pages"]) >= {"/", *(f"/{page.slug}" for page in PAGES)}
    assert not any(name.startswith("/_") for name in config["pages"])


def test_another_version_has_another_name(monkeypatch, tmp_path) -> None:
    before = app_install.version()
    copy = tmp_path / "app"
    shutil.copytree(FOLDER, copy)
    (copy / "offline.html").write_text("new", encoding="utf-8")
    monkeypatch.setattr(app_install, "_FOLDER", copy)
    app_install.version.cache_clear()
    try:
        assert app_install.version() != before
    finally:
        app_install.version.cache_clear()


def test_switched_off_it_removes_itself(client, monkeypatch) -> None:
    switch_off(monkeypatch)
    assert client.get("/_lumen/app/manifest.webmanifest").status_code == 404
    assert client.get(f"/_lumen/app/{app_install.version()}/icon-192.png").status_code == 404
    worker = client.get("/_lumen/app/worker.js")
    assert worker.status_code == 200 and '"active": false' in worker.text and "unregister()" in worker.text


def test_a_plain_streamlit_run_has_none_of_it(monkeypatch) -> None:
    drawn = []
    monkeypatch.setattr(app_install.st, "html", lambda text, **_: drawn.append(text))
    app_install.render_app_install()
    app_install.render_install_help()
    assert drawn == []
    app_install.app_install_routes()
    app_install.render_app_install()
    app_install.render_install_help()
    assert len(drawn) == 2 and "/_lumen/app/worker.js" in drawn[0]
    switch_off(monkeypatch)
    app_install.render_install_help()
    assert len(drawn) == 2 and Settings.model_fields["app_install"].default is True


HARNESS = r"""
// A small stand-in for a browser: caches, network, and the events a worker gets.
const kept = new Map(); const handlers = {}; let online = true; let status = 200; const asked = []; let removed = false;
class Req { constructor(url, options = {}) { Object.assign(this, { method: "GET", mode: "cors" }, options); this.url = new URL(url, "https://lumen.test").href; } }
class Res { constructor(body, code = 200) { this.body = body; this.status = code; this.ok = code < 300; } static error() { return new Res("error", 0); } }
globalThis.Request = Req; globalThis.Response = Res;
globalThis.fetch = async (request) => { asked.push(request.url); if (!online) throw new TypeError("offline"); return new Res("from the server", status); };
globalThis.caches = {
  open: async (name) => { if (!kept.has(name)) kept.set(name, new Map()); const own = kept.get(name);
    return { addAll: async (items) => { for (const item of items) own.set(new URL(item.url).pathname, await fetch(item)); } }; },
  keys: async () => [...kept.keys()], delete: async (name) => kept.delete(name),
  match: async (path, { cacheName }) => kept.get(cacheName)?.get(path) };
globalThis.self = { addEventListener: (name, run) => { handlers[name] = run; }, skipWaiting: async () => {}, location: { origin: "https://lumen.test" },
  clients: { claim: async () => {} }, registration: { unregister: async () => { removed = true; } } };
const send = async (name) => { let wait; handlers[name]({ waitUntil: (work) => { wait = work; } }); await wait; };
const open = async (url, options = {}) => { let answer; handlers.fetch({ request: new Req(url, { mode: "navigate", ...options }), respondWith: (work) => { answer = work; } });
  return answer === undefined ? "untouched" : (await answer).body; };
"""


@pytest.mark.skipif(NODE is None, reason="needs Node.js")
@pytest.mark.parametrize("active", [True, False])
def test_what_the_worker_does(active, tmp_path) -> None:
    script = HARNESS + app_install.service_worker(active) + r"""
(async () => {
  kept.set("lumen-app-older", new Map()); kept.set("something-else", new Map());
  await send("install"); await send("activate");
  const out = { names: [...kept.keys()], removed };
  const url = "https://lumen.test/events-review";
  out.online = await open(url);
  online = false;
  out.offline = (await open(url)) === "from the server" ? "offline page" : await open(url);
  out.untouched = [];
  for (const [address, options] of [
    ["https://lumen.test/_stcore/stream", {}], ["https://lumen.test/_lumen/evidence/a/b", {}], ["https://lumen.test/media/x.pdf", {}],
    ["https://lumen.test/health", {}], ["https://other.test/", {}], [url, { mode: "cors" }], [url, { method: "POST" }], [url, { mode: "no-cors" }]]) {
    out.untouched.push(await open(address, options));
  }
  online = true; status = 530;
  out.tunnel = await open(url) === "from the server" ? "offline page" : "other";
  out.kept = [...kept.values()].flatMap((own) => [...own.keys()]);
  console.log(JSON.stringify(out));
})();
"""
    path = tmp_path / "worker.cjs"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run([NODE, str(path)], capture_output=True, text=True, encoding="utf-8", timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["untouched"] == ["untouched"] * 8
    if active:
        name = f"lumen-app-{app_install.version()}"
        assert set(out["names"]) == {name, "something-else"} and not out["removed"]
        assert (out["online"], out["offline"], out["tunnel"]) == ("from the server", "offline page", "offline page")
        assert {item.rsplit("/", 1)[-1] for item in out["kept"]} == {"offline.html", "icon-192.png"}
    else:
        assert out["names"] == ["something-else"] and out["removed"] and out["online"] == "untouched"
