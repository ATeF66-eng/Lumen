"""Self-contained HTML/JS multi-tile Camera Wall builder (D1)."""

from __future__ import annotations

import html
import json
from datetime import datetime
from typing import Any

from lumen.dashboard.data import event_display_title
from lumen.dashboard.demo_data import DemoWallTile
from lumen.dashboard.theme import DARK_COLORS, LIGHT_COLORS, color_custom_properties


def _safe_json_script(payload: Any) -> str:
    """Serialize JSON for inline ``<script>`` safely without closing tag injection."""
    return json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")


def build_camera_wall_html(
    tiles: list[DemoWallTile],
    media_urls: dict[str, str],
    *,
    timeline_start: datetime | None,
    loop_duration_s: float,
    columns: int = 2,
    initial_speed: float = 1.0,
    media_proofs: dict[str, str] | None = None,
) -> str:
    """Build Brand-Kit styled HTML/JS markup for the 2-6 tile synchronized Camera Wall."""
    proofs = media_proofs or {}
    replay_label = "SIMULATED / DEMO REPLAY" if timeline_start else "Recorded playback"
    tile_label = "Demo replay" if timeline_start else "Recording"
    tile_specs = [
        {
            "camera_id": tile.camera_id,
            "display_name": tile.display_name,
            "area": tile.area,
            "run_id": tile.run_id,
            "media_url": media_urls.get(tile.run_id, ""),
            "media_proof": proofs.get(tile.run_id),
            "offset_s": tile.offset_s,
            "loop_length_s": tile.loop_length_s,
            "used_synthetic_fallback": tile.used_synthetic_fallback,
            "people": [[round(t, 2), n] for t, n in tile.people_timeline],
            "events": [
                {
                    "id": item.event.event_id,
                    "type": event_display_title(item.event.event_type),
                    "severity": item.severity,
                    "start_s": round(item.event.start_video_time_s, 2),
                    "end_s": round(item.event.end_video_time_s, 2),
                    "zone": item.event.zone_id or "",
                    "status": item.event.review_status.value,
                }
                for item in tile.events
            ],
        }
        for tile in tiles
    ]
    wall_payload = {
        "timeline_start_ms": int(timeline_start.timestamp() * 1000) if timeline_start else None,
        "loop_duration_s": max(1.0, float(loop_duration_s)),
        "initial_speed": float(initial_speed),
        "tiles": tile_specs,
    }
    cols = max(1, min(3, int(columns)))
    tile_markup = []
    for idx, tile in enumerate(tiles):
        url = media_urls.get(tile.run_id)
        video = '<div class="no-video">No annotated MP4 available</div>'
        if url:
            source = "" if tile.run_id in proofs else f' src="{html.escape(url)}"'
            video = (
                f'<video class="tile-video" data-idx="{idx}" '
                f'muted playsinline preload="auto"{source}></video>'
            )
        tile_markup.append(f"""
        <article class="wall-tile" data-idx="{idx}">
          <header class="tile-head">
            <div>
              <div class="tile-title">{html.escape(tile.display_name)}</div>
              <div class="tile-sub">{html.escape(tile.camera_id)} · {html.escape(tile.area)} · offset +{tile.offset_s:.1f}s</div>
            </div>
            <span class="demo-badge">{tile_label}</span>
          </header>
          <div class="video-wrap">
            {video}
            <div class="offset-curtain" data-curtain="{idx}" style="display:none;">
              <span>Scheduled on shared clock at +{tile.offset_s:.1f}s</span>
            </div>
          </div>
          <footer class="tile-foot">
            <span class="metric-pill">People: <strong data-people="{idx}">0</strong></span>
            <span class="status-chip" data-status="{idx}">Replay</span>
            <span class="last-evt" data-event="{idx}">No candidate yet</span>
          </footer>
        </article>
        """)
    tiles_markup = "\n".join(tile_markup)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  :root {{ color-scheme: light; {color_custom_properties(LIGHT_COLORS)} }}
  :root.dark {{ color-scheme: dark; {color_custom_properties(DARK_COLORS)} }}
  * {{ box-sizing: border-box; font-family: 'Nunito', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }}
  body {{ margin: 0; padding: 0; background: var(--lumen-bg); color: var(--lumen-ink); }}
  .clock-bar {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 12px 14px; margin-bottom: 12px;
    background: var(--lumen-surface); border: 1px solid var(--lumen-line); border-radius: 12px;
    box-shadow: 0 2px 8px rgba(51, 65, 95, 0.05);
  }}
  .btn {{
    border: 1px solid var(--lumen-line); background: var(--lumen-sky-soft); color: var(--lumen-ink);
    padding: 6px 12px; border-radius: 8px; font-weight: 700; font-size: 13px; cursor: pointer;
  }}
  .btn-primary {{ background: var(--lumen-blue); color: #14254D; border-color: var(--lumen-blue); }}
  .btn:hover {{ filter: brightness(0.97); }}
  .scrubber {{ flex: 1 1 220px; accent-color: var(--lumen-blue-dark); }}
  select.speed {{
    border: 1px solid var(--lumen-line); background: var(--lumen-surface); color: var(--lumen-ink);
    padding: 5px 8px; border-radius: 8px; font-weight: 600; font-size: 13px;
  }}
  .clock-readout {{
    font-variant-numeric: tabular-nums; font-size: 13px; font-weight: 700;
    padding: 4px 10px; border-radius: 8px; background: var(--lumen-sky-soft); color: var(--lumen-blue-dark);
  }}
  .sim-banner {{
    font-size: 11px; font-weight: 800; letter-spacing: 0.04em;
    padding: 4px 9px; border-radius: 999px;
    background: var(--lumen-amber-soft); color: var(--lumen-amber-ink); border: 1px solid var(--lumen-amber);
  }}
  .wall-grid {{
    display: grid; grid-template-columns: repeat({cols}, minmax(0, 1fr)); gap: 12px;
  }}
  .wall-tile {{
    background: var(--lumen-surface); border: 1px solid var(--lumen-line); border-radius: 12px;
    overflow: hidden; display: flex; flex-direction: column;
    box-shadow: 0 2px 10px rgba(51, 65, 95, 0.05);
  }}
  .tile-head {{
    display: flex; justify-content: space-between; align-items: flex-start; gap: 8px;
    padding: 10px 12px; border-bottom: 1px solid var(--lumen-line); background: var(--lumen-sky-soft);
  }}
  .tile-title {{ font-size: 14px; font-weight: 800; color: var(--lumen-ink); }}
  .tile-sub {{ font-size: 11.5px; color: var(--lumen-muted); margin-top: 2px; }}
  .demo-badge {{
    flex-shrink: 0; font-size: 10px; font-weight: 800; letter-spacing: 0.04em;
    padding: 3px 7px; border-radius: 999px; background: var(--lumen-amber-soft); color: var(--lumen-amber-ink);
    border: 1px solid var(--lumen-amber);
  }}
  .video-wrap {{
    position: relative; background: #0E1726; aspect-ratio: 16 / 9;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
  }}
  .tile-video {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
  .no-video {{ color: #C2CBE0; font-size: 13px; }}
  .offset-curtain {{
    position: absolute; inset: 0; background: rgba(14, 23, 38, 0.84);
    color: #E8EFFA; display: flex; align-items: center; justify-content: center;
    font-size: 13px; font-weight: 700; text-align: center; padding: 12px;
  }}
  .tile-foot {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
    padding: 8px 12px; border-top: 1px solid var(--lumen-line); font-size: 12px;
  }}
  .metric-pill {{
    background: var(--lumen-sky-soft); color: var(--lumen-ink);
    padding: 3px 8px; border-radius: 999px; font-weight: 600;
  }}
  .status-chip {{
    padding: 3px 8px; border-radius: 999px; font-weight: 700;
    background: var(--lumen-mint-soft); color: var(--lumen-mint-ink);
  }}
  .status-chip.warn {{ background: var(--lumen-amber-soft); color: var(--lumen-amber-ink); }}
  .status-chip.crit {{ background: var(--lumen-coral-soft); color: var(--lumen-coral-ink); }}
  .status-chip.idle {{ background: var(--lumen-sky-soft); color: var(--lumen-muted); }}
  .last-evt {{
    color: var(--lumen-muted); font-size: 11.5px; margin-left: auto;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 240px;
  }}
</style>
<script>
  // This frame has its own page, so follow the theme of the dashboard around it.
  try {{
    const outer = window.parent.document.documentElement;
    const follow = () => document.documentElement.classList.toggle(
      "dark", outer.dataset.lumenTheme === "dark");
    new MutationObserver(follow).observe(outer, {{ attributeFilter: ["data-lumen-theme"] }});
    follow();
  }} catch {{ /* Without access to the dashboard, the light theme stays. */ }}
</script>
</head>
<body>
  <div class="clock-bar">
    <button type="button" class="btn btn-primary" id="playBtn">Play</button>
    <button type="button" class="btn" id="resetBtn">Reset</button>
    <label style="font-size:12px;font-weight:700;display:flex;align-items:center;gap:4px;">
      Speed
      <select class="speed" id="speedSel">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
        <option value="4">4x</option>
      </select>
    </label>
    <label style="font-size:12px;font-weight:700;display:flex;align-items:center;gap:4px;cursor:pointer;">
      <input type="checkbox" id="loopChk" checked /> Loop
    </label>
    <input type="range" class="scrubber" id="scrubber" min="0" max="{max(1.0, float(loop_duration_s)):.1f}" step="0.1" value="0" />
    <span class="clock-readout" id="clockLabel">+0.0 s</span>
    <span class="sim-banner">{html.escape(replay_label)}</span>
  </div>

  <div class="wall-grid">
    {tiles_markup}
  </div>

<script>
(() => {{
  const SPEC = {_safe_json_script(wall_payload)};
  const playBtn = document.getElementById("playBtn");
  const resetBtn = document.getElementById("resetBtn");
  const speedSel = document.getElementById("speedSel");
  const loopChk = document.getElementById("loopChk");
  const scrubber = document.getElementById("scrubber");
  const clockLabel = document.getElementById("clockLabel");

  let clockS = 0.0;
  let playing = false;
  let speed = SPEC.initial_speed || 1.0;
  let lastTickMs = performance.now();
  speedSel.value = String(speed);

  function formatClock(offsetSec) {{
    if (SPEC.timeline_start_ms === null) return `+${{offsetSec.toFixed(1)}} s`;
    const d = new Date(SPEC.timeline_start_ms + Math.round(offsetSec * 1000));
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    const ss = String(d.getUTCSeconds()).padStart(2, "0");
    return `${{hh}}:${{mm}}:${{ss}} UTC (+${{offsetSec.toFixed(1)}}s)`;
  }}

  function countAt(people, localS) {{
    if (!people || people.length === 0) return 0;
    let lo = 0, hi = people.length - 1, ans = 0;
    while (lo <= hi) {{
      const mid = (lo + hi) >> 1;
      if (people[mid][0] <= localS) {{ ans = people[mid][1]; lo = mid + 1; }}
      else {{ hi = mid - 1; }}
    }}
    return ans;
  }}

  function syncWall(forceSeek) {{
    clockLabel.textContent = formatClock(clockS);
    scrubber.value = clockS.toFixed(1);

    SPEC.tiles.forEach((tile, idx) => {{
      const vid = document.querySelector(`video[data-idx="${{idx}}"]`);
      const curtain = document.querySelector(`[data-curtain="${{idx}}"]`);
      const peopleEl = document.querySelector(`[data-people="${{idx}}"]`);
      const statusEl = document.querySelector(`[data-status="${{idx}}"]`);
      const evtEl = document.querySelector(`[data-event="${{idx}}"]`);

      if (clockS < tile.offset_s) {{
        if (curtain) curtain.style.display = "flex";
        if (vid && !vid.paused) vid.pause();
        if (peopleEl) peopleEl.textContent = "0";
        if (statusEl) {{
          statusEl.textContent = `Starts +${{tile.offset_s.toFixed(1)}}s`;
          statusEl.className = "status-chip idle";
        }}
        if (evtEl) evtEl.textContent = "Awaiting offset";
        return;
      }}

      if (curtain) curtain.style.display = "none";
      const elapsed = clockS - tile.offset_s;
      const len = Math.max(0.5, tile.loop_length_s || 10.0);
      const localS = loopChk.checked ? (elapsed % len) : Math.min(elapsed, len);

      if (vid && vid.readyState >= 1) {{
        vid.playbackRate = speed;
        const vidLen = Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : len;
        const target = Math.min(localS, Math.max(0.0, vidLen - 0.05));
        if (forceSeek || Math.abs((vid.currentTime || 0) - target) > 0.35) {{
          try {{ vid.currentTime = target; }} catch (_) {{}}
        }}
        if (playing && vid.paused) {{ vid.play().catch(() => {{}}); }}
        if (!playing && !vid.paused) {{ vid.pause(); }}
      }}

      if (peopleEl) peopleEl.textContent = String(countAt(tile.people, localS));

      let lastEvt = null;
      let highActive = false;
      let candActive = false;
      (tile.events || []).forEach((ev) => {{
        if (ev.start_s <= localS) {{
          lastEvt = ev;
          if (localS <= ev.end_s + 0.5) {{
            if (ev.severity === "high") highActive = true;
            else candActive = true;
          }}
        }}
      }});

      if (statusEl) {{
        if (highActive) {{
          statusEl.textContent = "Restricted-zone candidate";
          statusEl.className = "status-chip crit";
        }} else if (candActive) {{
          statusEl.textContent = "Candidate active";
          statusEl.className = "status-chip warn";
        }} else {{
          statusEl.textContent = "Replay";
          statusEl.className = "status-chip";
        }}
      }}
      if (evtEl) {{
        evtEl.textContent = lastEvt
          ? `${{lastEvt.type}} (${{lastEvt.severity}}) @ ${{lastEvt.start_s.toFixed(1)}}s`
          : "No candidate yet";
      }}
    }});
  }}

  playBtn.addEventListener("click", () => {{
    playing = !playing;
    playBtn.textContent = playing ? "Pause" : "Play";
    lastTickMs = performance.now();
    syncWall(true);
  }});

  resetBtn.addEventListener("click", () => {{
    clockS = 0.0;
    lastTickMs = performance.now();
    syncWall(true);
  }});

  speedSel.addEventListener("change", () => {{
    speed = parseFloat(speedSel.value) || 1.0;
    syncWall(false);
  }});

  scrubber.addEventListener("input", () => {{
    clockS = parseFloat(scrubber.value) || 0.0;
    lastTickMs = performance.now();
    syncWall(true);
  }});

  setInterval(() => {{
    const now = performance.now();
    const dt = (now - lastTickMs) / 1000.0;
    lastTickMs = now;
    if (!playing) return;
    clockS += dt * speed;
    if (clockS >= SPEC.loop_duration_s) {{
      if (loopChk.checked) {{
        clockS = clockS % SPEC.loop_duration_s;
      }} else {{
        clockS = SPEC.loop_duration_s;
        playing = false;
        playBtn.textContent = "Play";
      }}
    }}
    syncWall(false);
  }}, 100);

  SPEC.tiles.forEach(async (tile, idx) => {{
    if (!tile.media_proof) return;
    const video = document.querySelector(`video[data-idx="${{idx}}"]`);
    try {{
      const response = await fetch(tile.media_url, {{
        method: "POST",
        headers: {{ Authorization: `Bearer ${{tile.media_proof}}` }},
        credentials: "same-origin",
      }});
      if (!response.ok) throw new Error("Camera Wall media authorization failed");
      video.addEventListener("loadedmetadata", () => syncWall(true), {{ once: true }});
      video.src = tile.media_url;
    }} catch (_) {{
      const message = document.createElement("div");
      message.className = "no-video";
      message.textContent = "Video unavailable";
      video.replaceWith(message);
    }}
  }});
  syncWall(true);
}})();
</script>
</body>
</html>
"""
