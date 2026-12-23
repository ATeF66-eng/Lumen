"""Bidirectional HTML5 canvas component (``st.components.v2``) for zone polygon drawing."""

from __future__ import annotations

from typing import Any

import streamlit as st

_CANVAS_HTML = """
<div class="zd-root">
  <div class="zd-toolbar">
    <label class="zd-label">
      Kind
      <select class="zd-select" id="zdKind">
        <option value="work_area">work_area (green)</option>
        <option value="restricted">restricted (red)</option>
        <option value="walkway">walkway (blue)</option>
        <option value="station">station (amber)</option>
        <option value="other">other (slate)</option>
      </select>
    </label>
    <label class="zd-label zd-check">
      <input type="checkbox" id="zdEmitEntry" checked />
      emit_entry
    </label>
    <button type="button" class="zd-btn" id="zdUndoBtn">Undo point</button>
    <button type="button" class="zd-btn zd-primary" id="zdFinishBtn">Finish polygon</button>
    <button type="button" class="zd-btn" id="zdClearDraftBtn">Clear draft</button>
    <button type="button" class="zd-btn zd-danger" id="zdDeleteLastBtn">Delete last zone</button>
    <span class="zd-coords" id="zdCoords">Click on frame to add vertices · Right-click finishes polygon</span>
  </div>
  <div class="zd-stage">
    <canvas id="zdCanvas"></canvas>
  </div>
</div>
"""

_CANVAS_CSS = """
.zd-root {
  font-family: 'Nunito', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  color: var(--lumen-ink);
}
.zd-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 10px 12px;
  margin-bottom: 10px;
  background: var(--lumen-surface);
  border: 1px solid var(--lumen-line);
  border-radius: 12px;
}
.zd-label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  font-weight: 700;
}
.zd-select {
  border: 1px solid var(--lumen-line);
  border-radius: 8px;
  padding: 5px 8px;
  font-size: 13px;
  background: var(--lumen-bg);
  color: var(--lumen-ink);
}
.zd-btn {
  border: 1px solid var(--lumen-line);
  background: var(--lumen-sky-soft);
  color: var(--lumen-ink);
  border-radius: 8px;
  padding: 6px 11px;
  font-size: 12.5px;
  font-weight: 700;
  cursor: pointer;
}
.zd-btn:hover { filter: brightness(0.96); }
.zd-primary { background: var(--lumen-blue); color: var(--lumen-on-accent); border-color: var(--lumen-blue); }
.zd-danger { background: var(--lumen-coral-soft); color: var(--lumen-coral-ink); border-color: var(--lumen-coral); }
.zd-coords {
  margin-left: auto;
  font-size: 12px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: var(--lumen-blue-dark);
  background: var(--lumen-sky-soft);
  padding: 4px 10px;
  border-radius: 999px;
}
.zd-stage {
  border: 1px solid var(--lumen-line);
  border-radius: 12px;
  overflow: hidden;
  background: #0E1726;
  display: flex;
  justify-content: center;
}
#zdCanvas {
  display: block;
  width: 100%;
  height: auto;
  cursor: crosshair;
}
"""

_CANVAS_JS = """
export default function(component) {
  const { data, setStateValue, parentElement } = component;
  if (!data || !data.image_b64) return;

  const canvas = parentElement.getElementById("zdCanvas");
  const ctx = canvas.getContext("2d");
  const kindSel = parentElement.getElementById("zdKind");
  const emitChk = parentElement.getElementById("zdEmitEntry");
  const undoBtn = parentElement.getElementById("zdUndoBtn");
  const finishBtn = parentElement.getElementById("zdFinishBtn");
  const clearDraftBtn = parentElement.getElementById("zdClearDraftBtn");
  const deleteLastBtn = parentElement.getElementById("zdDeleteLastBtn");
  const coordsEl = parentElement.getElementById("zdCoords");

  const KIND_COLORS = {
    work_area: { stroke: "#00DC50", fill: "rgba(0, 220, 80, 0.22)" },
    restricted: { stroke: "#FF2E2E", fill: "rgba(255, 46, 46, 0.25)" },
    walkway: { stroke: "#3F7FE6", fill: "rgba(63, 127, 230, 0.22)" },
    station: { stroke: "#FFAF00", fill: "rgba(255, 175, 0, 0.22)" },
    other: { stroke: "#94A3B8", fill: "rgba(148, 163, 184, 0.22)" }
  };

  if (!parentElement.__zdState) {
    parentElement.__zdState = {
      seedSig: null,
      zones: [],
      draft: [],
      hover: null,
      img: null,
      imgSrc: null
    };
  }
  const state = parentElement.__zdState;

  const nativeW = Number(data.native_w) || 1280;
  const nativeH = Number(data.native_h) || 720;
  canvas.width = nativeW;
  canvas.height = nativeH;

  if (state.seedSig !== data.seed_sig) {
    state.seedSig = data.seed_sig;
    state.zones = Array.isArray(data.seed_zones) ? JSON.parse(JSON.stringify(data.seed_zones)) : [];
    state.draft = [];
    if (data.initial_kind) kindSel.value = data.initial_kind;
    setStateValue("zones_payload", JSON.stringify(state.zones));
  }

  function nextIdentity(kind) {
    const used = new Set(state.zones.map((z) => z.id));
    const prefix = kind === "restricted" ? "restricted" : "zone";
    const labelPrefix = kind === "restricted" ? "Restricted" : "Zone";
    let n = 1;
    while (used.has(`${prefix}_${n}`)) n += 1;
    return { id: `${prefix}_${n}`, name: `${labelPrefix} ${n}` };
  }

  function toNativePoint(evt) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = nativeW / Math.max(1, rect.width);
    const scaleY = nativeH / Math.max(1, rect.height);
    const x = Math.max(0, Math.min(nativeW, (evt.clientX - rect.left) * scaleX));
    const y = Math.max(0, Math.min(nativeH, (evt.clientY - rect.top) * scaleY));
    return [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
  }

  function draw() {
    ctx.clearRect(0, 0, nativeW, nativeH);
    if (state.img && state.img.complete) {
      ctx.drawImage(state.img, 0, 0, nativeW, nativeH);
    }

    const lineW = Math.max(2, Math.round(nativeW / 480));
    const dotR = Math.max(4, Math.round(nativeW / 240));
    ctx.font = `bold ${Math.max(14, Math.round(nativeW / 70))}px sans-serif`;

    state.zones.forEach((zone, idx) => {
      const pts = zone.polygon || [];
      if (pts.length < 3) return;
      const palette = KIND_COLORS[zone.kind] || KIND_COLORS.work_area;
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i += 1) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = palette.fill;
      ctx.fill();
      ctx.lineWidth = lineW;
      ctx.strokeStyle = palette.stroke;
      ctx.stroke();

      pts.forEach(([px, py]) => {
        ctx.beginPath();
        ctx.arc(px, py, dotR, 0, Math.PI * 2);
        ctx.fillStyle = palette.stroke;
        ctx.fill();
      });

      const label = `${idx + 1}: ${zone.id} [${zone.kind}]`;
      const lx = Math.min(nativeW - 140, Math.max(6, pts[0][0] + 6));
      const ly = Math.max(22, pts[0][1] - 8);
      ctx.fillStyle = "rgba(14, 23, 38, 0.78)";
      const tw = ctx.measureText(label).width;
      ctx.fillRect(lx - 4, ly - 18, tw + 8, 22);
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(label, lx, ly - 2);
    });

    if (state.draft.length > 0) {
      const palette = KIND_COLORS[kindSel.value] || KIND_COLORS.work_area;
      ctx.beginPath();
      ctx.moveTo(state.draft[0][0], state.draft[0][1]);
      for (let i = 1; i < state.draft.length; i += 1) ctx.lineTo(state.draft[i][0], state.draft[i][1]);
      if (state.hover) ctx.lineTo(state.hover[0], state.hover[1]);
      ctx.lineWidth = lineW;
      ctx.strokeStyle = palette.stroke;
      ctx.setLineDash([8, 6]);
      ctx.stroke();
      ctx.setLineDash([]);

      state.draft.forEach(([px, py]) => {
        ctx.beginPath();
        ctx.arc(px, py, dotR + 1, 0, Math.PI * 2);
        ctx.fillStyle = "#FFFFFF";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = palette.stroke;
        ctx.stroke();
      });
    }
  }

  function finishPolygon() {
    if (state.draft.length < 3) {
      coordsEl.textContent = "Need at least 3 points to finish a polygon";
      return;
    }
    const kind = kindSel.value || "work_area";
    const ident = nextIdentity(kind);
    state.zones.push({
      id: ident.id,
      name: ident.name,
      kind: kind,
      emit_entry: kind === "restricted" ? false : Boolean(emitChk.checked),
      enabled: true,
      polygon: state.draft.slice()
    });
    state.draft = [];
    draw();
    setStateValue("zones_payload", JSON.stringify(state.zones));
    coordsEl.textContent = `Added ${ident.id} (${kind}) · ${state.zones.length} zone(s) ready`;
  }

  kindSel.onchange = () => {
    emitChk.checked = kindSel.value !== "restricted";
    draw();
  };

  canvas.onmousemove = (evt) => {
    const pt = toNativePoint(evt);
    state.hover = pt;
    coordsEl.textContent = `Native: (${Math.round(pt[0])}, ${Math.round(pt[1])}) · Draft pts: ${state.draft.length} · Saved: ${state.zones.length}`;
    if (state.draft.length > 0) draw();
  };

  canvas.onmouseleave = () => {
    state.hover = null;
    if (state.draft.length > 0) draw();
  };

  canvas.onclick = (evt) => {
    const pt = toNativePoint(evt);
    state.draft.push(pt);
    draw();
    coordsEl.textContent = `Added (${Math.round(pt[0])}, ${Math.round(pt[1])}) · Draft pts: ${state.draft.length} (right-click or Finish to close)`;
  };

  canvas.oncontextmenu = (evt) => {
    evt.preventDefault();
    finishPolygon();
  };

  undoBtn.onclick = () => {
    if (state.draft.length > 0) {
      state.draft.pop();
      draw();
    }
  };

  clearDraftBtn.onclick = () => {
    state.draft = [];
    draw();
  };

  finishBtn.onclick = () => {
    finishPolygon();
  };

  deleteLastBtn.onclick = () => {
    if (state.zones.length > 0) {
      state.zones.pop();
      draw();
      setStateValue("zones_payload", JSON.stringify(state.zones));
    }
  };

  const nextSrc = `data:image/png;base64,${data.image_b64}`;
  if (state.imgSrc !== nextSrc) {
    state.imgSrc = nextSrc;
    const img = new Image();
    img.onload = () => {
      state.img = img;
      draw();
    };
    img.src = nextSrc;
  } else {
    draw();
  }
}
"""

_ZONE_DRAWER_COMPONENT = st.components.v2.component(
    "lumen_zone_drawer",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
    isolate_styles=True,
)


def mount_zone_drawer(
    *,
    image_b64: str,
    native_w: int,
    native_h: int,
    seed_zones: list[dict[str, Any]],
    seed_sig: str,
    initial_kind: str = "work_area",
    key: str = "draw_zones_canvas",
) -> Any:
    """Mount the interactive polygon drawing canvas and return Streamlit's component result."""
    return _ZONE_DRAWER_COMPONENT(
        key=key,
        data={
            "image_b64": image_b64,
            "native_w": int(native_w),
            "native_h": int(native_h),
            "seed_zones": seed_zones,
            "seed_sig": seed_sig,
            "initial_kind": initial_kind,
        },
        on_zones_payload_change=lambda: None,
    )
