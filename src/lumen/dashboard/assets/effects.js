// Theme switch, 3D header scenes, and card tilt. One instance serves every page of the tab.
// Detection shares this computer's graphics card, so scenes use a small 2D canvas at 30 frames per
// second and stand still while a live camera is shown, the tab is hidden, or motion is reduced.
(() => {
  if (window.lumenEffects) return;
  window.lumenEffects = true;

  const root = document.documentElement;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const byId = (id) => document.querySelector(`[data-testid="${id}"]`);

  // ---------- Theme ----------
  const currentTheme = () => {
    const app = document.querySelector(".stApp");
    return app && getComputedStyle(app).colorScheme.includes("dark") ? "dark" : "light";
  };
  const markTheme = () => {
    const theme = currentTheme();
    if (root.dataset.lumenTheme === theme) return;
    root.dataset.lumenTheme = theme;
    repaint = true;
  };

  // Streamlit remembers the theme per page address, so remember it for all pages at once.
  const rememberTheme = (theme) => {
    const value = JSON.stringify(theme === "dark" ? "Dark" : "Light");
    const paths = [location.pathname, ...[...document.querySelectorAll(
      '[data-testid="stSidebarNavLink"]')].map((link) => new URL(link.href).pathname)];
    try {
      for (const path of new Set(paths)) localStorage.setItem(`stActiveTheme-${path}-v2`, value);
    } catch { /* Storage can be blocked. The theme then lasts until the page closes. */ }
  };

  // Streamlit has no public call for this, so use the entry in its own menu. Reloading instead would
  // sign the person out.
  const chooseInMenu = async (theme) => {
    const label = theme === "dark" ? "Dark" : "Light";
    root.dataset.lumenSwitching = "";
    try {
      byId("stMainMenuButton")?.click();
      for (let tries = 0; tries < 40; tries += 1) {
        const option = byId(`stMainMenuItem-theme-${label}`);
        if (option) {
          option.click();
          for (let left = 0; left < 25 && currentTheme() !== theme; left += 1) await wait(16);
          break;
        }
        await wait(16);
      }
      if (byId("stMainMenuPopover")) {
        document.activeElement?.dispatchEvent(
          new KeyboardEvent("keydown", { key: "Escape", code: "Escape", keyCode: 27, bubbles: true }));
      }
      markTheme();
      if (currentTheme() === theme) rememberTheme(theme);
    } finally {
      setTimeout(() => {
        delete root.dataset.lumenSwitching;
        // The closing menu takes the focus, so hand it back to the button that was used.
        document.querySelector(".lumen-theme-switch")?.focus({ preventScroll: true });
      }, 250);
    }
  };

  const switchTheme = (button) => {
    if ("lumenSwitching" in root.dataset) return;
    const theme = currentTheme() === "dark" ? "light" : "dark";
    if (!document.startViewTransition || calm.matches) {
      chooseInMenu(theme);
      return;
    }
    const box = button.getBoundingClientRect();
    root.style.setProperty("--lumen-reveal-x", `${box.x + box.width / 2}px`);
    root.style.setProperty("--lumen-reveal-y", `${box.y + box.height / 2}px`);
    document.startViewTransition(() => chooseInMenu(theme));
  };
  document.addEventListener("click", (event) => {
    const button = event.target.closest?.(".lumen-theme-switch");
    if (button) switchTheme(button);
  });

  // ---------- 3D scenes ----------
  const BLUE = "120,170,255", AMBER = "255,200,87", MINT = "143,227,208", PALE = "214,228,255";
  const TAU = Math.PI * 2;
  let pointer = 0;

  const project = (view, x, y, z) => {
    const cos = Math.cos(view.turn), sin = Math.sin(view.turn);
    const sideways = x * cos + z * sin, depth = z * cos - x * sin;
    const lift = Math.cos(view.tilt), lean = Math.sin(view.tilt);
    const height = y * lift - depth * lean, far = depth * lift + y * lean;
    const scale = 3.6 / (3.6 + far);
    return [view.x + sideways * scale * view.size, view.y - height * scale * view.size, scale];
  };
  const path = (pen, view, points, close) => {
    pen.beginPath();
    points.forEach((point, index) => {
      const [x, y] = project(view, ...point);
      if (index) pen.lineTo(x, y); else pen.moveTo(x, y);
    });
    if (close) pen.closePath();
  };
  const ring = (radius, y, steps = 40) => Array.from({ length: steps }, (_, index) => [
    Math.cos(index / steps * TAU) * radius, y, Math.sin(index / steps * TAU) * radius]);
  const floor = (pen, view, y) => {
    pen.lineWidth = 1;
    pen.strokeStyle = `rgba(${BLUE},.2)`;
    for (let line = -3; line <= 3; line += 1) {
      const at = line / 3 * 1.15;
      path(pen, view, [[at, y, -1.15], [at, y, 1.15]]);
      pen.stroke();
      path(pen, view, [[-1.15, y, at], [1.15, y, at]]);
      pen.stroke();
    }
  };

  // A worker with helmet and vest, as points on simple rounded shapes.
  const worker = (() => {
    const points = [];
    const tube = (from, to, wide, deep, rows, around, color) => {
      for (let row = 0; row <= rows; row += 1) {
        const share = row / rows;
        for (let step = 0; step < around; step += 1) {
          const angle = (step + (row % 2) / 2) / around * TAU;
          points.push([
            from[0] + (to[0] - from[0]) * share + Math.cos(angle) * wide(share),
            from[1] + (to[1] - from[1]) * share,
            from[2] + (to[2] - from[2]) * share + Math.sin(angle) * deep(share),
            typeof color === "function" ? color(share) : color,
          ]);
        }
      }
    };
    const size = (value) => () => value;
    const dome = (share) => .155 * Math.sqrt(Math.max(0, 1 - share * share));
    tube([0, .62, 0], [0, .78, 0], (s) => .08 + .05 * s, (s) => .08 + .05 * s, 4, 14, PALE);
    tube([0, .8, 0], [0, .8, .02], size(.2), size(.22), 0, 34, AMBER);
    tube([0, .8, 0], [0, .97, 0], dome, dome, 6, 22, AMBER);
    tube([0, -.05, 0], [0, .55, 0], (s) => .19 + .07 * s, (s) => .12 + .03 * s, 13, 28,
      (s) => (Math.abs(s - .3) < .05 || Math.abs(s - .62) < .05 ? AMBER : MINT));
    for (const side of [-1, 1]) {
      tube([side * .3, .5, 0], [side * .37, .2, .02], size(.055), size(.055), 6, 9, BLUE);
      tube([side * .37, .2, .02], [side * .34, -.08, -.1], size(.045), size(.045), 6, 8, BLUE);
      tube([side * .1, -.08, 0], [side * .13, -.9, 0], (s) => .09 - .025 * s, (s) => .09 - .025 * s,
        15, 11, BLUE);
      tube([side * .13, -.93, -.04], [side * .13, -.93, -.05], size(.07), size(.12), 0, 14, PALE);
    }
    return points;
  })();

  const scenes = {
    worker(pen, view, time) {
      floor(pen, view, -.95);
      const scan = Math.sin(time * .9);
      for (const [x, y, z, color] of worker) {
        const [left, top, scale] = project(view, x, y, z);
        const near = Math.max(0, 1 - Math.abs(y - scan) * 7);
        pen.fillStyle = `rgba(${color},${Math.min(1, (scale - .7) * 1.6 + near * .6)})`;
        const dot = (1.3 + near * 1.2) * scale;
        pen.fillRect(left - dot / 2, top - dot / 2, dot, dot);
      }
      path(pen, view, ring(.55, scan), true);
      pen.strokeStyle = `rgba(${MINT},.75)`;
      pen.lineWidth = 1.5;
      pen.stroke();
      // Corner brackets, as Lumen draws them around a detected person.
      const wide = view.size * .62, high = view.size * 1.12, arm = view.size * .16;
      pen.strokeStyle = `rgba(${AMBER},.9)`;
      pen.lineWidth = 2;
      pen.beginPath();
      for (const [h, v] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        const x = view.x + h * wide, y = view.y + v * high;
        pen.moveTo(x - h * arm, y);
        pen.lineTo(x, y);
        pen.lineTo(x, y - v * arm);
      }
      pen.stroke();
    },
    zones(pen, view, time) {
      floor(pen, view, -.45);
      const walk = [Math.cos(time * .7) * .72, Math.sin(time * .7) * .72];
      for (const [x, z, wide, deep, high, color] of [
        [-.95, -.95, .8, .7, .55, MINT], [.2, -.75, .8, .55, .4, BLUE], [-.35, .3, 1, .65, .75, AMBER],
      ]) {
        const inside = walk[0] > x && walk[0] < x + wide && walk[1] > z && walk[1] < z + deep;
        const base = [[x, z], [x + wide, z], [x + wide, z + deep], [x, z + deep]];
        const level = (y) => base.map(([left, back]) => [left, y, back]);
        pen.lineWidth = inside ? 2.2 : 1.2;
        pen.strokeStyle = `rgba(${color},${inside ? 1 : .6})`;
        pen.fillStyle = `rgba(${color},${inside ? .3 : .1})`;
        for (const y of [-.45, -.45 + high]) {
          path(pen, view, level(y), true);
          pen.fill();
          pen.stroke();
        }
        for (const [left, back] of base) {
          path(pen, view, [[left, -.45, back], [left, -.45 + high, back]]);
          pen.stroke();
        }
      }
      path(pen, view, [[walk[0], -.45, walk[1]], [walk[0], -.05, walk[1]]]);
      pen.strokeStyle = `rgba(${PALE},.9)`;
      pen.lineWidth = 3;
      pen.stroke();
      const [x, y, scale] = project(view, walk[0], .03, walk[1]);
      pen.fillStyle = `rgb(${AMBER})`;
      pen.beginPath();
      pen.arc(x, y, 5 * scale, 0, TAU);
      pen.fill();
    },
    network(pen, view, time) {
      const layers = [6, 9, 9, 5].map((count, layer) =>
        ring(count > 6 ? .72 : .45, 0, count).map(([a, , b]) => [(layer - 1.5) * .62, a, b]));
      for (let layer = 0; layer < 3; layer += 1) {
        layers[layer].forEach((from, index) => {
          for (const hop of [0, 2, 5]) {
            const to = layers[layer + 1][(index * 2 + hop) % layers[layer + 1].length];
            path(pen, view, [from, to]);
            pen.strokeStyle = `rgba(${BLUE},.2)`;
            pen.lineWidth = 1;
            pen.stroke();
            const share = (time * .45 + index * .37 + hop * .21 + layer * .33) % 1;
            if (hop) continue;
            const [x, y, scale] = project(view, ...from.map((at, axis) => at + (to[axis] - at) * share));
            pen.fillStyle = `rgba(${AMBER},${Math.sin(share * Math.PI)})`;
            pen.beginPath();
            pen.arc(x, y, 2.4 * scale, 0, TAU);
            pen.fill();
          }
        });
      }
      layers.flat().forEach((node, index) => {
        const [x, y, scale] = project(view, ...node);
        pen.fillStyle = `rgba(${index % 4 ? BLUE : MINT},${Math.min(1, scale)})`;
        pen.beginPath();
        pen.arc(x, y, 3.6 * scale, 0, TAU);
        pen.fill();
      });
    },
    signal(pen, view, time) {
      for (let line = 0; line < 6; line += 1) {
        const turn = line / 6 * Math.PI;
        path(pen, view, ring(.6, 0).map(([a, , b]) => [a * Math.cos(turn), b, a * Math.sin(turn)]), true);
        pen.strokeStyle = `rgba(${BLUE},.3)`;
        pen.lineWidth = 1;
        pen.stroke();
      }
      for (const y of [-.35, 0, .35]) {
        path(pen, view, ring(Math.sqrt(.36 - y * y), y), true);
        pen.stroke();
      }
      for (let wave = 0; wave < 3; wave += 1) {
        const share = (time * .3 + wave / 3) % 1;
        path(pen, view, ring(.6 + share * .85, 0), true);
        pen.strokeStyle = `rgba(${AMBER},${(1 - share) * .9})`;
        pen.lineWidth = 2.4 * (1 - share) + .4;
        pen.stroke();
      }
      for (let dot = 0; dot < 5; dot += 1) {
        const angle = dot * 2.4, high = Math.sin(dot * 1.7) * .42, wide = Math.sqrt(.36 - high * high);
        const [x, y, scale] = project(view, Math.cos(angle) * wide, high, Math.sin(angle) * wide);
        const beat = .5 + .5 * Math.sin(time * 2 + dot * 1.3);
        pen.fillStyle = `rgba(${MINT},${.4 + beat * .6})`;
        pen.beginPath();
        pen.arc(x, y, (2 + beat * 2) * scale, 0, TAU);
        pen.fill();
      }
    },
  };
  const TILT = { worker: .12, zones: .55, network: .2, signal: .35 };

  const draw = (canvas, time) => {
    const wide = canvas.clientWidth, high = canvas.clientHeight;
    if (!wide || !high) return;
    const density = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(wide * density) || canvas.height !== Math.round(high * density)) {
      canvas.width = Math.round(wide * density);
      canvas.height = Math.round(high * density);
    }
    const pen = canvas.getContext("2d");
    pen.setTransform(density, 0, 0, density, 0, 0);
    pen.clearRect(0, 0, wide, high);
    const name = canvas.dataset.scene in scenes ? canvas.dataset.scene : "worker";
    scenes[name](pen, {
      // The worker sways instead of spinning, because a person seen from the side is hard to read.
      x: wide / 2, y: high / 2, tilt: TILT[name],
      turn: (name === "worker" ? Math.sin(time * .5) * .75 : time * .45) + pointer * .9,
      size: Math.min(high / (name === "worker" ? 2.45 : 2.1), wide / 2.6),
    }, time);
  };

  let repaint = true, clock = 2.2, last = 0, checked = 0, canvases = [], still = false;
  const frame = (now) => {
    requestAnimationFrame(frame);
    if (now - last < 32) return;
    const passed = Math.min(now - last, 100) / 1000;
    last = now;
    if (now - checked > 400) {
      checked = now;
      markTheme();
      const found = [...document.querySelectorAll("canvas[data-scene]")];
      if (found.length !== canvases.length || found.some((item, index) => item !== canvases[index])) {
        repaint = true;
      }
      canvases = found;
      still = calm.matches || Boolean(document.querySelector("#lumen-live-camera"));
    }
    if (still && !repaint) return;
    repaint = false;
    if (!still) clock += passed;
    for (const canvas of canvases) {
      const box = canvas.getBoundingClientRect();
      if (box.bottom > 0 && box.top < innerHeight) draw(canvas, clock);
    }
  };
  addEventListener("resize", () => { repaint = true; });

  // ---------- Card tilt ----------
  let tilted = null;
  const level = () => {
    tilted?.style.removeProperty("--lumen-tilt-x");
    tilted?.style.removeProperty("--lumen-tilt-y");
    tilted = null;
  };
  document.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "mouse" || calm.matches) return;
    pointer = event.clientX / innerWidth - .5;
    const card = event.target.closest?.('[data-testid="stColumn"]:has([data-testid="stMetric"])') ?? null;
    if (card !== tilted) level();
    if (!card) return;
    tilted = card;
    const box = card.getBoundingClientRect();
    card.style.setProperty("--lumen-tilt-y", `${((event.clientX - box.x) / box.width - .5) * 10}deg`);
    card.style.setProperty("--lumen-tilt-x", `${(.5 - (event.clientY - box.y) / box.height) * 10}deg`);
  }, { passive: true });
  document.addEventListener("pointerleave", level);

  markTheme();
  requestAnimationFrame(frame);
})();
