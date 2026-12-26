// Theme switch, 3D header scenes, and card tilt. One instance serves every page of the tab.
// Detection shares this computer's graphics card, so scenes use a small 2D canvas at 30 frames per
// second and stand still while a camera is on, the tab is hidden, or motion is reduced.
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
  // ---------- Focus after a redraw ----------
  // Streamlit draws a moved row or the next step of the tour anew, which drops the focus or leaves it on another row. For two
  // seconds, give it back to the button that does the same, or to its neighbor when that one is at an end.
  const ours = (element) => element?.closest?.('[class*="st-key-overview_layout_row_"], .st-key-lumen_tour_card');
  document.addEventListener("click", async (event) => {
    const button = event.target.closest?.("button");
    if (!button || !ours(button)) return;
    const key = button.closest('[class*="st-key-overview_layout_"], [class*="st-key-lumen_tour_"]').className.match(/st-key-(\w+)/)[1];
    const other = key.includes("_up_") ? key.replace("_up_", "_down_") : key.replace("_down_", "_up_");
    const wanted = [...new Set([key, other, ...(key.startsWith("lumen_tour_") ? ["lumen_tour_next"] : [])])];
    let wentOn = false;
    for (const name of ["pointerdown", "keydown"]) document.addEventListener(name, () => { wentOn = true; }, { once: true });
    for (let tries = 0; tries < 40 && !wentOn; tries += 1) {
      await wait(50);
      const now = document.activeElement;
      // Somebody went on elsewhere, so leave them alone.
      if (now && now !== document.body && !ours(now)) return;
      const found = wanted.map((name) => document.querySelector(`.st-key-${name} button:not(:disabled)`)).find(Boolean);
      if (found && found !== now) found.focus({ preventScroll: true });
    }
  });

  // ---------- Search dialog ----------
  // Streamlit opens and closes it. This adds the arrow keys, Enter for the first result, and gives the focus back.
  const hits = () => [...document.querySelectorAll('[class*="st-key-lumen_palette_hit_"] button')];
  const resultsFor = () => document.querySelector(".lumen-palette-for")?.dataset.query;
  const searchInput = () => document.querySelector(".st-key-lumen_palette_box input");
  let following = false;
  const followSearch = async (from) => {
    if (following) return;
    following = true;
    try {
      for (let tries = 0; tries < 100 && !searchInput(); tries += 1) await wait(50);
      searchInput()?.focus();
      while (searchInput()) await wait(150);
      // Closed without going anywhere: back to where the person was.
      const lost = !document.activeElement || document.activeElement === document.body;
      const button = document.querySelector(".st-key-lumen_palette button");
      if (lost) (from?.isConnected && from !== document.body ? from : button)?.focus({ preventScroll: true });
    } finally {
      following = false;
    }
  };
  document.addEventListener("keydown", (event) => {
    const box = event.target.closest?.(".st-key-lumen_palette_box");
    if (!box) {
      if ((event.ctrlKey || event.metaKey) && !event.altKey && event.code === "KeyK") followSearch(document.activeElement);
      return;
    }
    const input = box.querySelector("input");
    const list = hits();
    const place = list.indexOf(document.activeElement);
    if (event.key === "ArrowDown" && list.length) (list[place + 1] ?? list[0]).focus();
    else if (event.key === "ArrowUp" && place > 0) list[place - 1].focus();
    else if (event.key === "ArrowUp" && place === 0) input?.focus();
    else if (event.key === "Enter" && event.target === input) openFirst(input);
    else return;
    if (event.key !== "Enter") event.preventDefault();
  });
  const openFirst = async (input) => {
    // Never open a result of what was typed before.
    for (let tries = 0; tries < 60; tries += 1) {
      if (!input.isConnected) return;
      if (resultsFor() === input.value.trim()) {
        hits()[0]?.click();
        return;
      }
      await wait(50);
    }
  };

  document.addEventListener("click", (event) => {
    if (event.target.closest?.(".st-key-lumen_palette button")) followSearch(null);
    const button = event.target.closest?.(".lumen-theme-switch");
    if (button) switchTheme(button);
  });

  // ---------- 3D scenes ----------
  let pointer = 0;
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
    window.lumenScenes(canvas, pen, time, pointer);
  };

  // The visitor camera marks the page while it is on (guest-camera.js). The site camera shows its
  // canvas once pictures arrive (live-camera.js).
  const cameraOn = () => root.dataset.lumenCamera === "on"
    || Boolean(document.querySelector("#lumen-live-camera canvas:not([hidden])"));

  let repaint = true, clock = 2.2, last = 0, checked = 0, canvases = [], still = false;
  const frame = (now) => {
    // Without motion there is nothing to draw 60 times a second, only a change to notice.
    if (still) setTimeout(() => requestAnimationFrame(frame), 400);
    else requestAnimationFrame(frame);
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
      still = calm.matches || cameraOn();
      root.toggleAttribute("data-lumen-still", still);
      if (still) level();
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
    if (event.pointerType !== "mouse" || still || calm.matches) return;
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
  calm.addEventListener?.("change", () => { checked = 0; repaint = true; level(); });

  markTheme();
  requestAnimationFrame(frame);
})();
