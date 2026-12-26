// Installing, and the notice for a lost connection. One instance serves every page of the tab.
(() => {
  if (window.lumenInstall) return;
  window.lumenInstall = true;
  const config = window.lumenInstallConfig;
  const head = (tag, attributes) => document.head.append(Object.assign(document.createElement(tag), attributes));

  // ---------- The worker ----------
  const workers = navigator.serviceWorker;
  if (workers) {
    if (config.active) workers.register(config.worker, { scope: "/", updateViaCache: "none" }).catch(() => {});
    else {
      // Switched off: remove what an earlier visit installed. Workers of anything else are left alone.
      workers.getRegistrations().then((found) => found
        .filter((item) => [item.active, item.waiting, item.installing].some((one) => one?.scriptURL.endsWith(config.worker)))
        .forEach((item) => item.unregister())).catch(() => {});
      window.caches?.keys().then((names) => names
        .filter((name) => name.startsWith("lumen-app-")).forEach((name) => caches.delete(name))).catch(() => {});
    }
  }

  if (config.active) {
    head("link", { rel: "manifest", href: config.manifest });
    head("link", { rel: "apple-touch-icon", href: config.touch });
    head("meta", { name: "theme-color", content: config.light, media: "(prefers-color-scheme: light)" });
    head("meta", { name: "theme-color", content: config.dark, media: "(prefers-color-scheme: dark)" });
  }

  // ---------- Installing ----------
  let offer = null;
  const installed = () => matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
  const apple = /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.userAgent.includes("Macintosh") && navigator.maxTouchPoints > 1);
  const showInstall = () => {
    const box = document.querySelector("[data-lumen-install]");
    if (!box) return;
    const possible = config.active && !installed() && (offer !== null || apple);
    if (box.hidden === !possible) return;
    box.hidden = !possible;
    if (!offer && apple) {
      box.querySelector("button").hidden = true;
      box.querySelector("p").hidden = false;
      box.querySelector("p").textContent = "To install Lumen, open it in Safari, tap Share, then Add to Home Screen.";
    }
  };
  addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    offer = event;
    showInstall();
  });
  addEventListener("appinstalled", () => { offer = null; showInstall(); });
  document.addEventListener("click", async (event) => {
    if (!event.target.closest?.("[data-lumen-install] button") || !offer) return;
    const chosen = offer;
    // A browser lets a page ask only once with the same offer.
    offer = null;
    await chosen.prompt();
    showInstall();
  });

  // ---------- Connection ----------
  // The page stays as it was when the connection broke. Without this it would look like the present.
  let bar = null;
  let since = null;
  let misses = 0;
  let last = Date.now();
  const lost = () => {
    if (bar) return;
    since = new Date(last);
    bar = document.createElement("div");
    bar.dataset.lumenOffline = "";
    bar.setAttribute("role", "alert");
    bar.style.cssText = "position:fixed;inset:0 0 auto;z-index:1000000;display:flex;flex-wrap:wrap;gap:12px;align-items:center;"
      + "justify-content:center;padding:10px 16px;background:#4A3200;color:#FFE9BD;font-family:inherit";
    const text = document.createElement("span");
    text.textContent = `No connection. What you see is from ${since.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })} `
      + "and does not change. Live pictures have stopped.";
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Reconnect";
    button.style.cssText = "min-height:40px;padding:0 16px;border:1px solid currentColor;border-radius:20px;background:transparent;color:inherit;cursor:pointer";
    button.addEventListener("click", async () => {
      button.disabled = true;
      if (await reachable()) location.reload();
      else { button.disabled = false; button.textContent = "Still no connection. Try again"; }
    });
    bar.append(text, button);
    document.body.append(bar);
    document.documentElement.dataset.lumenOffline = "";
  };
  const back = () => {
    misses = 0;
    last = Date.now();
    bar?.remove();
    bar = null;
    delete document.documentElement.dataset.lumenOffline;
  };
  const reachable = async () => {
    try {
      const response = await fetch("/_stcore/health", { cache: "no-store", signal: AbortSignal.timeout(6000) });
      return response.ok;
    } catch { return false; }
  };
  const look = async () => {
    if (document.hidden) return;
    if (await reachable()) { back(); return; }
    misses += 1;
    // One lost question is no lost connection, unless the device itself says so.
    if (misses > 1 || !navigator.onLine) lost();
  };
  setInterval(look, 15000);
  addEventListener("offline", lost);
  addEventListener("online", look);
  document.addEventListener("visibilitychange", look);
  new MutationObserver(showInstall).observe(document.body, { childList: true, subtree: true });
  showInstall();
})();
