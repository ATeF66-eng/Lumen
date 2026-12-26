// Plays an annotated recording and, if allowed, its original at the same moment of the source.
// Every player is set up once, however often the page is drawn, and gives up its videos when it leaves the page.
(() => {
  const root = document.querySelector("[data-lumen-playback]:not([data-loaded])");
  if (!root) return;
  root.dataset.loaded = "true";
  const config = JSON.parse(root.dataset.config);
  const main = root.querySelector("[data-main]");
  const original = root.querySelector("[data-original]");
  const range = root.querySelector("input");
  const status = root.querySelector("[role=status]");
  const button = (name) => root.querySelector(`[data-do="${name}"]`);
  const { points, markers } = config;
  const leave = new AbortController();
  const listen = { signal: leave.signal };
  let comparing = false;
  let current = -1;
  let waiting = null;
  let timer = null;

  // ---------- Time ----------
  const toSource = (video) => {
    let point = points[0];
    for (const item of points) if (item[0] <= video + 1e-6) point = item;
    return point[1] + Math.max(0, video - point[0]);
  };
  const toVideo = (source) => {
    for (let i = 0; i < points.length; i += 1) {
      const next = points[i + 1];
      if (next && source >= next[1]) continue;
      return Math.min(Math.max(points[i][0], points[i][0] + source - points[i][1]), next ? next[0] : Infinity);
    }
    return 0;
  };
  const text = (seconds) => {
    const tenths = Math.round(Math.max(0, seconds) * 10);
    const hours = Math.floor(tenths / 36000);
    const pad = (value) => String(value).padStart(2, "0");
    return `${hours ? `${hours}:` : ""}${pad(Math.floor((tenths % 36000) / 600))}:${pad(Math.floor((tenths % 600) / 10))}.${tenths % 10}`;
  };
  let wallClock = null;
  if (config.wall) {
    wallClock = new Intl.DateTimeFormat("en-GB", {
      dateStyle: "medium", timeStyle: "medium", timeZone: config.timezone });
    root.querySelector("[data-wall-box]").hidden = false;
  }

  // ---------- Showing ----------
  const show = () => {
    const source = toSource(main.currentTime);
    if (document.activeElement !== range || !range.matches(":active")) range.value = source;
    root.querySelector("[data-elapsed]").textContent = text(source);
    const wall = wallClock ? wallClock.format(new Date(Date.parse(config.wall) + source * 1000)) : "";
    if (wallClock) root.querySelector("[data-wall]").textContent = wall;
    range.setAttribute("aria-valuetext", wall ? `${text(source)}, at the site ${wall}` : text(source));
    button("previous").disabled = !markers.some((item) => item.at < source - 0.3);
    button("next").disabled = !markers.some((item) => item.at > source + 0.3);
    if (comparing) follow(source);
  };
  // The original follows the moment of the source, never its own clock.
  const follow = (source) => {
    if (original.readyState < 1) return;
    if (source > original.duration) { original.pause(); return; }
    if (Math.abs(original.currentTime - source) > 0.15) original.currentTime = source;
    if (main.paused && !original.paused) original.pause();
    if (!main.paused && original.paused && !main.seeking) original.play().catch(() => {});
    original.playbackRate = main.playbackRate;
  };
  const go = (source) => {
    main.currentTime = toVideo(source);
    show();
  };
  const choose = (index) => {
    const item = markers[index];
    if (!item) return;
    root.querySelector('.lumen-play__mark[aria-current="true"]')?.removeAttribute("aria-current");
    root.querySelector(`.lumen-play__mark[data-index="${index}"]`)?.setAttribute("aria-current", "true");
    current = index;
    go(item.at);
    status.textContent = `${item.label}, ${text(item.at)}`;
  };
  const step = (by) => {
    const source = toSource(main.currentTime);
    // Several observations can begin at the same moment, so go on from the chosen one if the video still stands there.
    if (current >= 0 && Math.abs(markers[current].at - source) < 0.3) { choose(current + by); return; }
    const places = markers.map((item, index) => [item.at, index]);
    const found = by > 0 ? places.find(([at]) => at > source + 0.3) : places.reverse().find(([at]) => at < source - 0.3);
    if (found) choose(found[1]);
  };
  const play = () => (main.paused ? main.play().catch(() => {}) : main.pause());

  // ---------- Access ----------
  const load = async (video, [exchange, url, proof]) => {
    const response = await fetch(exchange, {
      method: "POST", credentials: "same-origin", headers: { Authorization: `Bearer ${proof}` }, signal: leave.signal });
    if (response.status !== 204) throw new Error("refused");
    video.src = url;
  };
  const unload = (video) => {
    if (!video) return;
    video.pause();
    video.removeAttribute("src");
    video.load();
  };
  const stopComparing = (message) => {
    comparing = false;
    unload(original);
    original.hidden = true;
    button("compare").setAttribute("aria-pressed", "false");
    if (message) { button("compare").disabled = true; status.textContent = message; }
  };
  const close = (message) => {
    clearInterval(timer);
    leave.abort();
    observer.disconnect();
    unload(main);
    unload(original);
    if (message) {
      for (const item of root.querySelectorAll("button, input")) item.disabled = true;
      status.textContent = message;
    }
  };
  // A browser keeps what it already loaded. So ask again while somebody watches, and let go of it when the right is gone.
  const allowed = async ([, url]) => {
    try {
      const response = await fetch(url, { method: "HEAD", credentials: "same-origin", signal: leave.signal });
      return response.status !== 401 && response.status !== 403;
    } catch { return true; }
  };
  timer = setInterval(async () => {
    if (!root.isConnected) return;
    if (!await allowed(config.video)) close("You may not watch this recording any more.");
    else if (comparing && !await allowed(config.original)) stopComparing("You may not watch the original any more.");
  }, 10000);

  // ---------- Controls ----------
  main.addEventListener("loadedmetadata", () => {
    if (waiting !== null) choose(waiting);
    waiting = null;
    show();
  }, listen);
  for (const name of ["timeupdate", "seeked", "play", "pause", "ratechange"]) main.addEventListener(name, show, listen);
  for (const name of ["play", "pause", "ended"]) {
    main.addEventListener(name, () => { button("play").textContent = main.paused ? "Play" : "Pause"; }, listen);
  }
  main.addEventListener("error", () => { if (main.getAttribute("src")) close("The video cannot be played."); }, listen);
  main.addEventListener("click", play, listen);
  original?.addEventListener("error", () => {
    if (original.getAttribute("src")) stopComparing("The original cannot be played in this browser.");
  }, listen);
  original?.addEventListener("loadedmetadata", show, listen);
  range.addEventListener("input", () => go(Number(range.value)), listen);
  root.addEventListener("click", (event) => {
    const mark = event.target.closest(".lumen-play__mark");
    if (mark) choose(Number(mark.dataset.index));
    const action = event.target.closest("[data-do]")?.dataset.do;
    if (action === "play") play();
    if (action === "previous") step(-1);
    if (action === "next") step(1);
    if (action === "compare") {
      if (comparing) { stopComparing(); return; }
      comparing = true;
      original.hidden = false;
      button("compare").setAttribute("aria-pressed", "true");
      load(original, config.original).catch(() => stopComparing("The original is not available."));
    }
  }, listen);
  root.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const action = { KeyN: () => step(1), KeyP: () => step(-1), KeyK: play }[event.code];
    if (action) { event.preventDefault(); event.stopPropagation(); action(); }
  }, listen);

  // ---------- Start and end ----------
  const observer = new MutationObserver(() => { if (!root.isConnected) close(); });
  observer.observe(document.body, { childList: true, subtree: true });
  addEventListener("pagehide", () => close(), listen);
  const focus = markers.findIndex((item) => item.id === config.focus);
  if (focus >= 0) waiting = focus;
  show();
  load(main, config.video).catch(() => close("Playback is unavailable."));
})();
