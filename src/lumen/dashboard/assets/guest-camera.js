// The visitor camera: sends pictures from this device and shows them with the detections drawn in.
// Pictures are never kept in the browser. The server decides about turns, time, and limits.
(() => {
  const root = document.getElementById("lumen-guest-camera");
  if (!root || root.dataset.started) return;
  root.dataset.started = "true";
  if (window.lumenStopGuestCamera) window.lumenStopGuestCamera();

  const { PROFILES, fit, Pacer, AutoQuality, starting, backoff } = globalThis.lumenGuestQuality;
  const page = document.documentElement;
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const make = (tag, className, parent, text = "") => {
    const item = document.createElement(tag);
    item.className = className;
    item.textContent = text;
    if (parent) parent.append(item);
    if (tag === "button") item.type = "button";
    return item;
  };

  // ---------- Parts of the page ----------
  const shell = make("div", "lumen-guest", root);
  const stage = make("div", "lumen-guest__stage", shell);
  const screen = make("canvas", "lumen-guest__screen", stage);
  screen.setAttribute("role", "img");
  screen.setAttribute("aria-label", "Your camera with Lumen detections");
  const live = make("span", "lumen-guest__live", stage, "Camera on");
  const badge = make("span", "lumen-guest__badge", stage);
  const card = make("div", "lumen-guest__card", stage);
  const title = make("p", "lumen-guest__title", card);
  const detail = make("p", "lumen-guest__detail", card);
  const actions = make("div", "lumen-guest__actions", card);
  const announcer = make("p", "lumen-guest__announcer", shell);
  announcer.setAttribute("role", "status");

  const bar = make("div", "lumen-guest__bar", shell);
  const stopButton = make("button", "lumen-guest__button lumen-guest__button--stop", bar, "Stop my camera");
  const flipButton = make("button", "lumen-guest__button", bar, "Switch camera");
  const cameraChoice = make("select", "lumen-guest__button", bar);
  cameraChoice.setAttribute("aria-label", "Camera");
  const qualityChoice = make("select", "lumen-guest__button", bar);
  qualityChoice.setAttribute("aria-label", "Picture quality");
  for (const [value, text] of [["auto", "Quality: automatic"], ["low", "Quality: low"],
    ["medium", "Quality: medium"], ["high", "Quality: high"]]) qualityChoice.append(new Option(text, value));
  const fullButton = make("button", "lumen-guest__button", bar, "Full screen");
  fullButton.setAttribute("aria-pressed", "false");

  const numbers = make("dl", "lumen-guest__numbers", root);
  const number = (label, hint) => {
    const group = make("div", "lumen-guest__number", numbers);
    group.title = hint;
    make("dt", "", group, label);
    return make("dd", "", group, "–");
  };
  const speed = number("Detection speed", "Pictures per second that the AI finished, measured by Lumen");
  const delay = number("Delay", "Time from taking a picture to its result arriving here, measured");
  const objects = number("In view", "Objects in the newest result");
  const left = number("Time left", "Your turn ends then, also if you switch cameras or stop and return");
  const facts = make("p", "lumen-guest__facts", root);
  const chips = make("ul", "lumen-guest__chips", root);
  chips.setAttribute("aria-label", "In the picture now");
  make("h3", "lumen-guest__heading", root, "Recent detections");
  const events = make("ul", "lumen-guest__events", root);
  events.setAttribute("aria-label", "Recent detections");
  const noEvents = make("p", "lumen-guest__detail", root, "Nothing yet. Try it with a phone in your hand.");

  const show = screen.getContext("2d");
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.setAttribute("playsinline", "");
  const sent = document.createElement("canvas");
  const pen = sent.getContext("2d", { alpha: false });

  // ---------- What is going on ----------
  let run = null;           // The camera that is on, or being opened.
  let turn = "";            // The server's name for our turn.
  let line = 0;             // Changes whenever waiting in the line starts or ends.
  let settings = { poll: 10, requests: 3, quality: "auto" };
  let choseQuality = false, facing = "environment", closed = false;

  const REASONS = {
    expired: ["Your turn is over", "Thank you for trying Lumen. You can ask for another turn."],
    idle: ["Detection stopped", "No pictures arrived for a while."],
    training: ["Detection makes room for training", "Lumen is learning from reviewed events. Ask again and keep your place in the line."],
    live: ["The site camera needs this computer", "Visitors can continue when it stops."],
    disabled: ["Detection is closed for visitors", "The person who runs Lumen turned it off."],
    admin: ["Your turn was ended", "The person who runs Lumen ended it."],
    failed: ["Detection stopped by itself", "Something went wrong on the Lumen computer. You can try again."],
    moved: ["Detection moved to another tab", "Your account continued there."],
    signed_out: ["You are signed out", "Reload the page and sign in again."],
    full: ["The line is full", "Try again in a few minutes."],
    busy: ["Another visitor is using detection", "Try again in a few minutes."],
    too_many: ["That was a bit fast", "Wait a moment and try again."],
    unavailable: ["Detection is not available now", "Try again in a moment."],
    ended: ["Your turn ended", "You can start again."],
  };
  const BLOCKED = {
    training: "A model is being trained on this computer. You keep your place.",
    live: "The site camera is being watched right now. You keep your place.",
    paused: "Visitor detection is paused. You keep your place.",
    memory: "The computer is busy at the moment. You keep your place.",
  };
  const CAMERA_ERRORS = {
    NotAllowedError: ["The camera is blocked",
      "Allow the camera for this site in your browser, usually with the icon next to the address, then try again."],
    NotFoundError: ["No camera was found", "Connect a camera and try again."],
    OverconstrainedError: ["That camera is not available", "Choose another one and try again."],
    NotReadableError: ["Another program is using the camera", "Close the other program or tab and try again."],
    InsecureContext: ["The browser hides the camera here", "Open Lumen with its https address."],
  };

  const clock = (seconds) => {
    const whole = Math.max(0, Math.ceil(seconds));
    return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
  };
  const about = (seconds) => (seconds < 90 ? "about a minute" : `about ${Math.ceil(seconds / 60)} minutes`);

  // Show one state on the stage. `choices` are [text, action] pairs; the first one stands out.
  let shown = "";
  const say = (state, heading, text = "", choices = []) => {
    const key = [state, heading, text, ...choices.map((item) => item[0])].join("|");
    root.dataset.state = state;
    if (key === shown) return;
    const newHeading = title.textContent !== heading;
    shown = key;
    title.textContent = heading;
    detail.textContent = text;
    // Rebuilding a button would take the focus away, so change them only when they differ.
    const texts = choices.map((item) => item[0]).join("|");
    if (actions.dataset.texts !== texts) {
      actions.dataset.texts = texts;
      actions.replaceChildren(...choices.map(([label], index) => {
        const button = make("button", `lumen-guest__button${index ? "" : " lumen-guest__button--main"}`, null, label);
        button.addEventListener("click", () => current[index][1]());
        return button;
      }));
    }
    current = choices;
    // Screen readers hear what changed, not every second of a countdown.
    if (newHeading) announcer.textContent = text ? `${heading}. ${text}` : heading;
  };
  let current = [];

  const cameraOn = (on) => {
    live.hidden = bar.hidden = screen.hidden = !on;
    // effects.js stops every decoration while this is set.
    if (on) page.dataset.lumenCamera = "on"; else delete page.dataset.lumenCamera;
  };
  const clearNumbers = () => {
    for (const item of [speed, delay, objects, left]) item.textContent = "–";
    facts.textContent = badge.textContent = "";
    badge.hidden = true;
    chips.replaceChildren();
    events.replaceChildren();
    noEvents.hidden = false;
  };

  // ---------- Talking to Lumen ----------
  const call = async (action, { body, headers = {}, last = false, controller = null, limit = 8000 } = {}) => {
    const abort = controller || new AbortController();
    const timer = setTimeout(() => abort.abort(), limit);
    try {
      return await fetch(`${root.dataset.path}?do=${action}`, {
        method: "POST", body, credentials: "same-origin", keepalive: last, cache: "no-store",
        signal: last ? undefined : abort.signal,
        headers: { Authorization: `Bearer ${root.dataset.proof}`, "X-Lumen-Turn": turn, ...headers },
      });
    } finally {
      clearTimeout(timer);
    }
  };
  const tell = (action) => { call(action, { last: true }).catch(() => {}); };
  const ask = async (action) => {
    const answer = await call(action);
    if (answer.status === 401 || answer.status === 403) return { phase: "refused", reason: "signed_out" };
    const view = await answer.json().catch(() => ({ reason: "unavailable" }));
    if (view.poll) {
      settings = view;
      if (!choseQuality) qualityChoice.value = view.quality;
    }
    return view;
  };

  // ---------- The camera ----------
  const releaseCamera = (mine) => {
    if (mine.stream) mine.stream.getTracks().forEach((track) => track.stop());
    mine.stream = null;
    video.srcObject = null;
  };
  const openCamera = async (wanted) => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw Object.assign(new Error("no camera access"), { name: "InsecureContext" });
    }
    return navigator.mediaDevices.getUserMedia({
      audio: false, video: { ...wanted, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
    });
  };
  const useStream = async (mine, stream) => {
    mine.stream = stream;
    video.srcObject = stream;
    await video.play();
    const track = stream.getVideoTracks()[0];
    track.addEventListener("ended", () => {
      if (run === mine && mine.stream === stream) finish("error", "The camera was disconnected", "Connect it again, then start.");
    });
    const used = track.getSettings ? track.getSettings() : {};
    if (used.facingMode) facing = used.facingMode;
    const cameras = (await navigator.mediaDevices.enumerateDevices()).filter((item) => item.kind === "videoinput");
    cameraChoice.replaceChildren(...cameras.map((item, index) =>
      new Option(item.label || `Camera ${index + 1}`, item.deviceId, false, item.deviceId === used.deviceId)));
    cameraChoice.hidden = flipButton.hidden = cameras.length < 2;
  };

  // Turn everything off. Nothing of the pictures stays on the page.
  const quiet = () => {
    const mine = run;
    run = null;
    line += 1;
    if (mine) {
      releaseCamera(mine);
      mine.requests.forEach((request) => request.abort());
      mine.requests.clear();
      mine.takenAt.clear();
    }
    show.clearRect(0, 0, screen.width, screen.height);
    screen.width = screen.height = sent.width = sent.height = 1;
    cameraOn(false);
    clearNumbers();
  };
  const finish = (state, heading, text, choices = [["Start my camera", start]], action = "stop") => {
    const had = turn;
    quiet();
    if (had) tell(action);
    if (action === "stop") turn = "";
    say(state, heading, text, choices);
    leaveFull();
  };
  const ended = (reason) => {
    turn = "";
    const [heading, text] = REASONS[reason] || REASONS.ended;
    const again = reason === "signed_out" ? [["Reload the page", () => location.reload()]]
      : reason === "disabled" ? [["Check again", start]] : [["Start again", start]];
    finish(`ended-${reason}`, heading, text, again);
  };

  // ---------- Getting a turn ----------
  const giveUp = () => {
    line += 1;
    tell("leave");
    off();
  };
  const off = () => say("off", "Your camera is off",
    "Lumen shows what it recognizes: people, phones, helmets, and safety vests.", [["Start my camera", start]]);

  // Follow the line until our turn comes. The camera stays off meanwhile.
  const follow = async (view) => {
    const mine = line += 1;
    while (line === mine && !closed) {
      if (view.phase === "waiting") {
        const first = view.blocked ? BLOCKED[view.blocked]
          : view.seconds > 0 ? `You just had a turn. You can start again in ${Math.ceil(view.seconds)} seconds.`
            : "Another visitor is currently using AI detection.";
        const guess = view.estimate ? ` Estimated wait: up to ${about(view.estimate)}.` : "";
        say("waiting", `You are number ${view.position} in the queue`, first + guess, [["Leave the queue", giveUp]]);
      } else if (view.phase === "reserved") {
        const until = performance.now() + view.seconds * 1000;
        while (line === mine && performance.now() < until) {
          const seconds = Math.ceil((until - performance.now()) / 1000);
          say("reserved", "Your turn is ready", `Start within ${seconds} seconds.`,
            [["Start my camera", start], ["Give up my turn", giveUp]]);
          await wait(500);
        }
      } else {
        if (view.phase === "refused") ended(view.reason);
        else if (view.phase === "none") say("missed", "Your reserved time passed",
          "Someone else may go first now. You can join the line again.", [["Join again", start]]);
        else off();
        return;
      }
      if (line !== mine) return;
      await wait(view.phase === "waiting" && view.position > 1 ? settings.poll * 1000 : 2000);
      if (line !== mine) return;
      try {
        view = await ask("status");
        if (view.reason === "too_many") view = { ...view, phase: "waiting", position: 1 };
      } catch {
        say("reconnecting", "Reconnecting…", "You keep your place for a moment.", [["Leave the queue", giveUp]]);
        await wait(2000);
        view = { phase: "waiting", position: 1, seconds: 0 };
      }
    }
  };

  const start = async (takeOver = false) => {
    if (run || closed) return;
    line += 1;
    const mine = run = {
      stream: null, frame: 0, shown: 0, firstFrame: 0, failures: 0, failedAt: 0, takenAt: new Map(),
      requests: new Set(), pacer: new Pacer(), auto: null, level: "medium", sentTimes: [], events: "",
      switching: false,
    };
    say("asking", "Checking for a free place…");
    let view;
    try {
      view = await ask(takeOver === true ? "takeover" : "request");
      for (let tries = 0; run === mine && view.phase === "waiting" && view.soon && tries < 8; tries += 1) {
        await wait(1000);
        if (run === mine) view = await ask("status");
      }
    } catch {
      run = null;
      say("error", "Lumen does not answer", "Check your connection and try again.", [["Try again", start]]);
      return;
    }
    if (run !== mine) return;
    if (view.phase === "elsewhere") {
      run = null;
      say("elsewhere", "You are using detection somewhere else",
        "Your account has it open in another tab or on another device.", [["Use it here", () => start(true)], ["Not now", off]]);
      return;
    }
    if (view.phase !== "reserved" && view.phase !== "active") {
      run = null;
      if (view.phase === "waiting") follow(view); else ended(view.reason || "ended");
      return;
    }
    if (view.phase === "active") turn = view.turn;
    try {
      say("permission", "Allow the camera", "Your browser asks for permission. Lumen never asks for the microphone.",
        [["Cancel", () => { finish("off", "Your camera is off", "", undefined); tell("leave"); }]]);
      const stream = await openCamera(cameraChoice.value ? { deviceId: { exact: cameraChoice.value } } : { facingMode: facing });
      if (run !== mine) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      await useStream(mine, stream);
      if (view.phase === "reserved") {
        view = await ask("begin");
        if (run !== mine) return;
        if (view.phase !== "active") {
          quiet();
          if (view.phase === "waiting" || view.phase === "reserved") follow(view);
          else ended(view.reason || "unavailable");
          return;
        }
        turn = view.turn;
      }
      // Lumen drops pictures with an old number, so count on after a pause or in a new tab.
      mine.frame = mine.shown = view.frame;
      mine.firstFrame = view.frame + 1;
    } catch (error) {
      if (run !== mine) return;
      cameraChoice.replaceChildren();
      const [heading, text] = CAMERA_ERRORS[error.name] || ["The camera could not be opened", "Try again or choose another camera."];
      finish("error", heading, text, [["Try again", start]]);
      tell("leave");
      return;
    }
    const begin = starting(navigator.connection);
    mine.auto = new AutoQuality(begin.level, begin.highest);
    applyQuality(mine);
    cameraOn(true);
    say("loading", "Loading the AI models…", "This takes a few seconds.");
    pump(mine);
    watch(mine);
  };

  // ---------- Pictures ----------
  const applyQuality = (mine) => {
    mine.level = qualityChoice.value === "auto" ? mine.auto.level : qualityChoice.value;
  };
  const failure = (mine) => {
    const now = performance.now();
    if (!mine.failures) mine.failedAt = now;
    mine.failures += 1;
    mine.auto.failure(now);
    mine.resumeAt = now + (mine.failures > 1 ? backoff(mine.failures - 1) : 0);
    if (mine.failures > 2) badge.textContent = "Reconnecting…";
    // The camera must not stay on when nobody can see the result.
    if (now - mine.failedAt > 20000) finish("error", "The connection to Lumen was lost",
      "Your camera is off. Check your connection and try again.", [["Try again", start]]);
  };
  const picture = async (blob) => {
    if (window.createImageBitmap) return createImageBitmap(blob);
    const image = new Image();
    image.src = URL.createObjectURL(blob);
    try {
      await (image.decode ? image.decode() : new Promise((done, failed) => { image.onload = done; image.onerror = failed; }));
    } finally {
      URL.revokeObjectURL(image.src);
    }
    return image;
  };
  const draw = (source, width, height) => {
    if (screen.width !== width || screen.height !== height) {
      screen.width = width;
      screen.height = height;
      stage.style.setProperty("--lumen-guest-shape", `${width} / ${height}`);
    }
    show.drawImage(source, 0, 0, width, height);
  };

  const exchange = async (mine) => {
    const level = mine.level, [width, height] = fit(video.videoWidth, video.videoHeight, level);
    if (sent.width !== width || sent.height !== height) {
      sent.width = width;
      sent.height = height;
    }
    pen.drawImage(video, 0, 0, width, height);
    const taken = performance.now(), frame = mine.frame += 1;
    if (!mine.result) draw(sent, width, height);
    const request = new AbortController();
    mine.requests.add(request);
    try {
      const blob = await new Promise((resolve) => sent.toBlob(resolve, "image/jpeg", PROFILES[level].jpeg));
      if (run !== mine || !blob) return;
      mine.takenAt.set(frame, taken);
      mine.sentTimes.push(taken);
      mine.sentSize = [width, height];
      const began = performance.now();
      const answer = await call("picture", {
        body: blob, controller: request, limit: 6000,
        headers: { "Content-Type": "image/jpeg", "X-Lumen-Frame": String(frame), "X-Lumen-Quality": level },
      });
      if (run !== mine) return;
      if (answer.status === 410) return ended((await answer.json()).reason);
      if (answer.status === 401 || answer.status === 403) return ended("signed_out");
      if (answer.status === 429) {
        mine.resumeAt = performance.now() + 1000 * Number(answer.headers.get("Retry-After") || 1);
        return;
      }
      if (!answer.ok) throw new Error(`Lumen answered ${answer.status}`);
      const state = JSON.parse(answer.headers.get("X-Lumen-State"));
      const body = answer.status === 200 ? await answer.blob() : null;
      if (run !== mine) return;
      mine.failures = 0;
      mine.auto.trip(Math.max(0, performance.now() - began - state.held));
      mine.endsAt = performance.now() + state.seconds * 1000;
      if (body) await result(mine, state, body);
      else if (!mine.result) say(state.status === "warming" ? "warming" : "loading",
        state.status === "warming" ? "Almost ready…" : "Loading the AI models…", "This takes a few seconds.");
      listEvents(mine, state.events);
    } catch {
      if (run === mine && !mine.switching) failure(mine);
    } finally {
      mine.requests.delete(request);
    }
  };

  const result = async (mine, state, body) => {
    // Answers can arrive out of order, and some still belong to the camera used before.
    if (state.frame <= mine.shown || state.frame < mine.firstFrame) return;
    mine.shown = state.frame;
    const image = await picture(body);
    if (run === mine && state.frame === mine.shown) {
      draw(image, image.width, image.height);
      if (root.dataset.state !== "active") say("active", "Detection is on");
      const now = performance.now();
      if (mine.takenAt.has(state.frame)) mine.auto.result(now, now - mine.takenAt.get(state.frame));
      for (const old of mine.takenAt.keys()) if (old <= state.frame) mine.takenAt.delete(old);
      mine.result = state;
    }
    if (image.close) image.close();
  };

  const listEvents = (mine, items) => {
    const key = items.map((item) => item.id).join();
    if (key === mine.events) return;
    mine.events = key;
    noEvents.hidden = items.length > 0;
    mine.times = mine.times || {};
    events.replaceChildren(...items.slice().reverse().map((item) => {
      mine.times[item.id] = mine.times[item.id] || new Date().toLocaleTimeString();
      return make("li", "", null, `${mine.times[item.id]} · ${item.text}`);
    }));
  };

  // One clock starts every picture, so more requests never mean a higher rate.
  const pump = async (mine) => {
    while (run === mine) {
      if (!root.isConnected) return leave();
      const now = performance.now();
      if (mine.switching || video.readyState < 2 || now < (mine.resumeAt || 0)) {
        await wait(50);
        continue;
      }
      const profile = PROFILES[mine.level];
      const pause = mine.pacer.wait(now, profile.fps, mine.requests.size, Math.min(profile.requests, settings.requests));
      if (pause) await wait(Math.max(4, pause)); else exchange(mine);
    }
  };

  // Refresh the numbers once a second. Every one of them is measured.
  const watch = async (mine) => {
    while (run === mine) {
      const now = performance.now();
      if (qualityChoice.value === "auto") {
        mine.auto.decide(now);
        applyQuality(mine);
      }
      if (mine.result) {
        const { fps, objects: count, classes } = mine.result;
        speed.textContent = `${fps.toFixed(1)} fps`;
        objects.textContent = String(count);
        delay.textContent = mine.auto.delay === null ? "–" : `${Math.round(mine.auto.delay)} ms`;
        const wanted = Object.entries(classes).map(([name, amount]) => `${name} ${amount}`);
        if (chips.dataset.texts !== wanted.join("|")) {
          chips.dataset.texts = wanted.join("|");
          chips.replaceChildren(...wanted.map((text) => make("li", "", null, text)));
        }
      }
      if (mine.endsAt) {
        const seconds = (mine.endsAt - now) / 1000;
        left.textContent = clock(seconds);
        const quality = mine.auto.connection(now);
        badge.textContent = mine.failures > 2 ? "Reconnecting…"
          : seconds <= 60 ? `Your turn ends in ${clock(seconds)}`
            : quality === "weak" ? "Weak connection" : "";
        badge.hidden = !badge.textContent;
        mine.sentTimes = mine.sentTimes.filter((time) => now - time <= 3000);
        const words = { good: "good", fair: "fair", weak: "weak" }[quality];
        const name = `${mine.level} quality${qualityChoice.value === "auto" ? " (automatic)" : ""}`;
        facts.textContent = [
          mine.sentSize && `Sending ${mine.sentSize[0]}×${mine.sentSize[1]}`,
          `${(mine.sentTimes.length / 3).toFixed(1)} sent and ${mine.auto.rate(now).toFixed(1)} shown per second`,
          name, words && `${words} connection`,
        ].filter(Boolean).join(" · ");
      }
      await wait(1000);
    }
  };

  // ---------- Controls ----------
  const switchCamera = async (wanted) => {
    const mine = run;
    if (!mine || !mine.stream || mine.switching) return;
    const before = mine.stream.getVideoTracks()[0].getSettings().deviceId;
    mine.switching = true;
    flipButton.disabled = cameraChoice.disabled = true;
    // The turn goes on. Answers to pictures from the old camera are no longer shown.
    mine.firstFrame = mine.frame + 1;
    mine.requests.forEach((request) => request.abort());
    releaseCamera(mine);
    show.clearRect(0, 0, screen.width, screen.height);
    try {
      let stream, problem = "";
      try {
        stream = await openCamera(wanted);
      } catch (error) {
        // Go back to the camera that worked.
        problem = (CAMERA_ERRORS[error.name] || ["That camera could not be opened"])[0];
        stream = await openCamera(before ? { deviceId: { exact: before } } : {});
      }
      if (run !== mine) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      await useStream(mine, stream);
      if (problem) announcer.textContent = `${problem}. The other camera continues.`;
    } catch (error) {
      if (run !== mine) return;
      const [heading, text] = CAMERA_ERRORS[error.name] || ["The camera could not be opened", "Try again."];
      finish("error", heading, text, [["Try again", start]]);
    } finally {
      mine.switching = false;
      flipButton.disabled = cameraChoice.disabled = false;
    }
  };

  const fullElement = () => document.fullscreenElement || document.webkitFullscreenElement;
  const showFull = () => {
    const on = fullElement() === shell || shell.classList.contains("lumen-guest--full");
    fullButton.textContent = on ? "Leave full screen" : "Full screen";
    fullButton.setAttribute("aria-pressed", String(on));
  };
  function leaveFull() {
    shell.classList.remove("lumen-guest--full");
    if (fullElement() === shell) (document.exitFullscreen || document.webkitExitFullscreen).call(document);
    showFull();
  }
  const enterFull = async () => {
    const enter = shell.requestFullscreen || shell.webkitRequestFullscreen;
    try {
      if (!enter) throw new Error("not supported");
      await enter.call(shell);
    } catch {
      // iPhones allow this for videos only, so fill the window instead.
      shell.classList.add("lumen-guest--full");
    }
    showFull();
  };

  stopButton.addEventListener("click", () => finish("stopped", "Your camera is off",
    "Nothing was saved. If nobody is waiting, you can continue your turn."));
  flipButton.addEventListener("click", () => {
    const next = facing === "environment" ? "user" : "environment";
    const other = [...cameraChoice.options].find((item) => !item.selected);
    // Phones know front and back. Elsewhere take the next camera in the list.
    const track = run && run.stream && run.stream.getVideoTracks()[0].getSettings();
    switchCamera(track && track.facingMode ? { facingMode: { exact: next } } : { deviceId: { exact: other.value } });
  });
  cameraChoice.addEventListener("change", () => switchCamera({ deviceId: { exact: cameraChoice.value } }));
  qualityChoice.addEventListener("change", () => {
    choseQuality = true;
    if (!run || !run.auto) return;
    if (qualityChoice.value === "auto") run.auto = new AutoQuality(run.level);
    applyQuality(run);
  });
  fullButton.addEventListener("click", () => (fullButton.getAttribute("aria-pressed") === "true" ? leaveFull() : enterFull()));

  const onHidden = () => {
    // The camera goes off at once when the page is not visible. Lumen keeps the turn for a few
    // seconds, and only a click turns the camera on again.
    if (document.hidden && run && run.stream) {
      quiet();
      leaveFull();
      say("paused", "Paused", "Your camera went off when you left this page.", [["Continue", start], ["Stop", () => finish("stopped", "Your camera is off", "Nothing was saved.")]]);
    }
  };
  // The page goes away, or into the browser's memory for the Back button.
  const onGone = () => {
    if (!run && !turn && root.dataset.state !== "waiting" && root.dataset.state !== "reserved") return;
    const had = turn;
    quiet();
    tell(had ? "stop" : "leave");
    turn = "";
    off();
  };
  const onKey = (event) => {
    if (event.key === "Escape" && shell.classList.contains("lumen-guest--full")) leaveFull();
  };
  const leave = () => {
    if (closed) return;
    closed = true;
    onGone();
    leaveFull();
    observer.disconnect();
    window.removeEventListener("pagehide", onGone);
    document.removeEventListener("visibilitychange", onHidden);
    document.removeEventListener("keydown", onKey);
    document.removeEventListener("fullscreenchange", showFull);
    document.removeEventListener("webkitfullscreenchange", showFull);
    if (window.lumenStopGuestCamera === leave) delete window.lumenStopGuestCamera;
  };
  const observer = new MutationObserver(() => {
    if (!root.isConnected) leave();
  });
  observer.observe(document.body, { childList: true, subtree: true });
  window.addEventListener("pagehide", onGone);
  document.addEventListener("visibilitychange", onHidden);
  document.addEventListener("keydown", onKey);
  document.addEventListener("fullscreenchange", showFull);
  document.addEventListener("webkitfullscreenchange", showFull);
  window.lumenStopGuestCamera = leave;

  quiet();
  off();
})();
