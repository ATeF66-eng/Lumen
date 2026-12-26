(() => {
  const root = document.getElementById("lumen-live-camera");
  if (!root || root.dataset.started) return;
  root.dataset.started = "true";

  const status = root.querySelector("[role=status]");
  const offline = root.querySelector("[data-offline]");
  const canvas = root.querySelector("canvas");
  const context = canvas.getContext("2d");
  const decoder = new TextDecoder();
  const timeoutMs = 5000;
  const retryMs = 3000;
  const maxFrameBytes = 4 * 1024 * 1024;
  let controller;
  let retry;
  let deadline;
  let stopped = false;
  let authorized = false;
  // Looking back uses the same player and address. When it ends, the live picture comes back by itself.
  const replay = root.querySelector("[data-replay]");
  let lookBack = false;
  let playing = "Streaming";
  let busy = false;
  replay?.addEventListener("click", () => {
    if (lookBack || !authorized) return;
    lookBack = true;
    replay.disabled = true;
    clearTimeout(retry);
    controller?.abort();
    // While waiting for the next try nothing runs that could go on with it.
    if (!busy) connect();
  });

  function unavailable(message = "Live feed unavailable") {
    canvas.hidden = true;
    offline.hidden = false;
    if (status.textContent !== message) status.textContent = message;
  }

  function extendDeadline() {
    clearTimeout(deadline);
    deadline = setTimeout(() => {
      unavailable();
      controller.abort();
    }, timeoutMs);
  }

  async function displayFrames(reader, signal) {
    let pending = new Uint8Array();
    let frameLength = null;
    while (!signal.aborted) {
      const {value, done} = await reader.read();
      if (done) return;
      const combined = new Uint8Array(pending.length + value.length);
      combined.set(pending);
      combined.set(value, pending.length);
      pending = combined;
      while (pending.length) {
        if (frameLength === null) {
          const header = decoder.decode(pending.subarray(0, 1024));
          const end = header.indexOf("\r\n\r\n");
          if (end === -1 && pending.length < 1024) break;
          const match = /^(?:\r\n)?--lumen-frame\r\nContent-Type: image\/jpeg\r\nContent-Length: (\d+)$/i
            .exec(header.slice(0, end));
          frameLength = match ? Number(match[1]) : 0;
          if (!frameLength || frameLength > maxFrameBytes) throw new Error("Invalid frame header");
          pending = pending.subarray(end + 4);
        }
        if (pending.length < frameLength) break;
        const jpeg = new Blob([pending.subarray(0, frameLength)], {type: "image/jpeg"});
        pending = pending.subarray(frameLength);
        frameLength = null;
        const frame = await createImageBitmap(jpeg);
        try {
          if (signal.aborted) return;
          if (canvas.width !== frame.width || canvas.height !== frame.height) {
            canvas.width = frame.width;
            canvas.height = frame.height;
          }
          context.drawImage(frame, 0, 0);
          canvas.hidden = false;
          offline.hidden = true;
          if (status.textContent !== playing) status.textContent = playing;
          extendDeadline();
        } finally {
          frame.close();
        }
      }
    }
  }

  async function connect() {
    if (stopped || !root.isConnected) return;
    busy = true;
    controller = new AbortController();
    const options = {credentials: "same-origin", signal: controller.signal};
    extendDeadline();
    try {
      if (!authorized) {
        const response = await fetch(root.dataset.path, {
          ...options,
          method: "POST",
          headers: {Authorization: "Bearer " + root.dataset.proof},
        });
        if (response.status === 401 || response.status === 403) {
          unavailable("Live feed unavailable · Reopen this page to renew camera access");
          return;
        }
        if (response.status !== 204) throw new Error("Camera authorization unavailable");
        authorized = true;
      }

      // This GET is the player. A grant or response header is insufficient to show streaming.
      const past = lookBack;
      lookBack = false;
      playing = past ? "The last seconds, not live" : "Streaming";
      const response = await fetch(root.dataset.path + (past ? "?replay=1" : ""), options);
      if (!past && (response.status === 401 || response.status === 403)) {
        unavailable("Live feed unavailable · Reopen this page to renew camera access");
        return;
      }
      const streams = response.ok && response.body &&
          response.headers.get("Content-Type") === "multipart/x-mixed-replace; boundary=lumen-frame";
      // Nothing to look back at is no problem of the live picture.
      if (!streams && !past) throw new Error("Camera stream unavailable");
      if (streams) await displayFrames(response.body.getReader(), options.signal);
    } catch {
      // The same compact status covers worker downtime, missing frames, and invalid video.
    } finally {
      clearTimeout(deadline);
      controller.abort();
      busy = false;
    }
    if (stopped || !root.isConnected) return;
    if (lookBack || playing !== "Streaming") {
      if (!lookBack && replay) replay.disabled = false;
      connect();
      return;
    }
    unavailable();
    retry = setTimeout(connect, retryMs);
  }

  function stop() {
    stopped = true;
    observer.disconnect();
    window.removeEventListener("pagehide", stop);
    clearTimeout(retry);
    clearTimeout(deadline);
    controller?.abort();
    if (window.lumenStopLiveCamera === stop) delete window.lumenStopLiveCamera;
  }

  const observer = new MutationObserver(() => {
    if (!root.isConnected) stop();
  });
  observer.observe(document.body, {childList: true, subtree: true});
  window.lumenStopLiveCamera?.();
  window.lumenStopLiveCamera = stop;
  window.addEventListener("pagehide", stop);
  connect();
})();
