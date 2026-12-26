// The server puts CONFIG above this line. This worker answers one kind of request only: opening a page of Lumen while there is
// no connection. Data, pictures, reports, sign-in, and Streamlit's own connection never pass through it.
self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    if (CONFIG.active) {
      const cache = await caches.open(CONFIG.cache);
      await cache.addAll(CONFIG.files.map((file) => new Request(file, { cache: "reload", credentials: "omit" })));
    }
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    for (const name of await caches.keys()) {
      if (name.startsWith("lumen-app-") && (!CONFIG.active || name !== CONFIG.cache)) await caches.delete(name);
    }
    if (!CONFIG.active) {
      await self.registration.unregister();
      return;
    }
    await self.clients.claim();
  })());
});

const noServer = new Set([502, 503, 504, 520, 521, 522, 523, 524, 530]);

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (!CONFIG.active || request.mode !== "navigate" || request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin || !CONFIG.pages.includes(url.pathname)) return;
  event.respondWith((async () => {
    try {
      const response = await fetch(request);
      // The tunnel answers with its own error page while Lumen is off.
      if (!noServer.has(response.status)) return response;
    } catch { /* No connection. */ }
    return (await caches.match(CONFIG.offline, { cacheName: CONFIG.cache })) ?? Response.error();
  })());
});
