/* Legit-DiT LiteRT – service worker (hand written, no build step).  Bump SW_VERSION when this file's logic changes.
 *
 * What it caches (so the installed app starts and runs without a network):
 *   - the app shell: index.html + every asset it references (found by parsing index.html, so no build-time manifest is needed)
 *   - /wasm/*  the LiteRT.js runtime (large, immutable per package version)
 *   - icons / manifest
 * What it never touches:
 *   - /api/*, cross-origin requests (ghproxy mirrors, GitHub) and Range requests – the model weights are downloaded, verified
 *     (sha256) and stored by the page itself in Cache Storage ("legit-dit-litert-v1"), not by this worker.
 */
const SW_VERSION = 2;
const SHELL = "legit-shell-v1";
const WASM = "legit-wasm-2.6.0";
const INDEX = new URL("./", self.registration.scope).href;
const EXTRA = ["manifest.webmanifest", "icons/icon-192.png", "icons/icon-512.png", "icons/icon-maskable-512.png", "icons/apple-touch-icon.png", "icons/favicon-32.png", "icons/icon.svg"]
  .map((p) => new URL(p, INDEX).href);
const NAV_TIMEOUT_MS = 4000;

const sameOrigin = (u) => new URL(u).origin === self.location.origin;
const rel = (u) => new URL(u).pathname.slice(new URL(INDEX).pathname.length); // path below the scope

/** Store index.html and everything it references; drop hashed assets that are no longer referenced; tell the pages. */
async function ingest(res) {
  const cache = await caches.open(SHELL);
  const html = await res.clone().text();
  const urls = new Set();
  for (const m of html.matchAll(/(?:src|href)=["']([^"']+)["']/g)) {
    try {
      const u = new URL(m[1], INDEX);
      if (u.origin === self.location.origin && !u.pathname.startsWith("/api/") && u.href !== INDEX) { u.hash = ""; urls.add(u.href); }
    } catch { /* not a URL */ }
  }
  for (const u of [...urls, ...EXTRA]) {
    if (await cache.match(u)) continue;
    try { await cache.add(new Request(u, { cache: "reload" })); } catch { /* offline or 404 – retried on the next visit */ }
  }
  await cache.put(INDEX, res);
  for (const req of await cache.keys()) {
    if (rel(req.url).startsWith("assets/") && !urls.has(req.url)) await cache.delete(req);
  }
  const assets = [...urls].map((u) => new URL(u).pathname);
  for (const c of await self.clients.matchAll({ includeUncontrolled: true })) c.postMessage({ type: "shell", assets });
}

async function checkShell() {
  const res = await fetch(INDEX, { cache: "no-cache" });
  if (res.ok && /html/.test(res.headers.get("content-type") || "")) await ingest(res);
}

self.addEventListener("install", (e) => {
  // the shell cache is runtime-managed (no versioned precache that must match), so taking over at once is safe
  self.skipWaiting();
  e.waitUntil(checkShell().catch(() => {}));
});

self.addEventListener("activate", (e) => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) {
      if ((k.startsWith("legit-wasm-") && k !== WASM) || (k.startsWith("legit-shell-") && k !== SHELL)) await caches.delete(k);
    }
    await self.clients.claim();
  })());
});

self.addEventListener("message", (e) => {
  if (e.data === "check-shell") e.waitUntil(checkShell().catch(() => {}));
  else if (e.data === "skip-waiting") self.skipWaiting();
  else if (e.data === "version") e.source?.postMessage({ type: "version", v: SW_VERSION });
});

async function cacheFirst(req, name) {
  const cache = await caches.open(name);
  const hit = await cache.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok && res.status === 200) cache.put(req, res.clone()).catch(() => {});
  return res;
}

async function staleWhileRevalidate(req) {
  const cache = await caches.open(SHELL);
  const hit = await cache.match(req);
  const net = fetch(req).then((res) => { if (res.ok) cache.put(req, res.clone()).catch(() => {}); return res; });
  if (hit) { net.catch(() => {}); return hit; }
  return net;
}

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET" || req.headers.has("range") || !sameOrigin(req.url)) return;
  const url = new URL(req.url);
  if (url.pathname.startsWith("/api/") || url.pathname === "/sw.js") return;

  // navigations: the network when it answers quickly (new deploys show up at once), the cached shell otherwise / offline
  if (req.mode === "navigate") {
    const network = fetch(req);
    // registered synchronously (the event is still alive): keep the worker running until the shell has been refreshed
    e.waitUntil(network.then((res) => (res.ok && /html/.test(res.headers.get("content-type") || "") ? ingest(res.clone()) : undefined)).catch(() => {}));
    e.respondWith((async () => {
      const cache = await caches.open(SHELL);
      const cached = await cache.match(INDEX);
      if (!cached) return network;
      const timeout = new Promise((r) => setTimeout(() => r(cached), NAV_TIMEOUT_MS));
      try { return await Promise.race([network, timeout]); } catch { return cached; }
    })());
    return;
  }

  const p = url.pathname;
  if (p.startsWith("/wasm/")) { e.respondWith(cacheFirst(req, WASM)); return; }
  if (p.startsWith("/assets/")) { e.respondWith(cacheFirst(req, SHELL)); return; }
  if (p === "/manifest.webmanifest" || p.startsWith("/icons/")) { e.respondWith(staleWhileRevalidate(req)); }
});
