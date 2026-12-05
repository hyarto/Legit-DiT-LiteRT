/* Legit-DiT LiteRT – service worker (hand written, no build step).  Bump SW_VERSION when this file's logic changes.
 *
 * What it caches (so the installed app starts and runs without a network):
 *   - the app shell: index.html + every asset it references (found by parsing index.html, so no build-time manifest is needed)
 *   - /wasm/*  the LiteRT.js runtime (large, immutable per package version)
 *   - icons / manifest
 * What it never touches:
 *   - /api/*, cross-origin requests (ghproxy mirrors, GitHub) and Range requests – the model weights are downloaded, verified
 *     (sha256) and stored by the page itself in Cache Storage ("legit-dit-litert-v1" + "legit-dit-meta-v1"), not by this worker.
 *
 * UPGRADES replace *code only*.  This worker only ever creates / deletes caches named "legit-shell-*" and "legit-wasm-*";
 * the model caches ("legit-dit-*") are never opened, listed or deleted here, whatever the version.  An upgrade downloads
 * index.html + the new hashed JS/CSS (≈1–2 MB) into the shell cache *first*, and only then flips index.html to the new
 * build, so the installed app is never left half-updated – and the previous build's files are kept for one more
 * generation, so a tab that is still running the old build can keep lazy-loading its chunks until it reloads.
 */
const SW_VERSION = 3;
const SHELL = "legit-shell-v1";
const WASM = "legit-wasm-2.6.0";
const INDEX = new URL("./", self.registration.scope).href;
const EXTRA = ["manifest.webmanifest", "icons/icon-192.png", "icons/icon-512.png", "icons/icon-maskable-512.png", "icons/apple-touch-icon.png", "icons/favicon-32.png", "icons/icon.svg"]
  .map((p) => new URL(p, INDEX).href);
const NAV_TIMEOUT_MS = 4000;

const sameOrigin = (u) => new URL(u).origin === self.location.origin;
const rel = (u) => new URL(u).pathname.slice(new URL(INDEX).pathname.length); // path below the scope

const GEN = new URL("__shell-gen.json", INDEX).href; // {cur: [asset urls], prev: [asset urls]} – which builds' files are kept

async function readGen(cache) {
  try { const r = await cache.match(GEN); return r ? await r.json() : { cur: [], prev: [] }; } catch { return { cur: [], prev: [] }; }
}

/**
 * Store index.html and everything it references.  Resolves to { changed, complete, assets }:
 *   changed  – the set of referenced assets differs from what the cached index.html referenced (a new build is out)
 *   complete – every referenced file is in the cache.  A new build is only *activated* (index.html replaced) when it is
 *              complete, so offline starts never see an index.html whose scripts are missing.
 */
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
  let complete = true;
  for (const u of [...urls, ...EXTRA]) {
    if (await cache.match(u)) continue;
    try { await cache.add(new Request(u, { cache: "reload" })); } catch { if (urls.has(u)) complete = false; /* extras: retried on the next visit */ }
  }
  const gen = await readGen(cache);
  const mine = [...urls].filter((u) => rel(u).startsWith("assets/"));
  const same = mine.length === gen.cur.length && mine.every((u) => gen.cur.includes(u));
  const changed = !same && gen.cur.length > 0;
  if (complete) {
    await cache.put(INDEX, res);
    const next = same ? gen : { cur: mine, prev: gen.cur };
    if (!same) await cache.put(GEN, new Response(JSON.stringify(next), { headers: { "content-type": "application/json" } }));
    const keep = new Set([...next.cur, ...next.prev]);
    for (const req of await cache.keys()) {
      if (rel(req.url).startsWith("assets/") && !keep.has(req.url)) await cache.delete(req);
    }
  }
  const assets = [...urls].map((u) => new URL(u).pathname);
  for (const c of await self.clients.matchAll({ includeUncontrolled: true })) c.postMessage({ type: "shell", assets, changed, complete });
  return { changed, complete, assets };
}

async function checkShell() {
  const res = await fetch(INDEX, { cache: "no-store" });
  if (res.ok && /html/.test(res.headers.get("content-type") || "")) return ingest(res);
  throw new Error(`index.html answered ${res.status}`);
}

/** Drop the cached app code (shell only – never the models) and fetch it again. */
async function repairShell() {
  await caches.delete(SHELL);
  return checkShell();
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
  const d = e.data;
  const kind = typeof d === "string" ? d : d && d.type;
  const id = d && typeof d === "object" ? d.id : undefined;
  const reply = (msg) => e.source?.postMessage({ ...msg, id });
  if (kind === "check-shell" || kind === "repair") {
    // the page asks explicitly (Settings → Check for updates): answer with what was found, errors included
    e.waitUntil((kind === "repair" ? repairShell() : checkShell())
      .then((r) => reply({ type: "shell-checked", ok: true, ...r }))
      .catch((err) => reply({ type: "shell-checked", ok: false, error: String((err && err.message) || err) })));
  } else if (kind === "skip-waiting") self.skipWaiting();
  else if (kind === "version") reply({ type: "version", v: SW_VERSION });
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
