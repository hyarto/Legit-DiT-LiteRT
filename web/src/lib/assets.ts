import { candidates, isOffline, setActiveSource } from "./source";

export interface DitIo {
  latent_nhwc: number[];
  pose_mask_nhwc: number[];
  global_onehot: number[];
  local_onehot: number[];
  sampling: { steps: number; shift: number };
  /** vocabulary file of this variant (only the mask-refine students have their own) */
  attributes?: string;
}

export interface Manifest {
  files: Record<string, { kind: string; bytes: number; sha256: string; variant?: string; attributes?: string; steps?: number; batch?: number; act_peak_bytes?: number }>;
  /** I/O spec of the original students */
  dit: DitIo;
  /** per-variant I/O spec (the mask-refine students have bigger one-hot tables) */
  dit_variants?: Record<string, DitIo>;
}

/** I/O spec for a variant key (`original`, `maskrefine`, `maskrefine-cfg4`, …); old releases without `dit_variants` → `dit`. */
export const ditIo = (m: Manifest, variant: string): DitIo => m.dit_variants?.[variant] ?? m.dit;

export type Progress = (info: { name: string; loaded: number; total: number; phase: "cache" | "download" | "verify" }) => void;

const CACHE_NAME = "legit-dit-litert-v1";
/** manifest / vocabulary copies – kept separately so "clear cached weights" does not break offline start-up */
const META_CACHE = "legit-dit-meta-v1";
const META_PREFIX = "/__legit_meta/";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/**
 * manifest.json / attributes.json: try every source in turn (a static host answers with index.html, a blocked host
 * times out – both just move on); remember the last good copy so the installed PWA also starts without a network.
 */
export async function fetchJson<T>(name: string): Promise<T> {
  let lastErr: unknown = null;
  const meta = typeof caches !== "undefined" ? await caches.open(META_CACHE).catch(() => null) : null;
  if (!isOffline()) {
    for await (const c of candidates(name)) {
      const ac = new AbortController();
      const timer = setTimeout(() => ac.abort(), 9000);
      try {
        const res = await fetch(c.url, { cache: "no-cache", signal: ac.signal });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const text = await res.text();
        const json = JSON.parse(text) as T;
        meta?.put(META_PREFIX + name, new Response(text, { headers: { "content-type": "application/json" } })).catch(() => {});
        setActiveSource(c.label);
        return json;
      } catch (e) {
        lastErr = ac.signal.aborted ? new Error(`${c.label}: timeout`) : e;
      } finally { clearTimeout(timer); }
    }
  }
  const hit = await meta?.match(META_PREFIX + name);
  if (hit) return (await hit.json()) as T;
  throw new Error(isOffline() ? `You are offline and ${name} has not been saved on this device yet.` : `Failed to fetch ${name}: ${lastErr instanceof Error ? lastErr.message : lastErr}`);
}

/** The last good copy of manifest.json / attributes.json saved on this device (null if there is none). */
export async function getCachedJson<T>(name: string): Promise<T | null> {
  try {
    if (typeof caches === "undefined") return null;
    const hit = await (await caches.open(META_CACHE)).match(META_PREFIX + name);
    return hit ? ((await hit.json()) as T) : null;
  } catch { return null; }
}

async function sha256Hex(buf: Uint8Array): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", buf as BufferSource);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function openCache(): Promise<Cache | null> {
  try {
    return typeof caches !== "undefined" ? await caches.open(CACHE_NAME) : null;
  } catch {
    return null;
  }
}

// ------------------------------------------------------------------ download helpers
const CHUNK = 32 * 1024 * 1024;
const PARALLEL = 4;
/** a connection that delivers nothing for this long is dropped and retried */
const STALL_MS = 20_000;

/** Read a response body into `sink`, aborting (and throwing) if it stalls. */
async function pump(res: Response, ac: AbortController, sink: (v: Uint8Array) => void) {
  const reader = res.body!.getReader();
  let timer = setTimeout(() => ac.abort(), STALL_MS);
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      clearTimeout(timer);
      timer = setTimeout(() => ac.abort(), STALL_MS);
      sink(value);
    }
  } finally { clearTimeout(timer); }
}

/**
 * Parallel `Range` download in 32 MB pieces.  Each piece is a short request, so edge-function time limits
 * and flaky connections only cost one piece (retried), not the whole 240 MB file.
 * Returns null when the server does not honour Range (caller falls back to a single stream).
 */
async function downloadRanged(url: string, name: string, total: number, onProgress?: Progress): Promise<Uint8Array | null> {
  const buf = new Uint8Array(total);
  const pieces: [number, number][] = [];
  for (let s = 0; s < total; s += CHUNK) pieces.push([s, Math.min(s + CHUNK, total) - 1]);
  let loaded = 0, next = 0, unsupported = false, failed: Error | null = null;
  const report = () => onProgress?.({ name, loaded, total, phase: "download" });

  const fetchPiece = async ([a, b]: [number, number]) => {
    for (let attempt = 0; ; attempt++) {
      let got = 0;
      const ac = new AbortController();
      try {
        const res = await fetch(url, { headers: { Range: `bytes=${a}-${b}` }, signal: ac.signal });
        if (res.status === 200) { unsupported = true; res.body?.cancel().catch(() => {}); return; }
        if (res.status !== 206 || !res.body) throw new Error(`HTTP ${res.status}`);
        await pump(res, ac, (value) => {
          if (a + got + value.byteLength > b + 1) throw new Error("range overflow");
          buf.set(value, a + got); got += value.byteLength; loaded += value.byteLength; report();
        });
        if (got !== b - a + 1) throw new Error(`short piece ${got}/${b - a + 1}`);
        return;
      } catch (e) {
        loaded -= got;
        const msg = ac.signal.aborted ? "stalled" : e instanceof Error ? e.message : String(e);
        if (attempt >= 3 || failed) throw new Error(`Failed to download ${name} (bytes ${a}-${b}): ${msg}`);
        await sleep(600 * 2 ** attempt);
      }
    }
  };
  const worker = async () => {
    while (!unsupported && !failed) {
      const i = next++;
      if (i >= pieces.length) return;
      try { await fetchPiece(pieces[i]); } catch (e) { failed = e as Error; throw e; }
    }
  };
  // the first piece alone decides whether Range works at all
  await fetchPiece(pieces[0]); next = 1;
  if (unsupported) return null;
  await Promise.all(Array.from({ length: Math.min(PARALLEL, pieces.length - 1) }, worker));
  return unsupported ? null : buf;
}

async function downloadStream(url: string, name: string, total: number, onProgress?: Progress): Promise<Uint8Array> {
  const ac = new AbortController();
  const res = await fetch(url, { signal: ac.signal });
  if (!res.ok || !res.body) throw new Error(`Failed to download ${name}: HTTP ${res.status}`);
  const buf = new Uint8Array(total);
  let off = 0;
  try {
    await pump(res, ac, (value) => {
      if (off + value.byteLength > buf.byteLength) throw new Error(`${name}: larger than manifest says`);
      buf.set(value, off);
      off += value.byteLength;
      onProgress?.({ name, loaded: off, total, phase: "download" });
    });
  } catch (e) {
    throw ac.signal.aborted ? new Error(`${name}: download stalled`) : e;
  }
  if (off !== total) throw new Error(`${name}: truncated download (${off}/${total} bytes)`);
  return buf;
}

const keyOf = (sha: string) => `/__legit_weights/${sha}`;

/**
 * Download a release asset (with progress), verify its sha256 against the manifest and keep it in
 * Cache Storage keyed by the hash, so replaced weights are picked up automatically and unchanged
 * ones are never downloaded twice.  Sources (edge function / ghproxy mirrors, see source.ts) are tried in order;
 * a failure *or a wrong hash* moves on to the next one.
 */
export async function loadWeights(
  name: string,
  meta: { bytes: number; sha256: string },
  onProgress?: Progress,
  onSource?: (label: string) => void,
): Promise<Uint8Array> {
  const key = keyOf(meta.sha256);
  const cache = await openCache();

  if (cache) {
    const hit = await cache.match(key);
    if (hit) {
      onProgress?.({ name, loaded: 0, total: meta.bytes, phase: "cache" });
      const buf = new Uint8Array(await hit.arrayBuffer());
      if (buf.byteLength === meta.bytes) {
        onProgress?.({ name, loaded: meta.bytes, total: meta.bytes, phase: "cache" });
        return buf;
      }
      await cache.delete(key);
    }
  }
  if (isOffline()) throw new Error(`${name} is not saved on this device and you are offline. Open ⚙ Settings → App & offline while connected to save the models.`);

  let lastErr: unknown = null;
  for await (const c of candidates(name, meta.sha256)) {
    try {
      onSource?.(c.label); setActiveSource(c.label);
      onProgress?.({ name, loaded: 0, total: meta.bytes, phase: "download" });
      const buf = (await downloadRanged(c.url, name, meta.bytes, onProgress)) ?? (await downloadStream(c.url, name, meta.bytes, onProgress));
      onProgress?.({ name, loaded: buf.byteLength, total: meta.bytes, phase: "verify" });
      const got = await sha256Hex(buf);
      if (got !== meta.sha256) throw new Error(`${name}: sha256 mismatch from ${c.label} (got ${got.slice(0, 12)}…)`);
      if (cache) {
        try {
          await cache.put(key, new Response(buf as unknown as BodyInit, { headers: { "content-type": "application/octet-stream" } }));
          await dropStale(cache, name, meta.sha256);
        } catch {
          /* quota exceeded etc. – not fatal */
        }
      }
      return buf;
    } catch (e) {
      lastErr = e;
      console.warn(`[legit] ${name} via ${c.label} failed:`, e);
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(`Failed to download ${name}`);
}

// remember which hash belongs to which file name so replaced weights do not pile up in the cache
async function dropStale(cache: Cache, name: string, sha: string) {
  const idxKey = "/__legit_weights/index.json";
  const idx: Record<string, string> = (await (await cache.match(idxKey))?.json().catch(() => null)) ?? {};
  if (idx[name] && idx[name] !== sha) await cache.delete(keyOf(idx[name]));
  idx[name] = sha;
  await cache.put(idxKey, new Response(JSON.stringify(idx), { headers: { "content-type": "application/json" } }));
}

/** Which of `names` are already stored on this device (matching the manifest's current hash). */
export async function cachedNames(manifest: Manifest, names: string[]): Promise<Set<string>> {
  const out = new Set<string>();
  const cache = await openCache();
  if (!cache) return out;
  for (const n of names) {
    const m = manifest.files[n];
    if (m && (await cache.match(keyOf(m.sha256)))) out.add(n);
  }
  return out;
}

export async function clearWeightCache() {
  return caches.delete(CACHE_NAME);
}

export async function deleteWeight(manifest: Manifest, name: string) {
  const m = manifest.files[name];
  const cache = await openCache();
  if (m && cache) await cache.delete(keyOf(m.sha256));
}
