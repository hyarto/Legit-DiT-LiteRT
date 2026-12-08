import { downloadVerified } from "./download";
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

export type Progress = (info: { name: string; loaded: number; total: number; phase: "cache" | "download" | "verify"; /** transient status such as "retrying …" (cleared once bytes flow again) */ note?: string }) => void;

const CACHE_NAME = "legit-dit-litert-v1";
/** manifest / vocabulary copies – kept separately so "clear cached weights" does not break offline start-up */
const META_CACHE = "legit-dit-meta-v1";
const META_PREFIX = "/__legit_meta/";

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

async function openCache(): Promise<Cache | null> {
  try {
    return typeof caches !== "undefined" ? await caches.open(CACHE_NAME) : null;
  } catch {
    return null;
  }
}

const keyOf = (sha: string) => `/__legit_weights/${sha}`;

/** Several callers asking for the same file (engine + Settings "save offline", …) share ONE download, so progress cannot interleave. */
interface Flight { promise: Promise<Uint8Array>; subs: Set<{ p?: Progress; s?: (l: string) => void }>; last?: Parameters<Progress>[0]; source?: string }
const flights = new Map<string, Flight>();

/**
 * Download a release asset (with progress), verify its sha256 against the manifest and keep it in
 * Cache Storage keyed by the hash, so replaced weights are picked up automatically and unchanged
 * ones are never downloaded twice.  Sources (edge function / ghproxy mirrors, see source.ts) are tried in order;
 * a failure *or a wrong hash* moves on to the next one – keeping every byte already received (see download.ts).
 * Progress is monotonic.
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

  const sub = { p: onProgress, s: onSource };
  let fl = flights.get(key);
  if (fl) {
    // join the running download: catch up with its latest state first
    fl.subs.add(sub);
    if (fl.source) onSource?.(fl.source);
    if (fl.last) onProgress?.(fl.last);
  } else {
    const f: Flight = { subs: new Set([sub]), promise: null as unknown as Promise<Uint8Array> };
    f.promise = (async () => {
      const buf = await downloadVerified({
        name, total: meta.bytes, sha256: meta.sha256,
        sources: () => candidates(name, meta.sha256),
        onSource: (label) => { f.source = label; setActiveSource(label); f.subs.forEach((x) => x.s?.(label)); },
        onProgress: (i) => {
          f.last = { name, loaded: i.loaded, total: i.total, phase: i.phase, note: i.note };
          f.subs.forEach((x) => x.p?.(f.last!));
        },
      });
      if (cache) {
        try {
          await cache.put(key, new Response(buf as unknown as BodyInit, { headers: { "content-type": "application/octet-stream" } }));
          await dropStale(cache, name, meta.sha256);
        } catch {
          /* quota exceeded etc. – not fatal */
        }
      }
      return buf;
    })().finally(() => { flights.delete(key); });
    flights.set(key, f);
    fl = f;
  }
  try { return await fl.promise; } finally { fl.subs.delete(sub); }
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
