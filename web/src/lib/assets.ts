import { assetUrl } from "./config";

export interface Manifest {
  files: Record<string, { kind: string; bytes: number; sha256: string; variant?: string }>;
  dit: {
    latent_nhwc: number[];
    pose_mask_nhwc: number[];
    global_onehot: number[];
    local_onehot: number[];
    sampling: { steps: number; shift: number };
  };
}

export type Progress = (info: { name: string; loaded: number; total: number; phase: "cache" | "download" | "verify" }) => void;

const CACHE_NAME = "legit-dit-litert-v1";

export async function fetchJson<T>(name: string): Promise<T> {
  const res = await fetch(assetUrl(name), { cache: "no-cache" });
  if (!res.ok) throw new Error(`Failed to fetch ${name}: HTTP ${res.status}`);
  return (await res.json()) as T;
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

/**
 * Download a release asset (with progress), verify its sha256 against the manifest and keep it in
 * Cache Storage keyed by the hash, so replaced weights are picked up automatically and unchanged
 * ones are never downloaded twice.
 */
export async function loadWeights(
  name: string,
  meta: { bytes: number; sha256: string },
  onProgress?: Progress,
): Promise<Uint8Array> {
  const key = `/__legit_weights/${meta.sha256}`;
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

  const res = await fetch(assetUrl(name, meta.sha256));
  if (!res.ok || !res.body) throw new Error(`Failed to download ${name}: HTTP ${res.status}`);
  const buf = new Uint8Array(meta.bytes);
  const reader = res.body.getReader();
  let off = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (off + value.byteLength > buf.byteLength) throw new Error(`${name}: larger than manifest says`);
    buf.set(value, off);
    off += value.byteLength;
    onProgress?.({ name, loaded: off, total: meta.bytes, phase: "download" });
  }
  if (off !== meta.bytes) throw new Error(`${name}: truncated download (${off}/${meta.bytes} bytes)`);

  onProgress?.({ name, loaded: off, total: meta.bytes, phase: "verify" });
  const got = await sha256Hex(buf);
  if (got !== meta.sha256) throw new Error(`${name}: sha256 mismatch (got ${got.slice(0, 12)}…)`);

  if (cache) {
    try {
      await cache.put(
        key,
        new Response(buf, { headers: { "content-type": "application/octet-stream" } }),
      );
      await dropStale(cache, name, meta.sha256);
    } catch {
      /* quota exceeded etc. – not fatal */
    }
  }
  return buf;
}

// remember which hash belongs to which file name so replaced weights do not pile up in the cache
async function dropStale(cache: Cache, name: string, sha: string) {
  const idxKey = "/__legit_weights/index.json";
  const idx: Record<string, string> = (await (await cache.match(idxKey))?.json().catch(() => null)) ?? {};
  if (idx[name] && idx[name] !== sha) await cache.delete(`/__legit_weights/${idx[name]}`);
  idx[name] = sha;
  await cache.put(idxKey, new Response(JSON.stringify(idx), { headers: { "content-type": "application/json" } }));
}

export async function clearWeightCache() {
  return caches.delete(CACHE_NAME);
}
