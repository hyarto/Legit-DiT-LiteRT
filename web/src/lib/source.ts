/**
 * Download sources for the model weights.
 *
 *  - `vercel`   the same-origin edge function `/api/asset` (see ../../../api/asset.js) that streams the GitHub pre-release.
 *  - `ghproxy`  a public "ghproxy" mirror in front of github.com.  They send CORS headers and honour `Range`, and are often much
 *               faster than a Vercel region from mainland China (where GitHub's own storage host is slow and Vercel may be blocked).
 *               URL shape: `<mirror>/https://github.com/<repo>/releases/download/<tag>/<file>`.
 *  - `auto`     the edge function first, mirrors as the fallback (mirrors first when the edge function did not answer at start-up).
 *
 * Every candidate is tried in turn by `loadWeights` / `fetchJson` (assets.ts); the sha256 of the manifest guards against a
 * mirror serving stale or truncated bytes, so a wrong answer just moves on to the next source.
 */
import { ASSET_BASE_OK, GH_REPO, GH_TAG, HAS_EXPLICIT_BASE, assetUrl } from "./config";

export type SourceMode = "auto" | "vercel" | "ghproxy";

export interface Mirror { url: string; label: string }

/** Verified (CORS `*`, `Range` → 206, bytes identical to github.com) mirrors. */
export const MIRRORS: Mirror[] = [
  { url: "https://gh-proxy.com", label: "gh-proxy.com" },
  { url: "https://hk.gh-proxy.org", label: "gh-proxy · Hong Kong" },
  { url: "https://edgeone.gh-proxy.org", label: "gh-proxy · EdgeOne" },
  { url: "https://cdn.gh-proxy.org", label: "gh-proxy · Fastly CDN" },
  { url: "https://gh.idayer.com", label: "gh.idayer.com" },
  { url: "https://ghproxy.imciel.com", label: "ghproxy.imciel.com" },
];

export interface SourceSettings {
  mode: SourceMode;
  /** "auto" (fastest), "custom", or one of `MIRRORS[].url` */
  mirror: string;
  /** user supplied mirror prefix, e.g. https://my-ghproxy.example.com */
  custom: string;
}

const KEY = "legit.source.v1";

export const normalizeMirror = (s: string): string | null => {
  const t = s.trim().replace(/\/+$/, "");
  return /^https?:\/\/[^\s/]+(\/[^\s]*)?$/.test(t) ? t : null;
};

function load(): SourceSettings {
  let s: SourceSettings = { mode: "auto", mirror: "auto", custom: "" };
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(KEY) : null;
    if (raw) s = { ...s, ...JSON.parse(raw) };
  } catch { /* ignore */ }
  if (typeof location !== "undefined") {
    const q = new URLSearchParams(location.search);
    const mode = q.get("source");
    if (mode === "auto" || mode === "vercel" || mode === "ghproxy") s.mode = mode;
    const gp = q.get("ghproxy");
    if (gp) {
      const n = normalizeMirror(gp);
      if (n) { s.custom = n; s.mirror = "custom"; if (!mode) s.mode = "ghproxy"; }
    }
  }
  return s;
}

// ------------------------------------------------------------------ tiny external stores (for useSyncExternalStore)
let settings = load();
let active: string | null = null;
const subs = new Set<() => void>();
const emit = () => subs.forEach((f) => f());

export const subscribeSource = (cb: () => void) => { subs.add(cb); return () => { subs.delete(cb); }; };
export const getSettings = () => settings;
export const getActiveSource = () => active;

export function setSettings(patch: Partial<SourceSettings>) {
  settings = { ...settings, ...patch };
  try { localStorage.setItem(KEY, JSON.stringify(settings)); } catch { /* private mode */ }
  ranking = null; // a different choice may need a fresh ranking
  emit();
}
export function setActiveSource(label: string | null) {
  if (label === active) return;
  active = label;
  emit();
}

// ------------------------------------------------------------------ urls
export const mirrorUrl = (prefix: string, name: string) =>
  `${prefix}/https://github.com/${GH_REPO}/releases/download/${GH_TAG}/${encodeURIComponent(name)}`;

export interface Candidate { label: string; url: string }

// ------------------------------------------------------------------ mirror speed test
export interface MirrorResult extends Mirror { ms: number | null; err?: string }
let ranking: { at: number; results: MirrorResult[] } | null = null;
let rankingInFlight: Promise<MirrorResult[]> | null = null;

/** The mirrors a user may pick from, including their custom one. */
export function allMirrors(s: SourceSettings = settings): Mirror[] {
  const c = normalizeMirror(s.custom);
  return c ? [{ url: c, label: "custom" }, ...MIRRORS] : MIRRORS;
}

/** Time a 256 KB ranged read from each mirror (all in parallel, 6 s timeout).  Sorted fastest first; failures last. */
export function testMirrors(force = false): Promise<MirrorResult[]> {
  if (!force && ranking && Date.now() - ranking.at < 10 * 60_000) return Promise.resolve(ranking.results);
  if (rankingInFlight) return rankingInFlight;
  const probe = async (m: Mirror): Promise<MirrorResult> => {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), 6000);
    const t0 = performance.now();
    try {
      const res = await fetch(mirrorUrl(m.url, "legit-taef2-decoder.tflite"), { headers: { Range: "bytes=0-262143" }, signal: ac.signal, cache: "no-store" });
      if (res.status !== 206 && res.status !== 200) throw new Error(`HTTP ${res.status}`);
      const buf = await res.arrayBuffer();
      if (buf.byteLength < 1024) throw new Error("short answer");
      return { ...m, ms: Math.round(performance.now() - t0) };
    } catch (e) {
      return { ...m, ms: null, err: ac.signal.aborted ? "timeout" : e instanceof Error ? e.message : String(e) };
    } finally { clearTimeout(timer); }
  };
  rankingInFlight = Promise.all(allMirrors().map(probe)).then((r) => {
    r.sort((a, b) => (a.ms ?? 1e9) - (b.ms ?? 1e9));
    ranking = { at: Date.now(), results: r };
    return r;
  }).finally(() => { rankingInFlight = null; });
  return rankingInFlight;
}

async function mirrorOrder(s: SourceSettings): Promise<Mirror[]> {
  const all = allMirrors(s);
  if (s.mirror === "auto") {
    const r = await testMirrors();
    return r.map(({ url, label }) => ({ url, label }));
  }
  const pick = s.mirror === "custom" ? all.find((m) => m.label === "custom") : all.find((m) => m.url === s.mirror);
  return pick ? [pick, ...all.filter((m) => m !== pick)] : all;
}

// ------------------------------------------------------------------ candidates
/**
 * Where to try `name`, best first.  Lazy (an async generator) so the mirror speed test only runs when a mirror is actually
 * needed – the default path (edge function answers) never touches a mirror.
 */
export async function* candidates(name: string, sha?: string): AsyncGenerator<Candidate> {
  const s = settings;
  const edge: Candidate = { label: "Vercel edge", url: assetUrl(name, sha) };
  if (HAS_EXPLICIT_BASE || s.mode === "vercel") { yield edge; return; }
  const edgeFirst = s.mode === "auto" && ASSET_BASE_OK !== false;
  if (edgeFirst) yield edge;
  for (const m of await mirrorOrder(s)) yield { label: m.label, url: mirrorUrl(m.url, name) };
  if (!edgeFirst) yield edge;
}

/** Offline / blocked-host detection helper for the UI. */
export const isOffline = () => typeof navigator !== "undefined" && navigator.onLine === false;
