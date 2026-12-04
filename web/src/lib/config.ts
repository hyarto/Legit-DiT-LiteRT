/**
 * Where the weights come from.
 *
 * GitHub release downloads have no CORS headers, so in production the browser asks the
 * same-origin edge function `/api/asset` (see ../../api/asset.js at the repo root) which
 * streams the asset from the GitHub pre-release.  Override with `?assets=<base>` in the
 * page URL or `VITE_ASSET_BASE` at build time (the file name is appended to the base).
 */
const fromQuery =
  typeof location !== "undefined" ? new URLSearchParams(location.search).get("assets") : null;

const explicitBase = fromQuery ?? (import.meta.env.VITE_ASSET_BASE as string | undefined) ?? null;

/** Same-origin edge function first (Vercel); public deployments as CORS-enabled fallbacks for other hosts. */
const BASE_CANDIDATES = [
  "/api/asset?name=",
  "https://legit-dit.vercel.app/api/asset?name=",
  "https://legitdit.vercel.app/api/asset?name=",
];

export let ASSET_BASE: string = explicitBase ?? BASE_CANDIDATES[0];
/** `true` once a base answered the probe (always true for an explicit `?assets=`); `false` when none did (blocked / offline). */
export let ASSET_BASE_OK: boolean | null = explicitBase ? true : null;
export const HAS_EXPLICIT_BASE = !!explicitBase;

/** The GitHub pre-release the weights live in (used for the ghproxy mirrors; the edge function has its own copy). */
export const GH_REPO = (import.meta.env.VITE_GH_REPO as string | undefined) ?? "hyarto/Legit-DiT-LiteRT";
export const GH_TAG = (import.meta.env.VITE_GH_TAG as string | undefined) ?? "v0.1.0-pre";

/**
 * Pick the asset base to use (skipped when given explicitly via `?assets=` / `VITE_ASSET_BASE`).  A static host answers
 * `/api/asset` with the SPA's index.html (not JSON), and an older deployment may not allow the newer files, so the first
 * pass wants a base that serves `manifest.json` *and* the feed model; the second pass settles for the manifest alone.
 * Every request has a timeout so a blocked host cannot stall start-up (that is what the ghproxy option is for).
 */
export async function probeAssetBase(): Promise<string> {
  if (explicitBase) return ASSET_BASE;
  const ok = async (b: string, file: string, head: boolean) => {
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 6000);
    try {
      const r = await fetch(`${b}${file}`, { method: head ? "HEAD" : "GET", cache: "no-cache", signal: ac.signal });
      return r.ok && (head || /json/.test(r.headers.get("content-type") ?? ""));
    } catch { return false; } finally { clearTimeout(t); }
  };
  if (typeof navigator !== "undefined" && navigator.onLine === false) { ASSET_BASE_OK = false; return ASSET_BASE; }
  for (const b of BASE_CANDIDATES)
    if ((await ok(b, "manifest.json", false)) && (await ok(b, "legit-dit-original-cfg4.tflite", true))) { ASSET_BASE = b; ASSET_BASE_OK = true; return b; }
  for (const b of BASE_CANDIDATES)
    if (await ok(b, "manifest.json", false)) { ASSET_BASE = b; ASSET_BASE_OK = true; return b; }
  ASSET_BASE_OK = false;
  return ASSET_BASE;
}

/** URL of an asset on the edge-function base (`v` = sha prefix → immutable caching). */
export const assetUrl = (name: string, version?: string) =>
  `${ASSET_BASE}${encodeURIComponent(name)}${version ? `${ASSET_BASE.includes("?") ? "&" : "?"}v=${version.slice(0, 12)}` : ""}`;

/** LiteRT.js wasm files are copied to /wasm by `scripts/copy-wasm.mjs` (postinstall). */
export const WASM_BASE: string =
  (import.meta.env.VITE_WASM_BASE as string | undefined) ??
  `${import.meta.env.BASE_URL ?? "/"}wasm/`;

export const WASM_CDN = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";

export const RELEASE_PAGE = "https://github.com/hyarto/Legit-DiT-LiteRT/releases";
export const REPO_URL = "https://github.com/hyarto/Legit-DiT-LiteRT";

export type Variant = "original" | "maskrefine";
export const DIT_FILE: Record<Variant, string> = {
  original: "legit-dit-original-cfg8.tflite",
  maskrefine: "legit-dit-maskrefine-cfg8.tflite",
};

/** Latent -> image decoders.  TAEF2 (tiny, 5.7 MB; our distilled decoder, fine-tuned on Legit-DiT data) is the default; the FLUX.2 VAE (200 MB) is the high-quality option. */
export type DecoderKind = "taef2" | "vae";
export const DECODER_FILES: Record<DecoderKind, string> = {
  taef2: "legit-taef2-decoder.tflite",
  vae: "legit-vae-decoder.tflite",
};
export const DECODER_LABEL: Record<DecoderKind, string> = { taef2: "TAEF2-distill (tiny, fast)", vae: "FLUX.2 VAE (best quality)" };
export const DEFAULT_DECODER: DecoderKind = "taef2";

// ------------------------------------------------------------------ endless feed
/** 4-step distilled student (cfg4): cheap previews for the feed. */
export const FEED_DIT_FILE = "legit-dit-original-cfg4.tflite";
export const FEED_STEPS = 4;
/** 8-step refinement when an image is opened: the cfg8 student (best), or cfg4 run for 8 steps (shares the feed weights). */
export type HqKind = "cfg8" | "cfg4";
export const HQ_STEPS = 8;
export const HQ_FILES: Record<HqKind, string> = { cfg8: DIT_FILE.original, cfg4: FEED_DIT_FILE };
/** Real-ESRGAN x4v3, fixed 128x128 tile -> 512x512 (fp16 weights). */
export const SR_FILE = "realesr-general-x4v3-t128-fp16.tflite";
export const SR_TILE = 128;
export const SR_SCALE = 4;
/** How many whole screens below the current one are pre-generated (WebGPU; Wasm is ~100x slower, so 1 there). */
export const PREFETCH_SCREENS = 5;
export const PREFETCH_SCREENS_WASM = 1;
