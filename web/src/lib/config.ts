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

/** Same-origin edge function first (Vercel); the public deployment as a CORS-enabled fallback for other hosts. */
const BASE_CANDIDATES = ["/api/asset?name=", "https://legitdit.vercel.app/api/asset?name="];

export let ASSET_BASE: string = explicitBase ?? BASE_CANDIDATES[0];

/**
 * Pick the first asset base that really serves `manifest.json` (a static host answers `/api/asset` with the SPA's
 * index.html, which is not JSON).  Skipped when the base is given explicitly (`?assets=` / `VITE_ASSET_BASE`).
 */
export async function probeAssetBase(): Promise<string> {
  if (explicitBase) return ASSET_BASE;
  for (const b of BASE_CANDIDATES) {
    try {
      const r = await fetch(`${b}manifest.json`, { cache: "no-cache" });
      if (r.ok && /json/.test(r.headers.get("content-type") ?? "")) { ASSET_BASE = b; return b; }
    } catch { /* try the next one */ }
  }
  return ASSET_BASE;
}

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

/** Latent -> image decoders.  TAEF2 (tiny, 5.7 MB) is the default; the FLUX.2 VAE (200 MB) is the high-quality option. */
export type DecoderKind = "taef2" | "vae";
export const DECODER_FILES: Record<DecoderKind, string> = {
  taef2: "legit-taef2-decoder.tflite",
  vae: "legit-vae-decoder.tflite",
};
export const DECODER_LABEL: Record<DecoderKind, string> = { taef2: "TAEF2 (tiny, fast)", vae: "FLUX.2 VAE (best quality)" };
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
