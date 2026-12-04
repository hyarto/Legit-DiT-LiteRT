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

export const ASSET_BASE: string =
  fromQuery ?? (import.meta.env.VITE_ASSET_BASE as string | undefined) ?? "/api/asset?name=";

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
