/**
 * Where the weights come from.
 *
 * GitHub release downloads have no CORS headers, so in production the browser asks the
 * same-origin edge function `/api/asset` (see ../../api/asset.js at the repo root) which
 * streams the asset from the GitHub pre-release.  Override with `?assets=<base>` in the
 * page URL or `VITE_ASSET_BASE` at build time (the file name is appended to the base).
 */
import { currentModel } from "./model";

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
    if ((await ok(b, "manifest.json", false)) && (await ok(b, FEED_MASK_DIT_FILE, true))) { ASSET_BASE = b; ASSET_BASE_OK = true; return b; }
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

/**
 * Generation models.  Both are mask-refine students (they work with or without a silhouette – without one they are simply told
 * `pose_present = 0`) and share one attribute vocabulary and the same I/O, only the networks differ:
 *   `maskrefine`  **Aspen**  61.1M params, ConvNeXt at 18x12, DiT blocks only at 9x6 (the original default)
 *   `vinca`       **Vinca**  76.8M params (Oleander's dense student), DiT blocks at 18x12 *and* 9x6 – crisper hems / sock outlines
 * The `Variant` value doubles as the `dit_variants` key in manifest.json (`<variant>` = 8-step file, `<variant>-cfg4` = 4-step file).
 * The old text-only "original" students are retired from the app.  Which one is used is a user setting (lib/model.ts).
 */
export type Variant = "maskrefine" | "vinca" | "anime";
/** the two *leg* models (Aspen / Vinca); `anime` is a separate domain with its own vocabulary, decoder and step counts (see `isAnime`) */
export type LegVariant = Exclude<Variant, "anime">;
export const VARIANTS: LegVariant[] = ["maskrefine", "vinca"];
export const MODEL_LABEL: Record<Variant, string> = { maskrefine: "Aspen", vinca: "Vinca", anime: "Anime Aspen" };
export const MODEL_NOTE: Record<Variant, string> = {
  maskrefine: "61M · lighter, faster (default)",
  vinca: "77M · attention at two scales – crisper hems & socks, ~25% more compute",
  anime: "89M · anime portraits, 6-step feed / 12-step refine, original TAEF2 decoder",
};
export const DIT_FILE: Record<Variant, string> = {
  maskrefine: "legit-dit-maskrefine-cfg8.tflite",
  vinca: "legit-dit-vinca-cfg8.tflite",
  anime: "legit-dit-anime-cfg12.tflite",   // 12-step student
};

/** Latent -> image decoders.  TAEF2 (tiny, 5.7 MB; our distilled decoder, fine-tuned on Legit-DiT data) is the default; the FLUX.2 VAE (200 MB) is the high-quality option. */
export type DecoderKind = "taef2" | "vae";
export const DECODER_FILES: Record<DecoderKind, string> = {
  taef2: "legit-taef2-decoder.tflite",
  vae: "legit-vae-decoder.tflite",
};
export const DECODER_LABEL: Record<DecoderKind, string> = { taef2: "TAEF2-distill (tiny, fast)", vae: "FLUX.2 VAE (best quality)" };
export const DEFAULT_DECODER: DecoderKind = "taef2";

// ------------------------------------------------------------------ endless feed (Feather Mix V2 mask-refine students)
/** 4-step distilled students (cfg4): cheap previews for the feed. */
export const FEED_DIT_FILE: Record<Variant, string> = {
  maskrefine: "legit-dit-maskrefine-cfg4.tflite",
  vinca: "legit-dit-vinca-cfg4.tflite",
  anime: "legit-dit-anime-cfg6.tflite",    // 6-step student
};
/** the Aspen feed file (what an older release always has – used to probe a base) */
export const FEED_MASK_DIT_FILE = FEED_DIT_FILE.maskrefine;
/** the mask-refine students' attribute vocabulary (larger than the retired original one) */
export const MASK_ATTRIBUTES_FILE = "attributes-maskrefine.json";
export const FEED_STEPS = 4;
// ------------------------------------------------------------------ anime domain
/** The anime students (Anime Aspen Refine: cfg6 / cfg12) – same network family, own vocabulary, own decoder (the ORIGINAL TAEF2). */
export const isAnime = (v: Variant) => v === "anime";
export const ANIME_ATTRIBUTES_FILE = "attributes-anime.json";
export const ANIME_DECODER_FILE = "legit-taef2-base-decoder.tflite";
/** vocabulary file of a model */
export const attributesFile = (v: Variant) => (isAnime(v) ? ANIME_ATTRIBUTES_FILE : MASK_ATTRIBUTES_FILE);
/** sampling steps of the feed preview / of the refine run when a card is opened */
export const feedSteps = (v: Variant) => (isAnime(v) ? 6 : FEED_STEPS);
export const hqSteps = (v: Variant) => (isAnime(v) ? 12 : HQ_STEPS);
/** TAEF2 decoder of a model: the distilled one for the leg models, the original (undistilled) TAEF2 for anime */
export const decoderFile = (v: Variant, kind: DecoderKind = "taef2") => (isAnime(v) && kind === "taef2" ? ANIME_DECODER_FILE : DECODER_FILES[kind]);
/** 8-step refinement when an image is opened: the cfg8 student (best), or cfg4 run for 8 steps (shares the feed weights). */
export type HqKind = "cfg8" | "cfg4";
export const HQ_STEPS = 8;
export const HQ_FILES = (v: Variant): Record<HqKind, string> => ({ cfg8: DIT_FILE[v], cfg4: FEED_DIT_FILE[v] });

/**
 * The feed has two guidance flavours, both on the mask-refine students:
 *   `refine` random attributes, no silhouette (`pose_present = 0`) – the mask model draws the legs on its own
 *   `mask`   every card guided by a pre-rendered leg-pose silhouette (src/lib/legrig.ts) – the default
 */
export type FeedFlavor = "refine" | "mask";
/** does every card carry a pose silhouette? */
export const flavorMasked = (f: FeedFlavor) => f === "mask";
/** `model` defaults to the user's current choice (lib/model.ts); long-lived objects (the feed engine) pass their own. */
export const feedFile = (_f?: FeedFlavor, model: Variant = currentModel()) => FEED_DIT_FILE[model];
export const hqFile = (_f: FeedFlavor | undefined, k: HqKind, model: Variant = currentModel()) => HQ_FILES(model)[k];
/** `dit_variants` key of the feed's 4-step model (its one-hot sizes / vocabulary) */
export const feedVariantKey = (_f?: FeedFlavor, model: Variant = currentModel()) => (isAnime(model) ? "anime-cfg6" : `${model}-cfg4`);

/** `-b<N>` file of a model that is also shipped with a static batch size N (same weights, N independent samples per call; N=1 = the file itself). */
export const batchName = (file: string, b: number) => (b > 1 ? file.replace(/\.tflite$/, `-b${b}.tflite`) : file);

/** How many whole screens below the current one are pre-generated (WebGPU; Wasm is ~100x slower, so 1 there). */
export const PREFETCH_SCREENS = 5;
export const PREFETCH_SCREENS_WASM = 1;

/**
 * Smooth-scroll (low-power) mode: generation only happens while the page is not being scrolled, so the GPU never competes with
 * the compositor – and because every idle moment is then spent at full speed, the look-ahead is much deeper to make up for the
 * time lost while scrolling.
 */
export const PREFETCH_SCREENS_SMOOTH = 12;
export const PREFETCH_SCREENS_SMOOTH_WASM = 3;
export const prefetchScreens = (wasm: boolean, smooth: boolean) =>
  smooth ? (wasm ? PREFETCH_SCREENS_SMOOTH_WASM : PREFETCH_SCREENS_SMOOTH) : wasm ? PREFETCH_SCREENS_WASM : PREFETCH_SCREENS;

/**
 * Can this release run `model`?  Needs its 8-step and 4-step files, and the same vocabulary file the app booted with (Vinca's and
 * Aspen's are byte-identical today; if that ever changes the release lists a separate file and the app hides the choice until
 * it learns to load it).  Aspen is always offered (it is what every older release has).
 */
export function modelAvailable(m: { files: Record<string, unknown>; dit_variants?: Record<string, { attributes?: string }> } | null, model: Variant): boolean {
  if (!m) return model === "maskrefine";
  if (model === "maskrefine") return true;
  if (isAnime(model)) return !!m.files[DIT_FILE.anime] && !!m.files[FEED_DIT_FILE.anime] && !!m.files[ANIME_DECODER_FILE] && !!m.dit_variants?.["anime-cfg6"];
  const attr = m.dit_variants?.[model]?.attributes ?? MASK_ATTRIBUTES_FILE;
  return !!m.files[DIT_FILE[model]] && !!m.files[FEED_DIT_FILE[model]] && attr === MASK_ATTRIBUTES_FILE;
}
