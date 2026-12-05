import { PRESETS, randomLabels, sanitize, type Labels, type Vocab } from "./attributes";
import { flavorModel, type FeedFlavor, type Variant } from "./config";
import type { MaskSpec } from "./legrig";
import { attachMask, randomMaskLabels } from "./maskfeed";

// ------------------------------------------------------------------ items
export type ItemState = "queued" | "sampling" | "decoding" | "ready" | "error";
export type RefineStage = "idle" | "wait-model" | "sampling" | "decoding" | "done" | "error";

export interface FeedItem {
  id: number;
  seed: number;
  labels: Labels;
  /** card height / width (the image itself is always 2:3; the card crops it a little for a Pinterest-like rhythm) */
  crop: number;
  title: string;
  tint: string;
  /** the student family that generated the card (its attributes are in that family's vocabulary) */
  variant: Variant;
  /** mask-guided feed: the 96×144 leg-pose silhouette (shared with the mask cache – never mutate) and how it was rendered */
  mask?: Float32Array;
  maskSpec?: MaskSpec;
  state: ItemState;
  step: number;
  err?: string;
  readyAt?: number;
  /** step-4 preview (cfg4 + TAEF2), object URL */
  fast?: string;
  /** step-8 image (object URL) – the final image; there is no super-resolution stage */
  hq?: string;
  /** the lossless PNG behind `hq` (what "Save" writes) */
  hqBlob?: Blob;
  rw?: number;
  rh?: number;
  rstage: RefineStage;
  rstep: number;
  rmsg?: string;
}

/** 0 = none, 1 = 4-step preview, 2 = 8-step (final) */
export const quality = (it: FeedItem) => (it.hq ? 2 : it.fast ? 1 : 0);
export const bestUrl = (it: FeedItem) => it.hq ?? it.fast;

export type ThemeId = "mix" | number;
export const THEMES: { id: ThemeId; name: string }[] = [
  { id: "mix", name: "For you" },
  ...PRESETS.filter((p) => p.name !== "Empty").map((p, i) => ({ id: i as ThemeId, name: p.name })),
];

export function mulberry32(a: number) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const TINTS: Record<string, string> = {
  black: "#2a2a33", white: "#d8d8e0", gray: "#6b6b76", grey: "#6b6b76", red: "#8a2b3a", pink: "#b0607f", blue: "#2f4f8a",
  navy: "#1f2f55", green: "#2f6a52", beige: "#a58f73", brown: "#6a4a38", purple: "#5b3a8a", yellow: "#b09a3a", orange: "#b0642f",
};
/** keep cards roughly Pinterest-like: mostly native 2:3, some shorter crops */
const CROPS = [1.5, 1.5, 1.5, 1.34, 1.34, 1.2];

const pretty = (s: string) => s.replace(/_/g, " ");

export function makeItem(vocab: Vocab, feedSeed: number, index: number, theme: ThemeId, flavor: FeedFlavor = "plain"): FeedItem {
  const rnd = mulberry32((feedSeed * 0x9e3779b1 + index * 0x85ebca6b) >>> 0);
  let labels: Labels;
  if (theme === "mix") labels = flavor !== "plain" ? randomMaskLabels(vocab, rnd) : randomLabels(vocab, rnd);
  else {
    const preset = PRESETS.filter((p) => p.name !== "Empty")[theme];
    labels = sanitize(vocab, preset.labels);
    // keep the theme, vary the person / colourway
    const vary = (g: "global" | "local", f: string) => {
      const vals = vocab[g][f];
      if (vals && rnd() < 0.7) labels[g][f] = vals[Math.floor(rnd() * vals.length)];
    };
    vary("local", "skin_tone"); vary("local", "leg_build"); vary("local", "garment_color"); vary("local", "shoe_color"); vary("local", "hosiery_color");
  }
  // mask-guided: a cached pose silhouette; leg build / shoe / leg pose attributes are made to agree with it
  let mask: Float32Array | undefined, maskSpec: MaskSpec | undefined;
  if (flavor === "mask") ({ labels, mask, spec: maskSpec } = attachMask(vocab, labels, rnd));
  // mask-refine model without a silhouette: the leg pose is just another random attribute
  if (flavor === "refine" && !labels.local.leg_pose && vocab.local.leg_pose?.length && rnd() < 0.6) labels.local.leg_pose = vocab.local.leg_pose[Math.floor(rnd() * vocab.local.leg_pose.length)];
  const seed = Math.floor(rnd() * 2147483646) + 1;
  const crop = CROPS[Math.floor(rnd() * CROPS.length)];
  const color = labels.local.garment_color ?? "";
  const title = [color, labels.global.outfit, labels.global.style].filter(Boolean).map(pretty).join(" · ") || "outfit";
  return {
    id: index, seed, labels, crop, title, tint: TINTS[color] ?? "#3a3a48", variant: flavorModel(flavor), mask, maskSpec,
    state: "queued", step: 0, rstage: "idle", rstep: 0,
  };
}

// ------------------------------------------------------------------ store (external, React via useSyncExternalStore)
export class FeedStore {
  items: FeedItem[] = [];
  version = 0;
  private subs = new Set<() => void>();
  constructor(readonly vocab: Vocab, readonly feedSeed: number, readonly theme: ThemeId, readonly flavor: FeedFlavor = "plain") {}

  subscribe = (cb: () => void) => { this.subs.add(cb); return () => { this.subs.delete(cb); }; };
  snapshot = () => this.version;
  private emit() { this.version++; this.subs.forEach((f) => f()); }

  append(n: number) {
    for (let i = 0; i < n; i++) this.items.push(makeItem(this.vocab, this.feedSeed, this.items.length, this.theme, this.flavor));
    this.emit();
  }
  /** Release the object URLs of every picture (the batch is being replaced). */
  revoke() {
    for (const it of this.items) {
      for (const u of [it.fast, it.hq]) if (u) URL.revokeObjectURL(u);
      it.fast = it.hq = it.hqBlob = undefined;
    }
  }
  update(id: number, patch: Partial<FeedItem>) {
    const it = this.items[id];
    if (!it) return;
    let changed = false;
    for (const k of Object.keys(patch) as (keyof FeedItem)[]) if (it[k] !== patch[k]) { changed = true; break; }
    if (!changed) return;
    Object.assign(it, patch);
    this.emit();
  }
}

// ------------------------------------------------------------------ geometry / masonry
export interface Geometry {
  cols: number;
  colW: number;
  gap: number;
  pad: number;
  /** items that fill one screen (viewport) – derived from the aspect ratio of the window */
  perScreen: number;
}

const AVG_CROP = CROPS.reduce((a, b) => a + b, 0) / CROPS.length;

/**
 * Columns from the width, then "one screen" worth of cards from the height: a tall phone gets few
 * big columns × many rows, an ultra-wide monitor gets many columns × few rows.
 */
export function geometry(width: number, vh: number): Geometry {
  const small = width < 640;
  const gap = small ? 10 : 16, pad = small ? 12 : 24;
  const minColW = small ? 150 : width < 1100 ? 190 : 220;
  const inner = Math.max(width - pad * 2, 120);
  const cols = Math.min(8, Math.max(2, Math.floor((inner + gap) / (minColW + gap))));
  const colW = Math.floor((inner - gap * (cols - 1)) / cols);
  const rows = vh / (colW * AVG_CROP + gap);
  const perScreen = Math.max(cols, Math.round(cols * rows));
  return { cols, colW, gap, pad, perScreen };
}

export interface Placed { x: number; y: number; w: number; h: number }

/** Shortest-column-first masonry. */
export function masonry(crops: number[], g: Geometry): { pos: Placed[]; height: number } {
  const heights = new Array(g.cols).fill(0);
  const pos: Placed[] = [];
  for (const c of crops) {
    let k = 0;
    for (let i = 1; i < g.cols; i++) if (heights[i] < heights[k] - 0.5) k = i;
    const h = Math.round(g.colW * c);
    pos.push({ x: g.pad + k * (g.colW + g.gap), y: heights[k], w: g.colW, h });
    heights[k] += h + g.gap;
  }
  return { pos, height: Math.max(0, ...heights) };
}
