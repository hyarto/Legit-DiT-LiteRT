import { PRESETS, sanitize, type Labels, type Vocab } from "./attributes";
import type { FeedFlavor, Variant } from "./config";
import { currentModel } from "./model";
import type { MaskSpec } from "./legrig";
import { attachMask, randomMaskLabels } from "./maskfeed";
import { chooseCandidate, featuresOf, tasteOf, type Feats } from "./foryou";
import { ANIME_PRESETS, ANIME_TINTS, isAnimeVocab, randomAnimeLabels } from "./animefeed";
import { drawEntry, poseWindow } from "./posestream";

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
  /** the student family that generated the card (always the mask-refine students now) */
  variant: Variant;
  /** mask-guided feed: the 96×144 leg-pose silhouette (shared with the mask cache – never mutate) and how it was rendered */
  mask?: Float32Array;
  maskSpec?: MaskSpec;
  /** stable id for the taste model (feed seed + position) */
  key: string;
  /** what the taste model sees: the attributes (+ pose) as unary / pair features */
  feats: Feats;
  /** the leg pose of a mask-guided card */
  pose?: string;
  /** the user's verdict: 1 liked, -1 not for me */
  rating?: 1 | -1;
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
export const ANIME_THEMES: { id: ThemeId; name: string }[] = [
  { id: "mix", name: "For you" },
  ...ANIME_PRESETS.map((p, i) => ({ id: i as ThemeId, name: p.name })),
];
/** theme chips of a domain */
export const themesOf = (anime: boolean) => (anime ? ANIME_THEMES : THEMES);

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

export function makeItem(vocab: Vocab, feedSeed: number, index: number, theme: ThemeId, flavor: FeedFlavor = "mask", recent: FeedItem[] = [], salt = 0): FeedItem {
  const rnd = mulberry32(((feedSeed * 0x9e3779b1 + index * 0x85ebca6b) ^ Math.imul(salt, 0x27d4eb2f)) >>> 0);
  let labels: Labels;
  const anime = isAnimeVocab(vocab);
  if (anime) flavor = "refine"; // the anime students run without a silhouette
  // mask-guided feed: the poses evolve with the position – a sliding window over an endless pose stream (posestream.ts)
  const window = flavor === "mask" ? poseWindow(feedSeed, index) : undefined;
  let entry: ReturnType<typeof drawEntry> | undefined;
  if (theme === "mix") {
    // "For you": candidates scored by the on-device taste model (random while nothing has been rated yet)
    const gen = (r: () => number) => (anime ? randomAnimeLabels(vocab, r) : randomMaskLabels(vocab, r));
    const c = chooseCandidate({ vocab, rnd, gen, window, recent: recent.slice(-10).map((i) => i.feats) });
    labels = c.labels; entry = c.entry;
  } else if (anime) {
    // a theme: the preset's outfit / colours on top of a random character
    labels = randomAnimeLabels(vocab, rnd);
    const preset = ANIME_PRESETS[theme] ?? ANIME_PRESETS[0];
    const fixed = sanitize(vocab, preset.labels);
    // the preset's *outfit* is the theme; its other fields are only defaults, applied 70 % of the time (the character varies)
    labels = { global: { ...labels.global, ...fixed.global }, local: { ...labels.local } };
    for (const [f, v] of Object.entries(fixed.local)) if (rnd() < 0.7) labels.local[f] = v;
  } else {
    const preset = PRESETS.filter((p) => p.name !== "Empty")[theme];
    labels = sanitize(vocab, preset.labels);
    // keep the theme, vary the person / colourway
    const vary = (g: "global" | "local", f: string) => {
      const vals = vocab[g][f];
      if (vals && rnd() < 0.7) labels[g][f] = vals[Math.floor(rnd() * vals.length)];
    };
    vary("local", "skin_tone"); vary("local", "leg_build"); vary("local", "garment_color"); vary("local", "shoe_color"); vary("local", "hosiery_color");
  }
  // mask-guided: a pose silhouette from the live window; leg build / shoe / leg pose attributes are made to agree with it
  let mask: Float32Array | undefined, maskSpec: MaskSpec | undefined;
  if (flavor === "mask") ({ labels, mask, spec: maskSpec } = attachMask(vocab, labels, rnd, { window: window!, entry: entry ?? drawEntry(window!, rnd) }));
  // mask-refine model without a silhouette: the leg pose is just another random attribute
  if (flavor === "refine" && !labels.local.leg_pose && vocab.local.leg_pose?.length && rnd() < 0.6) labels.local.leg_pose = vocab.local.leg_pose[Math.floor(rnd() * vocab.local.leg_pose.length)];
  const seed = Math.floor(rnd() * 2147483646) + 1;
  const crop = CROPS[Math.floor(rnd() * CROPS.length)];
  const color = (anime ? labels.local.anime_outfit_color : labels.local.garment_color) ?? "";
  const title = (anime ? [color, labels.global.anime_outfit] : [color, labels.global.outfit, labels.global.style]).filter(Boolean).map(pretty).join(" · ") || "outfit";
  const pose = maskSpec?.pose;
  return {
    id: index, seed, labels, crop, title, tint: (anime ? ANIME_TINTS[color] : TINTS[color]) ?? "#3a3a48", variant: anime ? "anime" : currentModel(), mask, maskSpec,
    key: `${feedSeed}:${index}:${salt}`, feats: featuresOf(labels, pose), pose,
    state: "queued", step: 0, rstage: "idle", rstep: 0,
  };
}

// ------------------------------------------------------------------ store (external, React via useSyncExternalStore)
export class FeedStore {
  items: FeedItem[] = [];
  version = 0;
  private subs = new Set<() => void>();
  /** the taste model of this feed's domain (leg / anime) */
  readonly taste;
  constructor(readonly vocab: Vocab, readonly feedSeed: number, readonly theme: ThemeId, readonly flavor: FeedFlavor = "mask") {
    this.taste = tasteOf(isAnimeVocab(vocab) ? "anime" : "leg");
  }

  subscribe = (cb: () => void) => { this.subs.add(cb); return () => { this.subs.delete(cb); }; };
  snapshot = () => this.version;
  private emit() { this.version++; this.subs.forEach((f) => f()); }

  private salt = 0;
  /** the engine forgets its (not yet started) job for a card that was replaced */
  onReplace: ((id: number) => void) | null = null;

  append(n: number) {
    for (let i = 0; i < n; i++) this.items.push(makeItem(this.vocab, this.feedSeed, this.items.length, this.theme, this.flavor, this.items));
    this.emit();
  }

  /**
   * "For you": after a rating (or when the taste model changed) the cards that have not started generating are drawn again
   * from the updated model – same slot / crop, new attributes (and pose).  Returns how many were replaced.
   */
  rerollQueued(): number {
    if (this.theme !== "mix" || !this.taste.active) return 0;
    let n = 0;
    for (let i = 0; i < this.items.length; i++) {
      const it = this.items[i];
      if (it.state !== "queued" || it.rating || it.fast || it.hq) continue;
      const fresh = makeItem(this.vocab, this.feedSeed, i, this.theme, this.flavor, this.items.slice(Math.max(0, i - 10), i), ++this.salt);
      this.onReplace?.(i);
      this.items[i] = { ...fresh, crop: it.crop };
      n++;
    }
    if (n) this.emit();
    return n;
  }

  /** like / dislike (the same verdict again takes it back) */
  rate(id: number, y: 1 | -1) {
    const it = this.items[id];
    if (!it) return;
    const next = it.rating === y ? 0 : y;
    this.taste.rate(it.key, it.labels, it.pose, next);
    it.rating = next || undefined;
    this.emit();
    this.rerollQueued();
  }
  /** opening a card is a weak positive signal */
  opened(id: number) {
    const it = this.items[id];
    if (it && !it.rating) { this.taste.opened(it.key, it.labels, it.pose); this.rerollQueued(); }
  }
  private appending = false;
  private dead = false;
  /**
   * Like `append`, but a couple of cards per task: in the mask-guided feed each new card rasterises its silhouette on the
   * CPU (~25 ms), so a whole screen at once would be a visible hiccup while scrolling.  One run at a time.
   */
  appendSpread(n: number, per = 2) {
    if (this.appending || this.dead) return;
    this.appending = true;
    let left = n;
    const step = () => {
      if (this.dead) { this.appending = false; return; }
      const k = Math.min(per, left);
      for (let i = 0; i < k; i++) this.items.push(makeItem(this.vocab, this.feedSeed, this.items.length, this.theme, this.flavor, this.items));
      left -= k;
      this.emit();
      if (left > 0) setTimeout(step, 0); else this.appending = false;
    };
    step();
  }
  /** Release the object URLs of every picture (the batch is being replaced). */
  revoke() {
    this.dead = true;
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
