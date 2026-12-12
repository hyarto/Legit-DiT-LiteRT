/**
 * "For you" – a small on-device taste model for the endless feed.  Nothing leaves the browser.
 *
 * What it learns
 *   Every card is described by the attributes it was generated from (+ the leg pose in mask-guided mode).  A like /
 *   dislike teaches an online logistic regression over
 *     - unary features   `shoe_type=boot`, `garment_color=red`, `pose=stagger`, …   (every attribute of the card)
 *     - pair features    `garment_color=red & shoe_type=boot`, `style=lolita & hosiery_type=tights`, …
 *                        (all pairs of the 11 "key" attributes) – so it learns *combinations*, not just single likes
 *   Pairs are regularised harder than unary features, so a combination is only believed once it was rated a few times.
 *   The model is refitted from the saved rating history (replayed in order) after every rating: deterministic, tiny
 *   (≤ 400 ratings × ~70 features), and the saved state is just the history.
 *
 * How it drives the feed (`chooseCandidate`)
 *   For every new card N candidates are produced
 *     - fresh random attribute sets (exploration),
 *     - "children" of liked cards: block-wise crossover (garment / hosiery / shoes / body) between liked cards and a fresh
 *       random card, plus a small mutation – an evolutionary search around what you liked,
 *   each is scored  p(like) + novelty bonus − repeat penalty  and one is drawn by softmax (not argmax: the feed stays varied).
 *   The exploration rate starts high and shrinks as ratings come in.
 *   Opening a card counts as a weak like (weight 0.3) unless it was rated explicitly.
 */
import { pretty, sanitize, type Labels, type Vocab } from "./attributes";
import { POSE_LEG_POSE, type PoseName } from "./legrig";
import { drawEntry, type PoseEntry, type WindowEntry } from "./posestream";

export interface Feats { u: string[]; p: string[] }

export type TasteDomain = "leg" | "anime";
/** attributes whose pairs are modelled */
const KEY_FIELDS = ["outfit", "style", "garment_color", "garment_material", "hosiery_type", "hosiery_color", "shoe_type", "shoe_color", "skin_tone", "leg_build", "pose"];
const ANIME_KEY_FIELDS = ["anime_outfit", "anime_style", "anime_outfit_color", "anime_hair_color", "anime_hair_style", "anime_eye_color", "anime_expression", "anime_skin_tone", "anime_view", "anime_accessory"];
const NONE_OK = new Set(["hosiery_type", "garment_material"]);
/** the domain a label set belongs to (anime labels carry `anime_*` fields) */
export const domainOfLabels = (L: Labels): TasteDomain => (L.global.domain || L.global.anime_outfit ? "anime" : "leg");
/** too specific to ever repeat */
const SKIP_UNARY = new Set(["garment_description", "domain"]);

const val = (L: Labels, f: string) => L.global[f] ?? L.local[f];

export function featuresOf(L: Labels, pose?: string): Feats {
  const u: string[] = [];
  for (const g of ["global", "local"] as const)
    for (const [f, v] of Object.entries(L[g])) if (v && !SKIP_UNARY.has(f)) u.push(`${f}=${v}`);
  if (pose) u.push(`pose=${pose}`);
  const kv: [string, string][] = [];
  for (const f of domainOfLabels(L) === "anime" ? ANIME_KEY_FIELDS : KEY_FIELDS) {
    const v = f === "pose" ? pose : (val(L, f) ?? (NONE_OK.has(f) ? "none" : undefined));
    if (v) kv.push([f, v]);
  }
  const p: string[] = [];
  for (let i = 0; i < kv.length; i++) for (let j = i + 1; j < kv.length; j++) p.push(`${kv[i][0]}=${kv[i][1]}&${kv[j][0]}=${kv[j][1]}`);
  return { u, p };
}

const NOUN: Record<string, string> = {
  outfit: "", style: "style", garment_color: "garment", garment_material: "", hosiery_type: "", hosiery_color: "hosiery", shoe_type: "", shoe_color: "shoes",
  skin_tone: "skin", leg_build: "legs", pose: "pose", hosiery_opacity: "", hosiery_material: "", shoe_material: "", garment_gloss: "", garment_pattern: "pattern",
  leg_pose: "stance", hosiery_pattern: "hosiery pattern", shoe_presence: "shoes", hosiery_presence: "hosiery", garment_length: "",
};
const part = (kv: string) => {
  const [f, v] = kv.split("=");
  const n = NOUN[f] ?? pretty(f);
  return n ? `${pretty(v)} ${n}` : pretty(v);
};
/** `garment_color=red&shoe_type=boot` → "red garment + boot" */
export const describeFeature = (f: string) => f.split("&").map(part).join(" + ");

// ------------------------------------------------------------------ model
interface Rated { key: string; L: Labels; pose?: string; y: 1 | 0; w: number; t: number }

const STORE = "legit.foryou.v1";
const STORE_ANIME = "legit.foryou.anime.v1";
const MAX_RATINGS = 400;
const LR = 0.9, EPOCHS = 14, L2_U = 0.004, L2_P = 0.03, L2_B = 0, IMPLICIT_W = 0.3;
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export interface TasteStats { likes: number; dislikes: number; n: number }
export interface TopFeature { label: string; w: number; n: number; pair: boolean }

export class TasteModel {
  private ratings: Rated[] = [];
  private w = new Map<string, number>();
  private cnt = new Map<string, number>();
  private b = 0;
  private seen = new Map<string, number>();
  private version = 0;
  private subs = new Set<() => void>();
  /** user switch: personalise the For-you feed (the ratings are kept either way) */
  enabled = true;

  constructor(private readonly storeKey: string = STORE) { this.load(); this.fit(); }

  subscribe = (cb: () => void) => { this.subs.add(cb); return () => { this.subs.delete(cb); }; };
  snapshot = () => this.version;
  private emit() { this.version++; this.subs.forEach((f) => f()); }

  // ---- persistence
  private load() {
    try {
      const raw = typeof localStorage !== "undefined" ? localStorage.getItem(this.storeKey) : null;
      if (!raw) return;
      const j = JSON.parse(raw) as { ratings?: Rated[]; enabled?: boolean };
      if (Array.isArray(j.ratings)) this.ratings = j.ratings.filter((r) => r && r.L && r.L.global && r.L.local && (r.y === 0 || r.y === 1)).slice(-MAX_RATINGS);
      if (typeof j.enabled === "boolean") this.enabled = j.enabled;
    } catch { /* corrupt → start empty */ }
  }
  private save() { try { localStorage.setItem(this.storeKey, JSON.stringify({ v: 1, ratings: this.ratings, enabled: this.enabled })); } catch { /* private mode / quota */ } }

  // ---- fitting
  private fit() {
    const w = new Map<string, number>(), cnt = new Map<string, number>();
    let b = 0;
    const data = this.ratings.map((r) => ({ f: featuresOf(r.L, r.pose), y: r.y, wt: r.w }));
    for (const d of data) for (const f of [...d.f.u, ...d.f.p]) cnt.set(f, (cnt.get(f) ?? 0) + d.wt);
    for (let ep = 0; ep < EPOCHS; ep++) {
      for (const d of data) {
        const xu = d.f.u.length ? 1 / Math.sqrt(d.f.u.length) : 0, xp = d.f.p.length ? 1 / Math.sqrt(d.f.p.length) : 0;
        let z = b;
        for (const f of d.f.u) z += (w.get(f) ?? 0) * xu;
        for (const f of d.f.p) z += (w.get(f) ?? 0) * xp;
        const err = (sigmoid(z) - d.y) * d.wt;
        b -= LR * (0.3 * err + L2_B * b);
        for (const f of d.f.u) { const c = w.get(f) ?? 0; w.set(f, c - LR * (err * xu + L2_U * c)); }
        for (const f of d.f.p) { const c = w.get(f) ?? 0; w.set(f, c - LR * (err * xp + L2_P * c)); }
      }
    }
    this.w = w; this.cnt = cnt; this.b = b;
  }

  // ---- ratings
  get stats(): TasteStats {
    let likes = 0, dislikes = 0;
    for (const r of this.ratings) if (r.w >= 0.9) { if (r.y) likes++; else dislikes++; }
    return { likes, dislikes, n: likes + dislikes };
  }
  /** has the user told us anything (a weak signal counts too)? */
  get active() { return this.enabled && this.ratings.length > 0; }
  ratingOf(key: string): 1 | -1 | 0 {
    const r = this.ratings.find((x) => x.key === key);
    return !r || r.w < 0.9 ? 0 : r.y ? 1 : -1;
  }

  /** `y` = 1 like, -1 dislike, 0 take the rating back */
  rate(key: string, L: Labels, pose: string | undefined, y: 1 | -1 | 0) {
    this.ratings = this.ratings.filter((r) => r.key !== key);
    if (y !== 0) this.ratings.push({ key, L: { global: { ...L.global }, local: { ...L.local } }, pose, y: y === 1 ? 1 : 0, w: 1, t: Date.now() });
    if (this.ratings.length > MAX_RATINGS) this.ratings = this.ratings.slice(-MAX_RATINGS);
    this.fit(); this.save(); this.emit();
  }
  /** weak positive: the user opened the card (ignored when the card was rated already) */
  opened(key: string, L: Labels, pose: string | undefined) {
    if (this.ratings.some((r) => r.key === key)) return;
    this.ratings.push({ key, L: { global: { ...L.global }, local: { ...L.local } }, pose, y: 1, w: IMPLICIT_W, t: Date.now() });
    if (this.ratings.length > MAX_RATINGS) this.ratings = this.ratings.slice(-MAX_RATINGS);
    this.fit(); this.save(); this.emit();
  }
  setEnabled(on: boolean) { this.enabled = on; this.save(); this.emit(); }
  reset() { this.ratings = []; this.seen.clear(); this.fit(); this.save(); this.emit(); }

  // ---- prediction
  predict(f: Feats): number {
    const xu = f.u.length ? 1 / Math.sqrt(f.u.length) : 0, xp = f.p.length ? 1 / Math.sqrt(f.p.length) : 0;
    let z = this.b;
    for (const k of f.u) z += (this.w.get(k) ?? 0) * xu;
    for (const k of f.p) z += (this.w.get(k) ?? 0) * xp;
    return sigmoid(z);
  }
  /** 0..1: how little is known about this card's attributes (rated or already shown) */
  novelty(f: Feats): number {
    if (!f.u.length) return 0;
    let s = 0;
    for (const k of f.u) s += 1 / Math.sqrt(1 + (this.cnt.get(k) ?? 0) + 0.2 * (this.seen.get(k) ?? 0));
    return s / f.u.length;
  }
  shown(f: Feats) { for (const k of f.u) this.seen.set(k, (this.seen.get(k) ?? 0) + 1); }

  /**
   * What the user liked / disliked most, for the "Your taste" panel: attributes and pairs ranked by the Wilson lower bound
   * of their like (or dislike) rate over the explicit ratings – a combination only shows up when it beats its own parts.
   */
  top(kind: "like" | "dislike", k = 6): TopFeature[] {
    const pos = new Map<string, number>(), neg = new Map<string, number>();
    for (const r of this.ratings) {
      if (r.w < 0.9) continue;
      const f = featuresOf(r.L, r.pose), m = r.y ? pos : neg;
      for (const x of [...f.u, ...f.p]) m.set(x, (m.get(x) ?? 0) + 1);
    }
    const wilson = (s: number, n: number) => { const z = 1.2, p = s / n; return (p + (z * z) / (2 * n) - z * Math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / (1 + (z * z) / n); };
    const score = new Map<string, { s: number; n: number }>();
    for (const f of new Set([...pos.keys(), ...neg.keys()])) {
      if (/^(hosiery_presence|shoe_presence)=/.test(f)) continue;
      const p = pos.get(f) ?? 0, q = neg.get(f) ?? 0, n = p + q, hit = kind === "like" ? p : q;
      if (n < 3 || hit < 2) continue;
      score.set(f, { s: wilson(hit, n), n });
    }
    const out: TopFeature[] = [];
    for (const [f, { s, n }] of score) {
      if (s < 0.4) continue;
      const pair = f.includes("&");
      // a pair must be clearly better than both of its parts, otherwise the parts say it already
      if (pair && f.split("&").some((x) => (score.get(x)?.s ?? 0) >= s - 0.04)) continue;
      out.push({ label: describeFeature(f), w: s, n, pair });
    }
    out.sort((x, y) => y.w - x.w);
    return out.slice(0, k);
  }

  // ---- parents for crossover
  likedParents(n = 30): Rated[] { return this.ratings.filter((r) => r.y === 1 && r.w >= 0.9).slice(-n).reverse(); }
}

export const taste = new TasteModel();
/** the anime feed learns its own taste (other attributes, other parents) */
export const tasteAnime = new TasteModel(STORE_ANIME);
export const tasteOf = (d: TasteDomain): TasteModel => (d === "anime" ? tasteAnime : taste);

// ------------------------------------------------------------------ candidates
type Rnd = () => number;
type Block = "garment" | "hosiery" | "shoes" | "body";
function blockOf(g: "global" | "local", f: string): Block {
  if (f.startsWith("anime_")) {
    // anime: garment = outfit + style + neckwear, hosiery = hair, shoes = face, body = body / view / gesture
    if (g === "global" || /^anime_(outfit_color|neckwear)$/.test(f)) return "garment";
    if (/^anime_hair_|^anime_accessory$/.test(f)) return "hosiery";
    if (/^anime_(eye_|expression|eyewear|face_detail|trait)/.test(f)) return "shoes";
    return "body";
  }
  if (g === "global" || f.startsWith("garment_")) return "garment";
  if (f.startsWith("hosiery_")) return "hosiery";
  if (f.startsWith("shoe_")) return "shoes";
  return "body";
}
const BLOCKS: Block[] = ["garment", "hosiery", "shoes", "body"];

function takeBlock(into: Labels, from: Labels, b: Block) {
  for (const g of ["global", "local"] as const) for (const [f, v] of Object.entries(from[g])) if (blockOf(g, f) === b) into[g][f] = v;
}

/** colours / tones that can be mutated on their own (the rest of a block belongs together) */
const MUTABLE = ["skin_tone", "hosiery_color", "shoe_color", "hosiery_opacity", "leg_build", "shoe_material"];
const ANIME_MUTABLE = ["anime_hair_color", "anime_eye_color", "anime_outfit_color", "anime_skin_tone", "anime_expression", "anime_view"];

/** A child of liked cards: each block comes from a (recency-weighted) liked card or from a fresh random card; sometimes one field is re-rolled. */
function child(vocab: Vocab, parents: Rated[], fresh: Labels, rnd: Rnd): { labels: Labels; pose?: string } {
  const L: Labels = { global: {}, local: {} };
  let pose: string | undefined;
  const pickParent = () => { let i = 0; while (i < parents.length - 1 && rnd() < 0.8) i++; return parents[i]; }; // geometric: recent likes first
  const anchor = pickParent();
  for (const b of BLOCKS) {
    const r = rnd();
    if (r < 0.5) takeBlock(L, sanitize(vocab, anchor.L), b);
    else if (r < 0.72) takeBlock(L, sanitize(vocab, pickParent().L), b);
    else takeBlock(L, fresh, b);
  }
  if (rnd() < 0.3) {
    const mut = vocab.global.anime_outfit ? ANIME_MUTABLE : MUTABLE;
    const f = mut[Math.floor(rnd() * mut.length)], vals = vocab.local[f];
    if (vals?.length && L.local[f] !== undefined) L.local[f] = vals[Math.floor(rnd() * vals.length)];
  }
  pose = anchor.pose;
  return { labels: L, pose };
}

export interface Candidate { labels: Labels; entry?: PoseEntry; feats: Feats }

export interface ChooseArgs {
  vocab: Vocab;
  rnd: Rnd;
  /** fresh random attribute set in the feed's flavour (agrees with itself) */
  gen: (rnd: Rnd) => Labels;
  /** mask-guided: the live pose window of this card */
  window?: WindowEntry[];
  /** features of the cards just above (repeat penalty) */
  recent: Feats[];
  model?: TasteModel;
}

const withPose = (L: Labels, vocab: Vocab, entry: PoseEntry | undefined): Labels => {
  if (!entry) return L;
  const lp = POSE_LEG_POSE[entry.pose as PoseName];
  if (!lp || !vocab.local.leg_pose?.includes(lp)) return L;
  return { global: L.global, local: { ...L.local, leg_pose: lp } };
};

/** Pick the attributes (and pose) of the next "For you" card. */
export function chooseCandidate(a: ChooseArgs): Candidate {
  const m = a.model ?? tasteOf(a.vocab.global.anime_outfit ? "anime" : "leg");
  const mk = (labels: Labels, entry?: PoseEntry): Candidate => {
    const L = withPose(labels, a.vocab, entry);
    return { labels, entry, feats: featuresOf(L, entry?.pose) };
  };
  const entry = () => (a.window ? drawEntry(a.window, a.rnd) : undefined);
  const first = mk(a.gen(a.rnd), entry());
  const parents = m.likedParents();
  if (!m.active) { m.shown(first.feats); return first; }

  const { n } = m.stats;
  const eps = Math.min(0.5, Math.max(0.1, 0.5 - 0.03 * n));
  if (a.rnd() < eps) { m.shown(first.feats); return first; }

  const cands: Candidate[] = [first];
  const N = 36;
  for (let i = 1; i < N; i++) {
    const fresh = a.gen(a.rnd);
    if (parents.length && a.rnd() < 0.6) {
      const c = child(a.vocab, parents, fresh, a.rnd);
      let e = entry();
      // keep a liked pose now and then (when it is still alive in the window)
      if (c.pose && a.window && a.rnd() < 0.5) e = a.window.find((x) => x.entry.pose === c.pose)?.entry ?? e;
      cands.push(mk(c.labels, e));
    } else cands.push(mk(fresh, entry()));
  }
  const beta = 0.18 * Math.max(0.35, 1 - n / 60);
  const scores = cands.map((c) => {
    let rep = 0;
    for (const r of a.recent) { let same = 0; const s = new Set(r.u); for (const k of c.feats.u) if (s.has(k)) same++; rep = Math.max(rep, same / Math.max(1, c.feats.u.length)); }
    return m.predict(c.feats) + beta * m.novelty(c.feats) - 0.25 * Math.max(0, rep - 0.55);
  });
  // softmax draw
  const T = 0.07, mx = Math.max(...scores);
  const ws = scores.map((s) => Math.exp((s - mx) / T));
  let r = a.rnd() * ws.reduce((x, y) => x + y, 0), pick = 0;
  for (let i = 0; i < ws.length; i++) { r -= ws[i]; if (r <= 0) { pick = i; break; } }
  m.shown(cands[pick].feats);
  return cands[pick];
}
