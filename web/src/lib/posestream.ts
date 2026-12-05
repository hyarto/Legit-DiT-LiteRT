/**
 * The evolving pose pool of the mask-guided endless feed.
 *
 * Instead of one fixed pool of poses for the whole feed, the feed walks through an endless, deterministic *stream* of
 * pose entries (preset pose × camera view × seeded variation – see `legrig.ts`).  A card at position `index` only draws
 * from a sliding window of that stream:
 *
 *   head(index)   = START - 1 + floor(index / EVERY)   – a new entry is introduced every EVERY cards
 *   window(index) = entries head-WINDOW+1 … head        – the oldest entry leaves the window as a new one enters
 *   weight(entry) = freshness                           – new poses are favoured, old ones fade out before they retire
 *
 * So the further down you scroll the more poses you have seen (every one of them new), and the poses from the top of the
 * feed no longer come back.  The stream is a function of the feed seed only, so a shuffle starts a different one.
 */
import { POSE_NAMES, VIEWS, type PoseName } from "./legrig";

export interface PoseEntry { k: number; pose: PoseName; yaw: number; pitch: number; jitter?: number }

/** entries available on the first screen */
export const POSE_START = 5;
/** a new entry joins the window every this many cards */
export const POSE_EVERY = 6;
/** how many entries are alive at the same time */
export const POSE_WINDOW = 8;

function hash(a: number, b: number) {
  let h = (Math.imul(a | 0, 0x9e3779b1) ^ Math.imul((b + 0x7f4a7c15) | 0, 0x85ebca6b)) >>> 0;
  h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d) >>> 0; h ^= h >>> 12; h = Math.imul(h, 0x297a2d39) >>> 0; h ^= h >>> 15;
  return h >>> 0;
}

/** per feed seed: the base poses of the stream, grown on demand – a shuffled bag per round, never the same pose twice in a row */
const bases = new Map<number, PoseName[]>();
function basePose(feedSeed: number, k: number): PoseName {
  let seq = bases.get(feedSeed);
  if (!seq) { if (bases.size > 50) bases.clear(); bases.set(feedSeed, (seq = [])); }
  const n = POSE_NAMES.length;
  while (seq.length <= k) {
    const r = Math.floor(seq.length / n);
    const bag = POSE_NAMES.slice();
    for (let i = n - 1; i > 0; i--) { const j = hash(feedSeed ^ 0x51ed, r * 64 + i) % (i + 1); [bag[i], bag[j]] = [bag[j], bag[i]]; }
    if (seq.length && bag[0] === seq[seq.length - 1]) [bag[0], bag[1]] = [bag[1], bag[0]];
    seq.push(...bag);
  }
  return seq[k];
}

const memo = new Map<string, PoseEntry>();
/** Entry `k` of the stream belonging to `feedSeed` (deterministic). */
export function poseEntry(feedSeed: number, k: number): PoseEntry {
  const key = `${feedSeed}:${k}`;
  let e = memo.get(key);
  if (e) return e;
  const pose = basePose(feedSeed, k);
  const [yaw, pitch] = VIEWS[hash(feedSeed ^ 0xa11ce, k) % VIEWS.length];
  e = { k, pose, yaw, pitch, ...(k >= POSE_START ? { jitter: 1 + (hash(feedSeed ^ 0xbeef, k) % 900000) } : {}) };
  if (memo.size > 4000) memo.clear();
  memo.set(key, e);
  return e;
}

/** newest entry that exists for the card at `index` */
export const poseHead = (index: number) => POSE_START - 1 + Math.floor(Math.max(0, index) / POSE_EVERY);

export interface WindowEntry { entry: PoseEntry; weight: number }

/** The living entries for the card at `index` (newest first) with their freshness weights. */
export function poseWindow(feedSeed: number, index: number): WindowEntry[] {
  const head = poseHead(index), out: WindowEntry[] = [];
  // part of the way to the next entry the oldest one is already fading: it leaves at the head step, not abruptly
  const phase = (Math.max(0, index) % POSE_EVERY) / POSE_EVERY;
  for (let k = head; k >= 0 && k > head - POSE_WINDOW; k--) {
    const age = head - k + phase;
    out.push({ entry: poseEntry(feedSeed, k), weight: Math.exp(-age / 3.1) + 0.05 });
  }
  return out;
}

/** Weighted draw from a window. */
export function drawEntry(w: WindowEntry[], rnd: () => number): PoseEntry {
  let t = 0;
  for (const x of w) t += x.weight;
  let r = rnd() * t;
  for (const x of w) { r -= x.weight; if (r <= 0) return x.entry; }
  return w[w.length - 1].entry;
}

/** Entries that will join the window within the next `lookahead` cards (for pre-rendering their silhouettes). */
export function upcomingEntries(feedSeed: number, index: number, lookahead: number): PoseEntry[] {
  const a = poseHead(index), b = poseHead(index + lookahead), out: PoseEntry[] = [];
  for (let k = a + 1; k <= b; k++) out.push(poseEntry(feedSeed, k));
  return out;
}
