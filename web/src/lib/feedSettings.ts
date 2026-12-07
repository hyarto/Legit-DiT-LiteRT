/**
 * Feed preferences (Settings → Endless feed), kept in localStorage and observable from React.
 *
 * The feed always runs the Feather Mix V2 mask-refine students (the old text-only models are retired); the only choice is the guidance:
 *  - `mask`   (default) every card is guided by a pre-rendered leg-pose silhouette.  `?mask=1|0` in the URL overrides the saved value
 *             for this page load.  Off = "attributes only": random attributes, the model is told there is no silhouette.
 *  - `smooth` low-power smooth-scroll mode (see lib/scrollActivity.ts + FeedEngine.setSmooth).  `?smooth=1|0` overrides it for this page load.
 *
 * Storage key history: `legit.feed.v1` stored `{ model, mask, smooth }` with the old defaults (original model, no mask).  Those values
 * are not carried over – everybody starts on the new default (silhouette-guided) – only `smooth` is.
 */
import type { FeedFlavor } from "./config";

export interface FeedSettings {
  /** guide every card with a leg-pose silhouette (default on) */
  mask: boolean;
  /** low-power smooth-scroll mode: the feed only generates while the page is *not* being scrolled (then at full speed and with a much deeper look-ahead) */
  smooth: boolean;
}

const KEY = "legit.feed.v2";
const OLD_KEY = "legit.feed.v1";
const subs = new Set<() => void>();
let cur: FeedSettings | null = null;

function load(): FeedSettings {
  const s: FeedSettings = { mask: true, smooth: false };
  try {
    if (typeof localStorage !== "undefined") {
      const raw = localStorage.getItem(KEY);
      if (raw) {
        const j = JSON.parse(raw) as Partial<FeedSettings>;
        if (typeof j.mask === "boolean") s.mask = j.mask;
        if (typeof j.smooth === "boolean") s.smooth = j.smooth;
      } else {
        // first start on this version: keep the smooth-scroll preference of the old key, take the new guidance default
        const old = localStorage.getItem(OLD_KEY);
        if (old) { const j = JSON.parse(old) as { smooth?: unknown }; if (typeof j.smooth === "boolean") s.smooth = j.smooth; }
      }
    }
  } catch { /* private mode / corrupt value → defaults */ }
  if (typeof location !== "undefined") {
    const q = new URLSearchParams(location.search);
    const m = q.get("mask");
    if (m === "1" || m === "true") s.mask = true;
    else if (m === "0" || m === "false") s.mask = false;
    const sm = q.get("smooth");
    if (sm === "1" || sm === "true") s.smooth = true;
    else if (sm === "0" || sm === "false") s.smooth = false;
  }
  return s;
}

export const getFeedSettings = (): FeedSettings => (cur ??= load());

export function setFeedSettings(p: Partial<FeedSettings>) {
  cur = { ...getFeedSettings(), ...p };
  try { localStorage.setItem(KEY, JSON.stringify(cur)); } catch { /* ignore */ }
  subs.forEach((f) => f());
}

export const subscribeFeedSettings = (cb: () => void) => { subs.add(cb); return () => { subs.delete(cb); }; };

/** The flavour the feed runs.  Silhouette guidance needs nothing but the mask-refine model, so there is no availability fallback any more. */
export function resolveFlavor(fs: FeedSettings, _maskAvailable?: boolean): FeedFlavor {
  return fs.mask ? "mask" : "refine";
}
