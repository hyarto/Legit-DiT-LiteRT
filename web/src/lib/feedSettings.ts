/**
 * Feed preferences (Settings → Endless feed), kept in localStorage and observable from React.
 *
 *  - `model` which student family generates the endless feed: the `original` cfg4 (default) or the Feather Mix V2
 *            `maskrefine` cfg4 – the mask model can be used as a plain feed model, with or without silhouettes.
 *            `?feedmodel=original|maskrefine` in the URL overrides the saved value for this page load.
 *  - `mask`  guide every card with a pre-rendered leg-pose silhouette (needs the mask-refine model, so it implies
 *            `model = maskrefine`).  `?mask=1|0` in the URL overrides the saved value for this page load.
 *  - `smooth` low-power smooth-scroll mode (see lib/scrollActivity.ts + FeedEngine.setSmooth).  `?smooth=1|0` overrides it for this page load.
 */
import type { FeedFlavor } from "./config";

export type FeedModel = "original" | "maskrefine";
export interface FeedSettings {
  model: FeedModel;
  mask: boolean;
  /** low-power smooth-scroll mode: the feed only generates while the page is *not* being scrolled (then at full speed and with a much deeper look-ahead) */
  smooth: boolean;
}

const KEY = "legit.feed.v1";
const subs = new Set<() => void>();
let cur: FeedSettings | null = null;

function load(): FeedSettings {
  const s: FeedSettings = { model: "original", mask: false, smooth: false };
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(KEY) : null;
    if (raw) {
      const j = JSON.parse(raw) as Partial<FeedSettings>;
      if (typeof j.mask === "boolean") s.mask = j.mask;
      if (typeof j.smooth === "boolean") s.smooth = j.smooth;
      if (j.model === "original" || j.model === "maskrefine") s.model = j.model;
      // settings saved before the model option existed: mask-guided implied the mask-refine model
      else if (j.mask) s.model = "maskrefine";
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
    const fm = q.get("feedmodel");
    if (fm === "original" || fm === "maskrefine") s.model = fm;
  }
  s.mask = !!s.mask;
  if (s.mask) s.model = "maskrefine";
  return s;
}

export const getFeedSettings = (): FeedSettings => (cur ??= load());

export function setFeedSettings(p: Partial<FeedSettings>) {
  const n = { ...getFeedSettings(), ...p };
  // silhouettes are only understood by the mask-refine students; going back to the original model drops them
  if (p.model === "original" && p.mask === undefined) n.mask = false;
  if (n.mask) n.model = "maskrefine";
  cur = n;
  try { localStorage.setItem(KEY, JSON.stringify(cur)); } catch { /* ignore */ }
  subs.forEach((f) => f());
}

export const subscribeFeedSettings = (cb: () => void) => { subs.add(cb); return () => { subs.delete(cb); }; };

/** The flavour the feed actually runs, given what the release offers (`maskAvailable` = mask-refine feed model + vocabulary are there). */
export function resolveFlavor(fs: FeedSettings, maskAvailable: boolean): FeedFlavor {
  if (!maskAvailable) return "plain";
  if (fs.mask) return "mask";
  return fs.model === "maskrefine" ? "refine" : "plain";
}
