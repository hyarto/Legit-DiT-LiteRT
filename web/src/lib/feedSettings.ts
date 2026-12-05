/**
 * Feed preferences (Settings → Endless feed), kept in localStorage and observable from React.
 *
 *  - `mask`  mask-guided feed: the Feather Mix V2 (mask-refine) students, every card guided by a pre-rendered leg-pose
 *            silhouette plus random attributes.  `?mask=1|0` in the URL overrides the saved value for this page load.
 */
export interface FeedSettings {
  mask: boolean;
}

const KEY = "legit.feed.v1";
const subs = new Set<() => void>();
let cur: FeedSettings | null = null;

function load(): FeedSettings {
  const s: FeedSettings = { mask: false };
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(KEY) : null;
    if (raw) Object.assign(s, JSON.parse(raw));
  } catch { /* private mode / corrupt value → defaults */ }
  if (typeof location !== "undefined") {
    const q = new URLSearchParams(location.search).get("mask");
    if (q === "1" || q === "true") s.mask = true;
    else if (q === "0" || q === "false") s.mask = false;
  }
  s.mask = !!s.mask;
  return s;
}

export const getFeedSettings = (): FeedSettings => (cur ??= load());

export function setFeedSettings(p: Partial<FeedSettings>) {
  cur = { ...getFeedSettings(), ...p };
  try { localStorage.setItem(KEY, JSON.stringify(cur)); } catch { /* ignore */ }
  subs.forEach((f) => f());
}

export const subscribeFeedSettings = (cb: () => void) => { subs.add(cb); return () => { subs.delete(cb); }; };
