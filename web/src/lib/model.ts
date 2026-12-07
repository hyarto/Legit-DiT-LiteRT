/**
 * Which generation model the app uses: **Aspen** (`maskrefine`, the original default) or **Vinca** (`vinca`).
 *
 * Kept in localStorage and observable from React (`useSyncExternalStore(subscribeModel, getModel)`).  `?model=aspen|vinca` in the URL
 * overrides the saved value for this page load.  Everything that picks a weight file (Studio, the endless feed, the batch benchmark,
 * offline saving) reads it – `lib/config.ts` has the file-name helpers.  Only types are imported from config (it imports this file).
 */
import type { Variant } from "./config";

const KEY = "legit.model.v1";
const subs = new Set<() => void>();
let cur: Variant | null = null;

const parse = (s: string | null | undefined): Variant | null => {
  const t = (s ?? "").toLowerCase();
  return t === "vinca" ? "vinca" : t === "aspen" || t === "maskrefine" ? "maskrefine" : null;
};

function load(): Variant {
  let v: Variant = "maskrefine";
  try { v = parse(typeof localStorage !== "undefined" ? localStorage.getItem(KEY) : null) ?? v; } catch { /* private mode */ }
  if (typeof location !== "undefined") v = parse(new URLSearchParams(location.search).get("model")) ?? v;
  return v;
}

export const getModel = (): Variant => (cur ??= load());
export const currentModel = getModel;

/** `persist = false` only changes this session (used to fall back to Aspen when the release has no Vinca without forgetting the choice). */
export function setModel(v: Variant, persist = true) {
  if (v === getModel()) return;
  cur = v;
  if (persist) try { localStorage.setItem(KEY, v); } catch { /* ignore */ }
  subs.forEach((f) => f());
}

export const subscribeModel = (cb: () => void) => { subs.add(cb); return () => { subs.delete(cb); }; };
