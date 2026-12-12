/**
 * Which model the app uses.  Two independent choices, both kept in localStorage and observable from React
 * (`useSyncExternalStore(subscribeModel, …)`):
 *
 *  - the **leg model**: **Aspen** (`maskrefine`, default) or **Vinca** (`vinca`)  → `getModel()` / `setModel()`.  The Studio, the
 *    Settings pickers and the leg feed use it.  `?model=aspen|vinca` overrides the saved value for this page load.
 *  - the **domain** of the endless feed: `leg` (the Legit-DiT leg models above) or `anime` (Anime Aspen Refine: own vocabulary,
 *    own decoder)  → `getDomain()` / `setDomain()`.  `?domain=anime|leg` (or `?model=anime`) overrides it for this page load.
 *
 * `currentModel()` is what the *feed* runs: `anime` in the anime domain, otherwise the leg model.  Every helper in lib/config.ts that
 * picks a weight file defaults to it (feed engine, batch benchmark, offline saving).  Only types are imported from config
 * (config imports this file).
 */
import type { Variant } from "./config";

const KEY = "legit.model.v1";
const DOMAIN_KEY = "legit.domain.v1";
export type Domain = "leg" | "anime";
const subs = new Set<() => void>();
let curLeg: Variant | null = null;
let curDomain: Domain | null = null;

const parseLeg = (s: string | null | undefined): Variant | null => {
  const t = (s ?? "").toLowerCase();
  return t === "vinca" ? "vinca" : t === "aspen" || t === "maskrefine" ? "maskrefine" : null;
};
const parseDomain = (s: string | null | undefined): Domain | null => {
  const t = (s ?? "").toLowerCase();
  return t === "anime" ? "anime" : t === "leg" || t === "legs" ? "leg" : null;
};
const query = (k: string) => (typeof location !== "undefined" ? new URLSearchParams(location.search).get(k) : null);
const stored = (k: string) => { try { return typeof localStorage !== "undefined" ? localStorage.getItem(k) : null; } catch { return null; /* private mode */ } };

const loadLeg = (): Variant => parseLeg(query("model")) ?? parseLeg(stored(KEY)) ?? "maskrefine";
const loadDomain = (): Domain =>
  parseDomain(query("domain")) ?? (query("model")?.toLowerCase() === "anime" ? "anime" : null) ?? parseDomain(stored(DOMAIN_KEY)) ?? "leg";

/** the leg model (Aspen / Vinca) – Studio, Settings, leg feed */
export const getModel = (): Variant => (curLeg ??= loadLeg());
export const getDomain = (): Domain => (curDomain ??= loadDomain());
/** what the endless feed runs right now */
export const currentModel = (): Variant => (getDomain() === "anime" ? "anime" : getModel());
export const getFeedModel = currentModel;

/** `persist = false` only changes this session (used to fall back to Aspen when the release has no Vinca without forgetting the choice). */
export function setModel(v: Variant, persist = true) {
  if (v === "anime") { setDomain("anime", persist); return; }
  if (v === getModel()) return;
  curLeg = v;
  if (persist) try { localStorage.setItem(KEY, v); } catch { /* ignore */ }
  subs.forEach((f) => f());
}

export function setDomain(d: Domain, persist = true) {
  if (d === getDomain()) return;
  curDomain = d;
  if (persist) try { localStorage.setItem(DOMAIN_KEY, d); } catch { /* ignore */ }
  subs.forEach((f) => f());
}

export const subscribeModel = (cb: () => void) => { subs.add(cb); return () => { subs.delete(cb); }; };
