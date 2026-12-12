/**
 * Feed inference preferences (Settings → Endless feed → Inference), kept in localStorage and observable from React.
 *
 *  - `precision`  GPU precision of the feed models: `auto` = follow the page's GPU-precision choice (fp16 whenever the adapter
 *                 has `shader-f16`), `fp16` = allow / prefer fp16, `fp32` = never fp16.  Whatever is chosen, an fp16 run that
 *                 produces NaN/Inf/constant output is retried in fp32 and (for `auto`) remembered as "bad on this device".
 *  - `batch`      how many cards the DiT advances per GPU call.  0 = auto (what the in-app benchmark found fastest on this
 *                 device, 1 until it has been run).  Needs the `-b<N>` weights in the release (see `availableBatches`).
 *  - `memMB`      GPU memory the feed may use.  Browsers can neither tell how much GPU memory is free nor how much a model
 *                 needs, so the page *estimates* the footprint of a batch size (weights + activations from the manifest) and
 *                 refuses batch sizes that do not fit this budget.  0 = auto (≈30 % of `navigator.deviceMemory`).
 *
 * URL overrides for one page load: `?feedprec=auto|fp16|fp32`, `?batch=<n>|auto`, `?mem=<MB>`.
 */
import type { Manifest } from "./assets";
import { currentModel } from "./model";
import { batchName, decoderFile, feedFile, hqFile, type FeedFlavor, type HqKind } from "./config";

export type PrecisionPref = "auto" | "fp16" | "fp32";
export interface BenchRow {
  batch: number;
  /** ms per DiT call (median, includes the read-back) */
  ms: number;
  /** ms per sample-step (= ms / batch) */
  perSample: number;
  /** ms to decode `batch` latents: b1 decoder one after the other / batched decoder (0 = n/a) */
  decSingle: number;
  decBatched: number;
  /** compile time in s */
  compile: number;
  /** max |batched − single| over every slot (same inputs through the b1 model) */
  maxDiff: number;
  estMB: number;
  /** why the row has no numbers */
  skipped?: string;
}
export interface BenchSummary {
  key: string;
  at: number;
  precision: "fp16" | "fp32";
  backend: string;
  rows: BenchRow[];
  /** best batch size: highest throughput (4 DiT steps + decode per card) inside the memory budget, only if ≥ 8 % better than batch 1 */
  best: number;
}
export interface FeedPerf {
  precision: PrecisionPref;
  batch: number;
  memMB: number;
  /** adapters on which fp16 gave NaN / constant output (so `auto` does not try it again) */
  fp16Bad: string[];
  bench: BenchSummary[];
}

const KEY = "legit.feedperf.v1";
const subs = new Set<() => void>();
let cur: FeedPerf | null = null;

function load(): FeedPerf {
  const s: FeedPerf = { precision: "auto", batch: 0, memMB: 0, fp16Bad: [], bench: [] };
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(KEY) : null;
    if (raw) {
      const j = JSON.parse(raw) as Partial<FeedPerf>;
      if (j.precision === "auto" || j.precision === "fp16" || j.precision === "fp32") s.precision = j.precision;
      if (typeof j.batch === "number" && j.batch >= 0 && j.batch <= 16) s.batch = Math.floor(j.batch);
      if (typeof j.memMB === "number" && j.memMB >= 0) s.memMB = Math.floor(j.memMB);
      if (Array.isArray(j.fp16Bad)) s.fp16Bad = j.fp16Bad.filter((x) => typeof x === "string");
      if (Array.isArray(j.bench)) s.bench = j.bench.filter((b) => b && typeof b.key === "string" && Array.isArray(b.rows)).slice(0, 8);
    }
  } catch { /* private mode / corrupt value → defaults */ }
  if (typeof location !== "undefined") {
    const q = new URLSearchParams(location.search);
    const p = q.get("feedprec");
    if (p === "auto" || p === "fp16" || p === "fp32") s.precision = p;
    const b = q.get("batch");
    if (b === "auto") s.batch = 0;
    else if (b && /^\d+$/.test(b)) s.batch = Math.min(16, Number(b));
    const m = q.get("mem");
    if (m && /^\d+$/.test(m)) s.memMB = Number(m);
  }
  return s;
}

export const getFeedPerf = (): FeedPerf => (cur ??= load());
export const subscribeFeedPerf = (cb: () => void) => { subs.add(cb); return () => { subs.delete(cb); }; };

export function setFeedPerf(p: Partial<FeedPerf>) {
  cur = { ...getFeedPerf(), ...p };
  try { localStorage.setItem(KEY, JSON.stringify(cur)); } catch { /* ignore */ }
  subs.forEach((f) => f());
}

export function markFp16Bad(adapter: string) {
  const c = getFeedPerf();
  if (!c.fp16Bad.includes(adapter)) setFeedPerf({ fp16Bad: [...c.fp16Bad, adapter] });
}

// ------------------------------------------------------------------ benchmark state (the feed releases the GPU while it runs)
export interface BenchState { running: boolean; msg: string }
let bench: BenchState = { running: false, msg: "" };
const benchSubs = new Set<() => void>();
export const getBenchState = () => bench;
export const subscribeBench = (cb: () => void) => { benchSubs.add(cb); return () => { benchSubs.delete(cb); }; };
export function setBenchState(p: Partial<BenchState>) { bench = { ...bench, ...p }; benchSubs.forEach((f) => f()); }

// ------------------------------------------------------------------ memory model
const MB = 1 << 20;

/** Batch sizes the release offers for a flavour: the DiT file must exist (the batched decoder is optional). */
export function availableBatches(m: Manifest | null, flavor: FeedFlavor): number[] {
  const out = [1];
  if (!m) return out;
  const base = feedFile(flavor);
  for (let b = 2; b <= 16; b++) if (m.files[batchName(base, b)]) out.push(b);
  return out;
}

/** GPU memory the feed may use when the user left it on auto: 30 % of the (coarse, capped at 8 GB) `navigator.deviceMemory`. */
export function autoBudgetMB(): number {
  const dm = (typeof navigator !== "undefined" ? (navigator as any).deviceMemory : undefined) as number | undefined;
  const gb = dm && dm > 0 ? dm : 4;
  return Math.round(Math.min(3072, Math.max(768, gb * 1024 * 0.3)));
}
export const budgetMB = (p: FeedPerf) => (p.memMB > 0 ? p.memMB : autoBudgetMB());

export interface Footprint { weights: number; acts: number; decoder: number; hq: number; overhead: number; total: number }

/**
 * Estimated GPU footprint (MB) of the feed with batch size `b`:
 *   DiT weights (counted at fp32 size even for fp16 – we do not know whether the delegate keeps half copies)
 * + DiT activations (peak live tensors per sample from the manifest × b, halved for fp16, 1.5× allocator slack)
 * + the TAEF2 decoders (b1 and the batched one) with their activations
 * + the 8-step cfg8 model when it is a separate file
 * + 256 MB for the runtime / swap-chain / driver.
 * It is an estimate – the browser has no API for GPU memory – which is why the budget is a setting.
 */
export function footprintMB(m: Manifest, flavor: FeedFlavor, b: number, precision: "fp16" | "fp32", hq: HqKind): Footprint {
  const f = (name: string) => m.files[name];
  const k = precision === "fp16" ? 0.5 : 1;
  const act = (name: string, fallback: number) => (f(name)?.act_peak_bytes ?? fallback);
  const dit = f(batchName(feedFile(flavor), b)) ?? f(feedFile(flavor));
  const weights = (dit?.bytes ?? 250e6) / MB;
  const acts = (act(feedFile(flavor), 40 * MB) * b * k * 1.5) / MB;
  const dec1 = f(decoderFile(currentModel())), decB = b > 1 ? f(batchName(decoderFile(currentModel()), b)) : undefined;
  const decoder = ((dec1?.bytes ?? 6e6) + act(decoderFile(currentModel()), 80 * MB) * k * (1 + (decB ? b : 0)) + (decB?.bytes ?? 0)) / MB;
  const h8 = hq === "cfg8" ? f(hqFile(flavor, "cfg8")) : undefined;
  const hqSep = h8 ? (h8.bytes + (h8.act_peak_bytes ?? 40 * MB) * k) / MB : 0;
  const overhead = 256;
  return { weights, acts, decoder, hq: hqSep, overhead, total: weights + acts + decoder + hqSep + overhead };
}

export interface BatchChoice {
  batch: number;
  requested: number;
  /** why it differs from what the user asked for */
  note?: string;
  est: Record<number, number>;
}

/** per adapter, precision and generation model (Aspen = `maskrefine` – the key older saved benchmarks already use) */
export const benchKey = (adapter: string, precision: string, _flavor?: FeedFlavor) => `${adapter || "?"}|${precision}|${currentModel()}`;

/** The batch size the feed will use: the user's choice (or the benchmark's), clamped to what the release ships and what the memory budget fits. */
export function chooseBatch(p: FeedPerf, m: Manifest | null, flavor: FeedFlavor, precision: "fp16" | "fp32", hq: HqKind, adapter: string, backend: string): BatchChoice {
  const avail = availableBatches(m, flavor);
  const est: Record<number, number> = {};
  if (!m) return { batch: 1, requested: 1, est };
  for (const b of avail) est[b] = footprintMB(m, flavor, b, precision, hq).total;
  const budget = budgetMB(p);
  let requested = p.batch;
  if (!requested) requested = p.bench.find((r) => r.key === benchKey(adapter, precision, flavor))?.best ?? 1;
  if (backend === "wasm" && p.batch === 0) requested = 1; // CPU gains nothing from batching (see README), so auto never picks it there
  let batch = 1, note: string | undefined;
  for (const b of avail) if (b <= requested && est[b] <= budget) batch = b;
  if (batch < requested) {
    const over = avail.filter((b) => b > batch && b <= requested);
    const top = over[over.length - 1];
    note = top ? `batch ${top} needs ≈${Math.round(est[top])} MB > budget ${budget} MB – using ${batch}` : `batch ${requested} is not in the release – using ${batch}`;
  }
  return { batch, requested, note, est };
}
