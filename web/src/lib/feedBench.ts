/**
 * In-browser benchmark of the feed's batch sizes on THIS device (Settings → Endless feed → Inference → Benchmark).
 *
 * For every batch size the release ships (and the memory budget allows) it downloads the `-b<N>` student, compiles it, runs the
 * same dummy cards through it, and times
 *   · one DiT call (median of a few runs, including the read-back – exactly what the feed pays per atom)
 *   · decoding N latents with the b1 TAEF2 decoder one after the other vs. the batched decoder
 * It also checks that slot k of the batched model equals the b1 model on the same inputs.  Only ONE DiT is resident at a time, the
 * models are deleted afterwards, and a compile / run failure (e.g. out of GPU memory) stops the sweep at that size.
 */
import { ditIo, loadWeights, type Manifest } from "./assets";
import { currentModel } from "./model";
import { decoderFile, feedSteps, batchName, feedFile, feedVariantKey, type FeedFlavor, type HqKind } from "./config";
import { availableBatches, benchKey, footprintMB, type BenchRow, type BenchSummary } from "./feedPerf";
import { Pipeline, ensureRuntime, flowSchedule, gaussianNoise, timeFeatures, webgpuUsable, type BackendChoice, type Loaded } from "./pipeline";
import type { Vocab } from "./attributes";

export interface BenchOptions {
  manifest: Manifest;
  flavor: FeedFlavor;
  hq: HqKind;
  precision: "fp16" | "fp32";
  choice: BackendChoice;
  budgetMB: number;
  onStatus: (m: string) => void;
  isCancelled: () => boolean;
}

const median = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
const mb = (n: number) => `${Math.round(n / 1e6)} MB`;

export async function runFeedBench(o: BenchOptions): Promise<BenchSummary> {
  const { manifest, flavor } = o;
  await ensureRuntime();
  const g = await webgpuUsable();
  const backend = o.choice === "wasm" ? "wasm" : o.choice === "webgpu" ? "webgpu" : g.ok ? "webgpu" : "wasm";
  const pipe = new Pipeline(manifest, {} as Vocab);
  pipe.precision = o.precision;
  await pipe.settlePrecision(backend);
  const precision = pipe.precision;
  const io = ditIo(manifest, feedVariantKey(flavor));
  const [, H, W, C] = io.latent_nhwc, [, MH, MW] = io.pose_mask_nhwc;
  const per = H * W * C;
  const times = flowSchedule(feedSteps(currentModel()), io.sampling.shift);

  const maxB = Math.max(...availableBatches(manifest, flavor));
  // the dummy cards: distinct noise / time per slot, an attribute id per field, no pose mask
  const slot = (k: number) => {
    const t = times[k % feedSteps(currentModel())], dt = Math.fround(times[k % feedSteps(currentModel())] - times[(k % feedSteps(currentModel())) + 1]);
    const gl = io.global_onehot[1] * io.global_onehot[2], ll = io.local_onehot[1] * io.local_onehot[2];
    const gOne = new Float32Array(gl), lOne = new Float32Array(ll);
    for (let f = 0; f < io.global_onehot[1]; f++) gOne[f * io.global_onehot[2] + 1 + ((k + f) % 3)] = 1;
    for (let f = 0; f < io.local_onehot[1]; f++) lOne[f * io.local_onehot[2] + 1 + ((k + f) % 2)] = 1;
    return { x: gaussianNoise(per, 1000 + k), tf: timeFeatures(t), sf: timeFeatures(dt), gOne, lOne };
  };
  const slots = Array.from({ length: maxB }, (_, k) => slot(k));
  const feed = (l: Loaded, B: number) => {
    const gl = slots[0].gOne.length, ll = slots[0].lOne.length;
    const x = new Float32Array(B * per), tf = new Float32Array(B * 256), sf = new Float32Array(B * 256), gg = new Float32Array(B * gl), lo = new Float32Array(B * ll);
    for (let b = 0; b < B; b++) { const s = slots[b]; x.set(s.x, b * per); tf.set(s.tf, b * 256); sf.set(s.sf, b * 256); gg.set(s.gOne, b * gl); lo.set(s.lOne, b * ll); }
    return pipe.run(l, {
      x: [x, [B, H, W, C]], time_feat: [tf, [B, 256]], step_feat: [sf, [B, 256]],
      global_onehot: [gg, [B, ...io.global_onehot.slice(1)]], local_onehot: [lo, [B, ...io.local_onehot.slice(1)]],
      pose_mask: [new Float32Array(B * MH * MW), [B, MH, MW, 1]], pose_present: [new Float32Array(B), [B]],
    });
  };
  const fileBytes = async (file: string, label: string) => {
    const meta = manifest.files[file];
    return loadWeights(file, meta, ({ loaded, total, phase }) => o.onStatus(`${label}: ${phase === "cache" ? "reading cache" : phase === "verify" ? "verifying" : `downloading ${mb(loaded)} / ${mb(total)}`}`));
  };
  const compile = async (file: string, label: string, batch: number) => {
    const bytes = await fileBytes(file, label);
    o.onStatus(`${label}: compiling…`);
    const t0 = performance.now();
    const l = await pipe.compile(bytes, backend, file, batch);
    return { l, sec: (performance.now() - t0) / 1000 };
  };
  const time = async (fn: () => Promise<unknown>, runs: number) => { await fn(); const ts: number[] = []; for (let i = 0; i < runs; i++) { const t = performance.now(); await fn(); ts.push(performance.now() - t); } return median(ts); };

  const rows: BenchRow[] = [];
  let dec1: Loaded | null = null;
  let ref: Float32Array[] = [];
  const latents = slots.map((s) => s.x);
  try {
    dec1 = (await compile(decoderFile(currentModel()), "decoder b1", 1)).l;
    const dec = (l: Loaded, n: number) => { const cat = new Float32Array(n * per); latents.slice(0, n).forEach((x, i) => cat.set(x, i * per)); return pipe.run(l, { latent: [cat, [n, H, W, C]] }); };

    for (const B of availableBatches(manifest, flavor)) {
      if (o.isCancelled()) break;
      const est = footprintMB(manifest, flavor, B, precision, o.hq).total;
      const row: BenchRow = { batch: B, ms: 0, perSample: 0, decSingle: 0, decBatched: 0, compile: 0, maxDiff: 0, estMB: Math.round(est) };
      if (B > 1 && est > o.budgetMB) { row.skipped = `needs ≈${Math.round(est)} MB > budget ${o.budgetMB} MB`; rows.push(row); continue; }
      let model: Loaded | null = null, decN: Loaded | null = null;
      try {
        const file = batchName(feedFile(flavor), B);
        const c = await compile(file, `DiT b${B}`, B);
        model = c.l; row.compile = c.sec;
        o.onStatus(`DiT b${B}: timing…`);
        row.ms = await time(() => feed(model!, B), 5);
        row.perSample = row.ms / B;
        const out = await feed(model, B);
        if (B === 1) {
          // reference: every slot through the b1 model on its own
          ref = [out];
          for (let k = 1; k < maxB; k++) { const s = slots[k]; const one = await pipe.run(model, { x: [s.x, [1, H, W, C]], time_feat: [s.tf, [1, 256]], step_feat: [s.sf, [1, 256]], global_onehot: [s.gOne, io.global_onehot], local_onehot: [s.lOne, io.local_onehot], pose_mask: [new Float32Array(MH * MW), [1, MH, MW, 1]], pose_present: [new Float32Array(1), [1]] }); ref.push(one); }
          ref[0] = await pipe.run(model, { x: [slots[0].x, [1, H, W, C]], time_feat: [slots[0].tf, [1, 256]], step_feat: [slots[0].sf, [1, 256]], global_onehot: [slots[0].gOne, io.global_onehot], local_onehot: [slots[0].lOne, io.local_onehot], pose_mask: [new Float32Array(MH * MW), [1, MH, MW, 1]], pose_present: [new Float32Array(1), [1]] });
        } else {
          for (let k = 0; k < B; k++) for (let i = 0; i < per; i++) row.maxDiff = Math.max(row.maxDiff, Math.abs(out[k * per + i] - ref[k][i]));
        }
        o.onStatus(`decoder b${B}: timing…`);
        row.decSingle = await time(async () => { for (let i = 0; i < B; i++) await dec(dec1!, 1); }, 3);
        const decFile = batchName(decoderFile(currentModel()), B);
        if (B > 1 && manifest.files[decFile]) {
          decN = (await compile(decFile, `decoder b${B}`, B)).l;
          row.decBatched = await time(() => dec(decN!, B), 3);
        }
      } catch (e) {
        row.skipped = `failed: ${e instanceof Error ? e.message : String(e)}`;
        rows.push(row);
        break; // do not try bigger sizes after a failure (out of memory / device lost)
      } finally {
        try { model?.model.delete(); } catch { /* gone */ }
        try { decN?.model.delete(); } catch { /* gone */ }
      }
      rows.push(row);
    }
  } finally {
    try { dec1?.model.delete(); } catch { /* gone */ }
  }

  // cost of one finished card = feedSteps(currentModel()) DiT sample-steps + one decode
  const tol = precision === "fp16" ? 0.25 : 1e-3;
  const cost = (r: BenchRow) => feedSteps(currentModel()) * r.perSample + (r.decBatched && r.batch > 1 ? Math.min(r.decBatched, r.decSingle) : r.decSingle) / r.batch;
  const ok = rows.filter((r) => !r.skipped && r.ms > 0 && (r.batch === 1 || r.maxDiff <= tol));
  const base = ok.find((r) => r.batch === 1);
  let best = 1;
  if (base) {
    let bc = cost(base) * 0.92; // must be at least 8 % faster than batch 1
    for (const r of ok) if (r.batch > 1 && cost(r) < bc) { best = r.batch; bc = cost(r); }
  }
  return { key: benchKey(g.adapter ?? "", precision, flavor), at: Date.now(), precision, backend, rows, best };
}

export const benchCost = (r: BenchRow) => feedSteps(currentModel()) * r.perSample + (r.decBatched && r.batch > 1 ? Math.min(r.decBatched, r.decSingle) : r.decSingle) / r.batch;
