/**
 * Endless-feed engine.
 *
 *  - feed previews : 4-step distilled student (cfg4) + TAEF2 tiny decoder, pre-generated in the background
 *  - on open       : 8-step image (cfg8 student, or cfg4 run for 8 steps) from the *same* seed → TAEF2.  That is the final
 *                    image – there is no super-resolution stage any more (in no mode).
 *
 * Everything that touches the GPU is split into small "atoms" (one DiT step, one decode, one
 * compile) that run strictly one after another in a single loop.  After every atom the loop re-evaluates what is
 * most important, so a refine job started from the viewer pre-empts the background feed at step granularity
 * without losing any already-computed step of the feed image that was in flight.
 */
import { currentModel } from "./model";
import { ditIo, loadWeights, type DitIo, type Manifest } from "./assets";
import { partialBytes } from "./download";
import { onehot, type Vocab } from "./attributes";
import { batchName, decoderFile, feedFile, feedSteps, feedVariantKey, hqFile, hqSteps, type FeedFlavor, type HqKind, type Variant } from "./config";
import type { FeedItem, FeedStore } from "./feed";
import { imageDataToBlob, toUnit, unitToImageData } from "./image";
import { isScrolling, onScrollIdle } from "./scrollActivity";
import { Pipeline, assertAlive, ensureRuntime, flowSchedule, gaussianNoise, timeFeatures, webgpuUsable, type Backend, type BackendChoice, type Loaded } from "./pipeline";

export type Key = "fast" | "dec" | "hq";
export interface ModelInfo { state: "idle" | "downloading" | "downloaded" | "compiling" | "ready" | "error"; loaded: number; total: number; note?: string; full?: boolean; backend?: Backend }
export interface EngineStatus {
  phase: "idle" | "loading" | "ready" | "error";
  err?: string;
  backend: Backend | null;
  precision: "fp16" | "fp32";
  hqKind: HqKind;
  models: Record<Key, ModelInfo>;
  done: number;
  rate: number;
  paused: boolean;
  busy: string;
  /** cards advanced per DiT call (1 = no batching) */
  batch: number;
  /** smooth-scroll mode: the feed only works while the page stands still */
  smooth: boolean;
  /** smooth-scroll mode and the page is being scrolled right now → feed work is on hold */
  holding: boolean;
}

interface Sampler { x: Float32Array; i: number; times: Float32Array; gOne: Float32Array; lOne: Float32Array; seed: number; mask?: Float32Array }
interface FeedJob extends Sampler { item: FeedItem; fails: number }
interface RefineJob extends Sampler { id: number; cancelled: boolean; stage: "sampling" | "decoding" }
type LKey = Key | "decb";
/** `job` = the refine job of a refine atom; `feedJobs` = the feed cards an atom works on (a batched atom advances several at once) */
interface Atom { name: string; kind: "feed" | "refine" | "compile" | "core"; run: () => Promise<void>; job?: RefineJob; feedJobs?: FeedJob[]; key?: Key }

const NUMERIC_FAIL = /NaN\/Inf|output is constant/;
const frame = () => new Promise<void>((r) => { const t = setTimeout(r, 40); requestAnimationFrame(() => { clearTimeout(t); r(); }); });
const tick = () => new Promise<void>((r) => setTimeout(r, 0));
const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));
/** how often the engine runs a whole download again (each attempt resumes from the bytes already received) */
const DL_ATTEMPTS = 4;
/** the weights could not be fetched – says nothing about WebGPU, so it must never trigger the GPU → Wasm fallback */
class DownloadError extends Error {
  constructor(file: string, cause: unknown) { super(`${file}: ${errMsg(cause)}`); this.name = "DownloadError"; }
}

export class FeedEngine {
  private loaded: Partial<Record<LKey, Loaded>> = {};
  private bytes: Partial<Record<Key, Uint8Array>> = {};
  private dl: Partial<Record<Key, Promise<Uint8Array>>> = {};
  private jobs = new Map<number, FeedJob>();
  private refineJob: RefineJob | null = null;
  private wanted: number[] = [];
  private inViewPending = 1;
  private initP: Promise<void> | null = null;
  private running: Promise<void> = Promise.resolve();
  private looping = false;
  private waiter: (() => void) | null = null;
  private disposed = false;
  private paused = false;
  private subs = new Set<() => void>();
  private emitTimer: ReturnType<typeof setTimeout> | null = null;
  private doneTimes: number[] = [];
  private zeroMask: Float32Array;
  /** I/O spec of the feed students (the mask-refine ones have bigger one-hot tables than the original ones) */
  private io: DitIo;
  /** the generation model (Aspen / Vinca) this engine was built for – it never changes; a model switch builds a new engine */
  readonly model: Variant;
  /** sampling steps of the feed preview / of the refine run (Aspen / Vinca 4 / 8, Anime Aspen 6 / 12) */
  private readonly FEED_STEPS: number;
  private readonly HQ_STEPS: number;
  private backend: Backend = "wasm";
  /** static batch size of the compiled feed DiT (cards per GPU call) */
  private B = 1;
  /** smooth-scroll mode: feed work (and the background compile of the 8-step model) waits for the page to stand still */
  private smooth = false;
  private offIdle: () => void = () => {};
  private st: EngineStatus;
  status: EngineStatus;
  log: (m: string) => void = () => {};
  /** called when fp16 produced NaN / constant output on the GPU and the feed fell back to fp32 */
  onFp16Fail: () => void = () => {};

  constructor(
    private pipe: Pipeline,
    private manifest: Manifest,
    private vocab: Vocab,
    private store: FeedStore,
    private choice: BackendChoice,
    hqKind: HqKind,
    /** `refine` = mask-refine students told there is no silhouette;  `mask` = guided by each card's pose silhouette */
    readonly flavor: FeedFlavor = "mask",
    /** `batch` > 1 runs the `-b<N>` student: N cards advance per GPU call (falls back to 1 when the release has no such file) */
    opts: { batch?: number; model?: Variant } = {},
  ) {
    this.model = opts.model ?? currentModel();
    this.FEED_STEPS = feedSteps(this.model); this.HQ_STEPS = hqSteps(this.model);
    this.io = ditIo(manifest, feedVariantKey(flavor, this.model));
    const wantB = Math.max(1, Math.floor(opts.batch ?? 1));
    this.B = wantB > 1 && manifest.files[batchName(feedFile(flavor, this.model), wantB)] ? wantB : 1;
    const [, MH, MW] = this.io.pose_mask_nhwc;
    this.zeroMask = new Float32Array(MH * MW);
    const m = (): ModelInfo => ({ state: "idle", loaded: 0, total: 0 });
    if (hqKind === "cfg8" && !manifest.files[hqFile(flavor, "cfg8", this.model)]) hqKind = "cfg4";
    this.st = { phase: "idle", backend: null, precision: pipe.precision, hqKind, models: { fast: m(), dec: m(), hq: m() }, done: 0, rate: 0, paused: false, busy: "", batch: this.B, smooth: false, holding: false };
    this.status = this.st;
    document.addEventListener("visibilitychange", this.onVis);
    store.onReplace = (id) => { this.jobs.delete(id); };
    this.offIdle = onScrollIdle(() => { if (this.smooth) this.wake(); });
  }

  // ------------------------------------------------------------------ observable status
  subscribe = (cb: () => void) => { this.subs.add(cb); return () => { this.subs.delete(cb); }; };
  getStatus = () => this.status;
  private emit(now = false) {
    const fire = () => {
      this.emitTimer = null;
      this.status = { ...this.st, models: { fast: { ...this.st.models.fast }, dec: { ...this.st.models.dec }, hq: { ...this.st.models.hq } } };
      this.subs.forEach((f) => f());
    };
    if (now) { if (this.emitTimer) clearTimeout(this.emitTimer); fire(); }
    else if (!this.emitTimer) this.emitTimer = setTimeout(fire, 150);
  }
  private setModel(k: Key, p: Partial<ModelInfo>, now = false) { Object.assign(this.st.models[k], p); this.emit(now); }
  private say(m: string) { this.log(m); }

  // ------------------------------------------------------------------ public control
  get hqKind() { return this.st.hqKind; }
  get ready() { return this.st.phase === "ready"; }
  get backendName(): Backend | null { return this.st.backend; }

  init(): Promise<void> {
    return (this.initP ??= this._init().catch((e) => {
      this.initP = null;
      this.st.phase = "error"; this.st.err = errMsg(e); this.emit(true);
      throw e;
    }));
  }

  setWanted(ids: number[], inViewPending: number) {
    this.wanted = ids;
    this.inViewPending = inViewPending;
    this.wake();
  }

  setStore(store: FeedStore) {
    this.store = store;
    store.onReplace = (id) => { this.jobs.delete(id); };
    this.jobs.clear();
    this.wanted = [];
    if (this.refineJob) { this.refineJob.cancelled = true; this.refineJob = null; }
    this.wake();
  }

  /**
   * Low-power smooth-scroll mode.  While the page is being scrolled the engine starts no new feed atom (the one in flight
   * finishes – atoms are a single DiT step / decode); as soon as scrolling has stopped it runs flat out, without the
   * one-frame breather it normally leaves between atoms.  The viewer's 8-step refine is not held back (the feed is not moving then).
   */
  setSmooth(on: boolean) {
    if (on === this.smooth) return;
    this.smooth = on; this.st.smooth = on;
    if (!on) this.st.holding = false;
    this.emit(true);
    this.wake();
  }

  pause(p: boolean) { this.paused = p; this.st.paused = p; this.emit(true); if (!p) this.wake(); }

  /**
   * Free every GPU model (the engine can be `init()`-ed again straight away).  The old models are only deleted once the
   * atom that may still be running on them has finished.
   */
  release() {
    this.initP = null;
    this.st.phase = "idle";
    const old = this.loaded, hqAlias = this.st.hqKind === "cfg4";
    this.loaded = {}; this.bytes = {}; this.dl = {};
    for (const k of Object.keys(this.st.models) as Key[]) this.setModel(k, { state: "idle", loaded: 0 });
    this.emit(true);
    void this.running.then(() => {
      for (const k of Object.keys(old) as Key[]) { if (k === "hq" && hqAlias) continue; try { old[k]!.model.delete(); } catch { /* gone */ } }
    });
  }

  dispose() {
    this.disposed = true;
    document.removeEventListener("visibilitychange", this.onVis);
    this.offIdle();
    this.release();
    this.wake();
  }

  setHqKind(kind: HqKind) {
    if (kind === this.st.hqKind || (kind === "cfg8" && !this.manifest.files[hqFile(this.flavor, "cfg8", this.model)])) return;
    if (this.st.hqKind === "cfg8") this.freeModel("hq");
    delete this.loaded.hq; delete this.bytes.hq; delete this.dl.hq;
    this.st.hqKind = kind;
    this.setModel("hq", { state: "idle", loaded: 0, total: 0, note: undefined }, true);
    if (this.ready) this.download("hq").catch(() => {});
  }

  /**
   * Viewer opened `id`: immediately start the 8-step re-generation (same seed).
   * Returns a cancel function (viewer closed / moved to another image).
   */
  refine(id: number): () => void {
    const it = this.store.items[id];
    if (!it) return () => {};
    if (it.hq) { this.store.update(id, { rstage: "done" }); return () => {}; }
    if (this.refineJob && this.refineJob.id === id && !this.refineJob.cancelled) { const j = this.refineJob; return () => this.cancelRefine(j); }
    if (this.refineJob) this.cancelRefine(this.refineJob);
    const job: RefineJob = {
      ...this.sampler(it, this.HQ_STEPS), id, cancelled: false, stage: "sampling",
    };
    this.refineJob = job;
    this.store.update(id, { rstage: "wait-model", rstep: 0, rmsg: undefined });
    // the HQ weights are only downloaded when needed – make sure that has started
    this.download("hq").catch(() => {});
    this.wake();
    return () => this.cancelRefine(job);
  }

  private cancelRefine(job: RefineJob) {
    if (job.cancelled) return;
    job.cancelled = true;
    if (this.refineJob === job) this.refineJob = null;
    const it = this.store.items[job.id];
    if (it && it.rstage !== "done") this.store.update(job.id, { rstage: "idle" });
  }

  // ------------------------------------------------------------------ models
  private fileOf(k: Key): string {
    return k === "fast" ? batchName(feedFile(this.flavor, this.model), this.B) : k === "dec" ? decoderFile(this.model) : hqFile(this.flavor, this.st.hqKind, this.model);
  }

  /** hq with cfg4 is the very same compiled model as `fast` (cfg4 supports 4 and 8 steps). */
  private hqLoaded(): Loaded | undefined { return this.st.hqKind === "cfg4" ? this.loaded.fast : this.loaded.hq; }

  private freeModel(k: LKey) {
    const l = this.loaded[k];
    if (!l) return;
    if (k === "hq" && this.st.hqKind === "cfg4") return;
    try { l.model.delete(); } catch { /* already gone */ }
  }

  private download(k: Key): Promise<Uint8Array> {
    // already compiled (or aliased to the compiled feed model) → nothing to fetch
    if (this.loaded[k] || (k === "hq" && this.st.hqKind === "cfg4" && this.loaded.fast)) return Promise.resolve(this.bytes[k] ?? new Uint8Array(0));
    if (k === "hq" && this.st.hqKind === "cfg4") return this.download("fast");
    return (this.dl[k] ??= (async () => {
      const file = this.fileOf(k);
      const meta = this.manifest.files[file];
      if (!meta) throw new Error(`${file} is not in the release manifest`);
      // Start the bar where the last attempt stopped (the downloader keeps every received byte), never at 0.
      const prev = this.st.models[k];
      const kept = Math.max(partialBytes(meta.sha256), prev.total === meta.bytes && prev.state !== "idle" ? prev.loaded : 0);
      this.setModel(k, { state: "downloading", loaded: Math.min(kept, meta.bytes), total: meta.bytes, note: undefined });
      let b: Uint8Array | undefined;
      for (let attempt = 1; !b; attempt++) {
        try {
          b = await loadWeights(file, meta, ({ loaded, total, phase, note }) => this.setModel(k, { loaded: phase === "cache" && loaded === 0 ? this.st.models[k].loaded : loaded, total, note }));
        } catch (e) {
          // A failed download is retried here – resuming from the bytes already received – instead of bubbling up to code that
          // would treat it as a GPU problem and start everything over.
          if (attempt >= DL_ATTEMPTS || this.disposed) throw new DownloadError(file, e);
          this.setModel(k, { note: `${errMsg(e)} – retrying (${attempt}/${DL_ATTEMPTS - 1}), ${Math.round((partialBytes(meta.sha256) / meta.bytes) * 100)} % kept` }, true);
          await new Promise((r) => setTimeout(r, Math.min(2000 * attempt, 8000)));
        }
      }
      this.bytes[k] = b;
      if (!this.loaded[k]) this.setModel(k, { state: "downloaded", loaded: meta.bytes }, true);
      this.wake();
      return b;
    })().catch((e) => {
      delete this.dl[k];
      this.setModel(k, { state: "error", note: errMsg(e) }, true);
      throw e;
    }));
  }

  private async compileModel(k: Key): Promise<Loaded> {
    if (k === "hq" && this.st.hqKind === "cfg4") return this.compileModel("fast");
    const have = this.loaded[k];
    if (have) return have;
    const file = this.fileOf(k);
    const bytes = this.bytes[k] ?? (await this.download(k));
    this.setModel(k, { state: "compiling" }, true);
    this.pipe.precision = this.st.precision;
    const l = await this.pipe.compile(bytes, this.backend, file, k === "fast" ? this.B : 1);
    this.loaded[k] = l;
    delete this.bytes[k]; delete this.dl[k]; // weights stay in Cache Storage; do not keep 243 MB on the JS heap
    this.setModel(k, { state: "ready", full: l.full, backend: l.backend, note: undefined }, true);
    return l;
  }

  private async compileCore() {
    await this.compileModel("dec");
    await this.compileModel("fast");
    if (this.B > 1) await this.compileDecBatch();
  }

  /** The batched TAEF2 decoder (a few MB) – optional: without it, decoding is simply one card at a time. */
  private async compileDecBatch() {
    const file = batchName(decoderFile(this.model), this.B), meta = this.manifest.files[file];
    if (this.loaded.decb || !meta) return;
    try {
      const bytes = await loadWeights(file, meta, () => {});
      this.pipe.precision = this.st.precision;
      this.loaded.decb = await this.pipe.compile(bytes, this.backend, file, this.B);
    } catch (e) { this.say(`${file}: ${errMsg(e)} → decoding one card at a time`); }
  }

  private async _init() {
    this.st.phase = "loading"; this.st.err = undefined; this.emit(true);
    if (!this.manifest.files[feedFile(this.flavor, this.model)]) throw new Error(`The release has no ${feedFile(this.flavor, this.model)} (preview student) – feed mode needs it.`);
    if (!this.manifest.files[decoderFile(this.model)]) throw new Error(`The release has no ${decoderFile(this.model)} (TAEF2) – feed mode needs it.`);
    await ensureRuntime();
    const g = await webgpuUsable();
    this.backend = this.choice === "wasm" ? "wasm" : this.choice === "webgpu" ? "webgpu" : g.ok ? "webgpu" : "wasm";
    await this.pipe.settlePrecision(this.backend);
    this.st.precision = this.pipe.precision;
    this.st.backend = this.backend; this.emit(true);
    void this.download("dec").catch(() => {});
    void this.download("fast").catch(() => {});
    try {
      await this.compileCore();
    } catch (e) {
      // not a GPU problem: the weights could not be downloaded – a Wasm retry would only download them all over again
      if (this.backend !== "webgpu" || e instanceof DownloadError) throw e;
      this.say(`WebGPU failed for the feed models (${errMsg(e)}) → falling back to Wasm`);
      for (const k of ["dec", "fast", "decb"] as LKey[]) { this.freeModel(k); delete this.loaded[k]; delete (this.dl as any)[k]; delete (this.bytes as any)[k]; }
      this.backend = "wasm"; this.st.backend = "wasm"; this.emit(true);
      await this.compileCore();
    }
    this.st.phase = "ready"; this.emit(true);
    // in the background: the 8-step weights – download only, no GPU work yet
    void this.download("hq").catch(() => {});
    if (!this.looping) void this.loop();
    this.wake();
  }

  // ------------------------------------------------------------------ scheduler
  private onVis = () => { if (!document.hidden) this.wake(); };
  private wake() { const w = this.waiter; this.waiter = null; w?.(); }
  private sleep() { return new Promise<void>((r) => { this.waiter = r; }); }

  private async loop() {
    this.looping = true;
    try {
      while (!this.disposed) {
        if (this.st.phase !== "ready" || this.paused || document.hidden) { if (this.st.busy) { this.st.busy = ""; this.emit(); } await this.sleep(); continue; }
        const atom = this.pick();
        if (!atom) { if (this.st.busy) { this.st.busy = ""; this.emit(); } await this.sleep(); continue; }
        this.st.busy = atom.name; this.emit();
        this.running = (async () => { try { await atom.run(); } catch (e) { await this.onError(e, atom); } })();
        await this.running;
        // smooth mode: the page stands still whenever we get here – no need to leave the compositor a frame
        await (atom.kind === "feed" && !this.smooth ? frame() : tick());
      }
    } finally { this.looping = false; }
  }

  private pick(): Atom | null {
    // 0. models lost (precision fallback) → bring the core back first
    if (!this.loaded.fast || !this.loaded.dec) return { name: "loading models", kind: "core", run: async () => { await this.compileCore(); } };

    // 1. the viewer's refine job
    const rj = this.refineJob;
    if (rj && rj.cancelled) this.refineJob = null;
    else if (rj) { const a = this.refineAtom(rj); if (a) return a; }

    // smooth-scroll mode: nothing else (feed cards, background compile) starts while the user is scrolling
    const hold = this.smooth && isScrolling();
    if (hold !== this.st.holding) { this.st.holding = hold; this.emit(); }
    if (hold) return null;

    // 2. background compile of the 8-step model (never while a refine job still has runnable work – handled above)
    if (this.st.hqKind === "cfg8" && !this.loaded.hq && this.bytes.hq && this.inViewPending === 0)
      return { name: "compiling 8-step model", kind: "compile", key: "hq", run: async () => { await this.compileModel("hq"); } };

    // 3. feed images, nearest first.  A batched model advances up to B cards per call (each at its own step), or decodes B at once.
    const feed = this.feedJobs(this.B, true);
    if (feed.phase === "decode") return this.feedDecodeAtom(feed.jobs);
    if (feed.jobs.length) return this.feedStepAtom(feed.jobs);
    return null;
  }

  private jobFor(it: FeedItem): FeedJob {
    let job = this.jobs.get(it.id);
    if (!job) { job = { ...this.sampler(it, this.FEED_STEPS), item: it, fails: 0 }; this.jobs.set(it.id, job); }
    return job;
  }

  /**
   * The unfinished cards nearest to the viewport.  `phase` is what the *nearest* one needs: sampling cards are collected up to `n`;
   * for decoding, `n` cards are decoded together when the batched decoder exists and enough cards are waiting (otherwise one).
   */
  private feedJobs(n: number, allowDecode: boolean): { phase: "sample" | "decode"; jobs: FeedJob[] } {
    const sample: FeedJob[] = [], decode: FeedJob[] = [];
    let first: "sample" | "decode" | null = null;
    for (const id of this.wanted) {
      const it = this.store.items[id];
      if (!it || it.state === "ready" || it.state === "error") continue;
      const job = this.jobFor(it);
      const dec = job.i >= this.FEED_STEPS;
      first ??= dec ? "decode" : "sample";
      if (dec) { if (allowDecode && first === "decode") decode.push(job); }
      else if (first === "sample" && sample.length < n) sample.push(job);
      if ((first === "sample" && sample.length >= n) || (first === "decode" && decode.length >= n)) break;
    }
    if (first === "decode") {
      const b = this.loaded.decb ? this.loaded.decb.batch : 1;
      return { phase: "decode", jobs: decode.length >= b && b > 1 ? decode.slice(0, b) : decode.slice(0, 1) };
    }
    return { phase: "sample", jobs: sample };
  }

  private sampler(it: FeedItem, steps: number): Sampler {
    const io = this.io;
    const [, H, W, C] = io.latent_nhwc;
    return {
      mask: this.flavor === "mask" ? it.mask : undefined,
      x: gaussianNoise(H * W * C, it.seed), i: 0, seed: it.seed,
      times: flowSchedule(steps, io.sampling.shift),
      gOne: onehot(this.vocab, "global", it.labels.global, io.global_onehot[2]),
      lOne: onehot(this.vocab, "local", it.labels.local, io.local_onehot[2]),
    };
  }

  /**
   * One DiT call for `ss.length` samples (≤ the model's static batch; the rest of the batch is padded with a copy of the first
   * sample whose output is dropped).  Every slot carries its own t / dt / attributes / mask, so cards at different steps share a call.
   */
  private async ditBatch(l: Loaded, ss: Sampler[], what: string) {
    const io = this.io, B = l.batch, n = ss.length;
    const [, H, W, C] = io.latent_nhwc;
    const [, MH, MW] = io.pose_mask_nhwc;
    const per = H * W * C, gl = io.global_onehot[1] * io.global_onehot[2], ll = io.local_onehot[1] * io.local_onehot[2];
    const x = new Float32Array(B * per), tf = new Float32Array(B * 256), sf = new Float32Array(B * 256);
    const g = new Float32Array(B * gl), lo = new Float32Array(B * ll), pm = new Float32Array(B * MH * MW), pp = new Float32Array(B);
    const dts: number[] = [];
    for (let b = 0; b < B; b++) {
      const s = ss[b] ?? ss[0];
      const t = s.times[s.i], dt = Math.fround(s.times[s.i] - s.times[s.i + 1]);
      dts.push(dt);
      x.set(s.x, b * per); tf.set(timeFeatures(t), b * 256); sf.set(timeFeatures(dt), b * 256);
      g.set(s.gOne, b * gl); lo.set(s.lOne, b * ll); pm.set(s.mask ?? this.zeroMask, b * MH * MW); pp[b] = s.mask ? 1 : 0;
    }
    const v = await this.pipe.run(l, {
      x: [x, [B, H, W, C]],
      time_feat: [tf, [B, 256]],
      step_feat: [sf, [B, 256]],
      global_onehot: [g, [B, ...io.global_onehot.slice(1)]],
      local_onehot: [lo, [B, ...io.local_onehot.slice(1)]],
      pose_mask: [pm, [B, MH, MW, 1]],
      pose_present: [pp, [B]],
    });
    if (l.backend === "webgpu") assertAlive(v, `${what} step ${ss[0].i + 1}`, l.precision);
    for (let k = 0; k < n * per; k++) {
      if (!Number.isFinite(v[k])) throw new Error(`${what} step ${ss[Math.floor(k / per)].i + 1}: DiT produced NaN/Inf (${l.backend}, ${l.precision}${B > 1 ? `, batch ${B}` : ""})`);
    }
    for (let b = 0; b < n; b++) {
      const s = ss[b], dt = dts[b], o = b * per;
      for (let k = 0; k < per; k++) s.x[k] -= dt * v[o + k];
      s.i++;
    }
  }

  private async decode(x: Float32Array): Promise<{ img: Float32Array; w: number; h: number }> {
    const dec = this.loaded.dec!;
    const [, H, W, C] = this.io.latent_nhwc;
    const img = await this.pipe.run(dec, { latent: [x, [1, H, W, C]] });
    if (dec.backend === "webgpu") assertAlive(img, "TAEF2 decoder", dec.precision);
    for (let i = 0; i < img.length; i++) if (!Number.isFinite(img[i])) throw new Error(`TAEF2 decoder: NaN/Inf (${dec.backend}, ${dec.precision})`);
    const s = Math.round(Math.sqrt(img.length / 3 / (H * W)));
    return { img, w: W * s, h: H * s };
  }

  /** Decode several latents: one call of the batched decoder when `xs.length` matches it, otherwise one call each. */
  private async decodeMany(xs: Float32Array[]): Promise<{ img: Float32Array; w: number; h: number }[]> {
    const decb = this.loaded.decb;
    if (!decb || xs.length !== decb.batch || xs.length < 2) { const out = []; for (const x of xs) out.push(await this.decode(x)); return out; }
    const [, H, W, C] = this.io.latent_nhwc, per = H * W * C;
    const cat = new Float32Array(xs.length * per);
    xs.forEach((x, i) => cat.set(x, i * per));
    const img = await this.pipe.run(decb, { latent: [cat, [xs.length, H, W, C]] });
    if (decb.backend === "webgpu") assertAlive(img, "TAEF2 decoder (batched)", decb.precision);
    for (let i = 0; i < img.length; i++) if (!Number.isFinite(img[i])) throw new Error(`TAEF2 decoder: NaN/Inf (${decb.backend}, ${decb.precision}, batch ${xs.length})`);
    const n = img.length / xs.length, s = Math.round(Math.sqrt(n / 3 / (H * W)));
    return xs.map((_, i) => ({ img: img.subarray(i * n, (i + 1) * n), w: W * s, h: H * s }));
  }

  // ------------------------------------------------------------------ feed atoms
  private feedBegin(job: FeedJob, store: FeedStore) { if (job.i === 0) store.update(job.item.id, { state: "sampling", step: 0 }); }
  private feedAfterStep(job: FeedJob, store: FeedStore) {
    store.update(job.item.id, { step: job.i, ...(job.i >= this.FEED_STEPS ? { state: "decoding" as const } : {}) });
  }

  private feedStepAtom(jobs: FeedJob[]): Atom {
    const store = this.store; // an atom that outlives a shuffle must not write into the new batch (ids are reused)
    const ids = jobs.map((j) => `#${j.item.id}`).join(" ");
    return {
      name: `feed ${ids} step ${jobs.map((j) => j.i + 1).join(",")} of ${this.FEED_STEPS}${this.B > 1 ? ` (batch ${this.B})` : ""}`, kind: "feed", feedJobs: jobs,
      run: async () => {
        for (const j of jobs) this.feedBegin(j, store);
        await this.ditBatch(this.loaded.fast!, jobs, "feed");
        if (this.store !== store) return;
        for (const j of jobs) this.feedAfterStep(j, store);
      },
    };
  }

  private feedDecodeAtom(jobs: FeedJob[]): Atom {
    const store = this.store;
    return {
      name: `feed ${jobs.map((j) => `#${j.item.id}`).join(" ")} decode`, kind: "feed", feedJobs: jobs,
      run: async () => {
        const outs = await this.decodeMany(jobs.map((j) => j.x));
        const blobs = await Promise.all(outs.map(({ img, w, h }) => imageDataToBlob(unitToImageData(toUnit(img), w, h), "image/jpeg", 0.9)));
        if (this.store !== store) return; // the batch was replaced while this was running
        jobs.forEach((job, i) => {
          this.jobs.delete(job.item.id);
          store.update(job.item.id, { state: "ready", fast: URL.createObjectURL(blobs[i]), readyAt: performance.now() });
          this.st.done++;
          this.doneTimes.push(performance.now()); if (this.doneTimes.length > 10) this.doneTimes.shift();
        });
        if (this.doneTimes.length >= 2) this.st.rate = ((this.doneTimes.length - 1) * 1000) / (this.doneTimes[this.doneTimes.length - 1] - this.doneTimes[0]);
        this.emit();
      },
    };
  }

  // ------------------------------------------------------------------ refine atoms
  private refineAtom(job: RefineJob): Atom | null {
    const id = job.id;
    const store = this.store;
    if (job.stage === "sampling") {
      const hq = this.hqLoaded();
      if (!hq) {
        this.store.update(id, { rstage: "wait-model", rmsg: this.st.models.hq.state === "downloading" ? "downloading 8-step weights…" : "preparing 8-step model…" });
        if (this.bytes.hq || (this.st.hqKind === "cfg4" && this.bytes.fast))
          return { name: "compiling 8-step model", kind: "compile", key: "hq", run: async () => { await this.compileModel("hq"); } };
        void this.download("hq").catch(() => {});
        return null; // still downloading – let the feed use the GPU meanwhile
      }
      // the 8-step model is the feed model itself (cfg4 × 8): spare slots of a batched call go to the nearest feed cards
      const fill = hq.batch > 1 ? this.feedJobs(hq.batch - 1, false).jobs : [];
      return {
        name: `refine #${id} step ${job.i + 1}/${this.HQ_STEPS}${fill.length ? ` + ${fill.length} feed` : ""}`, kind: "refine", job, feedJobs: fill,
        run: async () => {
          for (const j of fill) this.feedBegin(j, store);
          await this.ditBatch(hq, [job, ...fill], "8-step");
          if (this.store === store) for (const j of fill) this.feedAfterStep(j, store);
          if (job.cancelled || this.store !== store) return;
          store.update(id, { rstage: "sampling", rstep: job.i, rmsg: undefined });
          if (job.i >= this.HQ_STEPS) job.stage = "decoding";
        },
      };
    }
    // decode → the 8-step image is final (lossless PNG: the file the user saves)
    return {
      name: `refine #${id} decode`, kind: "refine", job,
      run: async () => {
        if (job.cancelled || this.store !== store) return;
        store.update(id, { rstage: "decoding" });
        const { img, w, h } = await this.decode(job.x);
        const blob = await imageDataToBlob(unitToImageData(toUnit(img), w, h), "image/png");
        if (job.cancelled || this.store !== store) return;
        store.update(id, { hq: URL.createObjectURL(blob), hqBlob: blob, rw: w, rh: h, rstage: "done", rmsg: undefined });
        if (this.refineJob === job) this.refineJob = null;
      },
    };
  }

  // ------------------------------------------------------------------ errors
  private async onError(e: unknown, atom: Atom) {
    const msg = errMsg(e);
    this.say(`ERROR in "${atom.name}": ${msg}`);
    console.error("[legit] atom failed", atom.name, e);

    // fp16 produced garbage on the GPU → everything again in fp32 (restart in-flight samplers: their latents may be poisoned)
    if (NUMERIC_FAIL.test(msg) && this.st.precision === "fp16" && this.backend === "webgpu") {
      this.say("fp16 produced NaN/constant output → switching the whole feed to fp32");
      this.onFp16Fail();
      this.st.precision = "fp32"; this.pipe.precision = "fp32";
      for (const k of Object.keys(this.loaded) as LKey[]) { this.freeModel(k); }
      this.loaded = {}; this.dl = {}; this.bytes = {};
      for (const k of Object.keys(this.st.models) as Key[]) this.setModel(k, { state: "idle", loaded: 0 });
      const reset = (s: Sampler, steps: number, it: FeedItem) => { Object.assign(s, this.sampler(it, steps)); };
      for (const j of this.jobs.values()) { reset(j, this.FEED_STEPS, j.item); this.store.update(j.item.id, { state: "queued", step: 0 }); }
      if (this.refineJob) { const it = this.store.items[this.refineJob.id]; reset(this.refineJob, this.HQ_STEPS, it); this.refineJob.stage = "sampling"; this.store.update(it.id, { hq: undefined, hqBlob: undefined, rstage: "wait-model" }); }
      this.emit(true);
      void this.download("hq").catch(() => {});
      return;
    }

    for (const fj of atom.feedJobs ?? []) {
      if (++fj.fails >= 2) { this.jobs.delete(fj.item.id); this.store.update(fj.item.id, { state: "error", err: msg }); }
      else Object.assign(fj, this.sampler(fj.item, this.FEED_STEPS)), this.store.update(fj.item.id, { state: "queued", step: 0 });
    }
    if (atom.kind === "feed") return;
    const j = atom.job;
    if (atom.kind === "refine" && j) {
      const rj = j as RefineJob;
      this.store.update(rj.id, { rstage: "error", rmsg: msg });
      if (this.refineJob === rj) this.refineJob = null;
      return;
    }
    if (atom.kind === "compile" && atom.key) {
      const k = atom.key;
      this.setModel(k, { state: "error", note: msg }, true);
      if (k === "hq" && this.st.hqKind === "cfg8") { this.say("8-step cfg8 model failed → using cfg4 for 8 steps"); this.setHqKind("cfg4"); return; }
    }
    if (atom.kind === "core") {
      this.st.phase = "error"; this.st.err = msg; this.emit(true);
    }
  }
}
