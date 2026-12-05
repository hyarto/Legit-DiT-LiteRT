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
import { ditIo, loadWeights, type DitIo, type Manifest } from "./assets";
import { onehot, type Vocab } from "./attributes";
import { DECODER_FILES, FEED_STEPS, HQ_STEPS, feedFile, feedVariantKey, hqFile, type FeedFlavor, type HqKind } from "./config";
import type { FeedItem, FeedStore } from "./feed";
import { imageDataToBlob, toUnit, unitToImageData } from "./image";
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
}

interface Sampler { x: Float32Array; i: number; times: Float32Array; gOne: Float32Array; lOne: Float32Array; seed: number; mask?: Float32Array }
interface FeedJob extends Sampler { item: FeedItem; fails: number }
interface RefineJob extends Sampler { id: number; cancelled: boolean; stage: "sampling" | "decoding" }
interface Atom { name: string; kind: "feed" | "refine" | "compile" | "core"; run: () => Promise<void>; job?: FeedJob | RefineJob; key?: Key }

const NUMERIC_FAIL = /NaN\/Inf|output is constant/;
const frame = () => new Promise<void>((r) => { const t = setTimeout(r, 40); requestAnimationFrame(() => { clearTimeout(t); r(); }); });
const tick = () => new Promise<void>((r) => setTimeout(r, 0));
const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));

export class FeedEngine {
  private loaded: Partial<Record<Key, Loaded>> = {};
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
  private backend: Backend = "wasm";
  private st: EngineStatus;
  status: EngineStatus;
  log: (m: string) => void = () => {};

  constructor(
    private pipe: Pipeline,
    private manifest: Manifest,
    private vocab: Vocab,
    private store: FeedStore,
    private choice: BackendChoice,
    hqKind: HqKind,
    /** `plain` = original students, no mask;  `mask` = Feather Mix V2 students guided by each card's pose silhouette */
    readonly flavor: FeedFlavor = "plain",
  ) {
    this.io = ditIo(manifest, feedVariantKey(flavor));
    const [, MH, MW] = this.io.pose_mask_nhwc;
    this.zeroMask = new Float32Array(MH * MW);
    const m = (): ModelInfo => ({ state: "idle", loaded: 0, total: 0 });
    if (hqKind === "cfg8" && !manifest.files[hqFile(flavor, "cfg8")]) hqKind = "cfg4";
    this.st = { phase: "idle", backend: null, precision: pipe.precision, hqKind, models: { fast: m(), dec: m(), hq: m() }, done: 0, rate: 0, paused: false, busy: "" };
    this.status = this.st;
    document.addEventListener("visibilitychange", this.onVis);
    store.onReplace = (id) => { this.jobs.delete(id); };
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
    this.release();
    this.wake();
  }

  setHqKind(kind: HqKind) {
    if (kind === this.st.hqKind || (kind === "cfg8" && !this.manifest.files[hqFile(this.flavor, "cfg8")])) return;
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
      ...this.sampler(it, HQ_STEPS), id, cancelled: false, stage: "sampling",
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
    return k === "fast" ? feedFile(this.flavor) : k === "dec" ? DECODER_FILES.taef2 : hqFile(this.flavor, this.st.hqKind);
  }

  /** hq with cfg4 is the very same compiled model as `fast` (cfg4 supports 4 and 8 steps). */
  private hqLoaded(): Loaded | undefined { return this.st.hqKind === "cfg4" ? this.loaded.fast : this.loaded.hq; }

  private freeModel(k: Key) {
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
      this.setModel(k, { state: "downloading", loaded: 0, total: meta.bytes, note: undefined });
      const b = await loadWeights(file, meta, ({ loaded, total, phase }) => this.setModel(k, { loaded: phase === "cache" && loaded === 0 ? 0 : loaded, total }));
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
    const l = await this.pipe.compile(bytes, this.backend, file);
    this.loaded[k] = l;
    delete this.bytes[k]; delete this.dl[k]; // weights stay in Cache Storage; do not keep 243 MB on the JS heap
    this.setModel(k, { state: "ready", full: l.full, backend: l.backend, note: undefined }, true);
    return l;
  }

  private async compileCore() {
    await this.compileModel("dec");
    await this.compileModel("fast");
  }

  private async _init() {
    this.st.phase = "loading"; this.st.err = undefined; this.emit(true);
    if (!this.manifest.files[feedFile(this.flavor)]) throw new Error(`The release has no ${feedFile(this.flavor)} (4-step student) – feed mode needs it.`);
    if (!this.manifest.files[DECODER_FILES.taef2]) throw new Error(`The release has no ${DECODER_FILES.taef2} (TAEF2) – feed mode needs it.`);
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
      if (this.backend !== "webgpu") throw e;
      this.say(`WebGPU failed for the feed models (${errMsg(e)}) → falling back to Wasm`);
      for (const k of ["dec", "fast"] as Key[]) { this.freeModel(k); delete this.loaded[k]; delete this.dl[k]; delete this.bytes[k]; }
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
        await (atom.kind === "feed" ? frame() : tick());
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

    // 2. background compile of the 8-step model (never while a refine job still has runnable work – handled above)
    if (this.st.hqKind === "cfg8" && !this.loaded.hq && this.bytes.hq && this.inViewPending === 0)
      return { name: "compiling 8-step model", kind: "compile", key: "hq", run: async () => { await this.compileModel("hq"); } };

    // 3. feed images, nearest first
    for (const id of this.wanted) {
      const it = this.store.items[id];
      if (!it || it.state === "ready" || it.state === "error") continue;
      let job = this.jobs.get(id);
      if (!job) { job = { ...this.sampler(it, FEED_STEPS), item: it, fails: 0 }; this.jobs.set(id, job); }
      return this.feedAtom(job);
    }
    return null;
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

  private async ditStep(l: Loaded, s: Sampler, what: string) {
    const io = this.io;
    const [, H, W, C] = io.latent_nhwc;
    const [, MH, MW] = io.pose_mask_nhwc;
    const t = s.times[s.i], dt = Math.fround(s.times[s.i] - s.times[s.i + 1]);
    const v = await this.pipe.run(l, {
      x: [s.x, [1, H, W, C]],
      time_feat: [timeFeatures(t), [1, 256]],
      step_feat: [timeFeatures(dt), [1, 256]],
      global_onehot: [s.gOne, io.global_onehot],
      local_onehot: [s.lOne, io.local_onehot],
      pose_mask: [s.mask ?? this.zeroMask, [1, MH, MW, 1]],
      pose_present: [new Float32Array([s.mask ? 1 : 0]), [1]],
    });
    if (l.backend === "webgpu") assertAlive(v, `${what} step ${s.i + 1}`, l.precision);
    for (let k = 0; k < s.x.length; k++) {
      if (!Number.isFinite(v[k])) throw new Error(`${what} step ${s.i + 1}: DiT produced NaN/Inf (${l.backend}, ${l.precision})`);
      s.x[k] -= dt * v[k];
    }
    s.i++;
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

  // ------------------------------------------------------------------ feed atoms
  private feedAtom(job: FeedJob): Atom {
    const id = job.item.id;
    const store = this.store; // an atom that outlives a shuffle must not write into the new batch (ids are reused)
    if (job.i < FEED_STEPS) {
      return {
        name: `feed #${id} step ${job.i + 1}/${FEED_STEPS}`, kind: "feed", job,
        run: async () => {
          if (job.i === 0) store.update(id, { state: "sampling", step: 0 });
          await this.ditStep(this.loaded.fast!, job, "feed");
          if (this.store !== store) return;
          store.update(id, { step: job.i, ...(job.i >= FEED_STEPS ? { state: "decoding" as const } : {}) });
        },
      };
    }
    return {
      name: `feed #${id} decode`, kind: "feed", job,
      run: async () => {
        const { img, w, h } = await this.decode(job.x);
        const blob = await imageDataToBlob(unitToImageData(toUnit(img), w, h), "image/jpeg", 0.9);
        if (this.store !== store) return; // the batch was replaced while this was running
        this.jobs.delete(id);
        store.update(id, { state: "ready", fast: URL.createObjectURL(blob), readyAt: performance.now() });
        this.st.done++;
        this.doneTimes.push(performance.now()); if (this.doneTimes.length > 10) this.doneTimes.shift();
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
      return {
        name: `refine #${id} step ${job.i + 1}/${HQ_STEPS}`, kind: "refine", job,
        run: async () => {
          await this.ditStep(hq, job, "8-step");
          if (job.cancelled || this.store !== store) return;
          store.update(id, { rstage: "sampling", rstep: job.i, rmsg: undefined });
          if (job.i >= HQ_STEPS) job.stage = "decoding";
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
      this.st.precision = "fp32"; this.pipe.precision = "fp32";
      for (const k of Object.keys(this.loaded) as Key[]) { this.freeModel(k); }
      this.loaded = {}; this.dl = {}; this.bytes = {};
      for (const k of Object.keys(this.st.models) as Key[]) this.setModel(k, { state: "idle", loaded: 0 });
      const reset = (s: Sampler, steps: number, it: FeedItem) => { Object.assign(s, this.sampler(it, steps)); };
      for (const j of this.jobs.values()) { reset(j, FEED_STEPS, j.item); this.store.update(j.item.id, { state: "queued", step: 0 }); }
      if (this.refineJob) { const it = this.store.items[this.refineJob.id]; reset(this.refineJob, HQ_STEPS, it); this.refineJob.stage = "sampling"; this.store.update(it.id, { hq: undefined, hqBlob: undefined, rstage: "wait-model" }); }
      this.emit(true);
      void this.download("hq").catch(() => {});
      return;
    }

    const j = atom.job;
    if (atom.kind === "feed" && j) {
      const fj = j as FeedJob;
      if (++fj.fails >= 2) { this.jobs.delete(fj.item.id); this.store.update(fj.item.id, { state: "error", err: msg }); }
      else Object.assign(fj, this.sampler(fj.item, FEED_STEPS)), this.store.update(fj.item.id, { state: "queued", step: 0 });
      return;
    }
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
