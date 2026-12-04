/**
 * Endless-feed engine.
 *
 *  - feed previews : 4-step distilled student (cfg4) + TAEF2 tiny decoder, pre-generated in the background
 *  - on open       : 8-step image (cfg8 student, or cfg4 run for 8 steps) from the *same* seed → TAEF2 → Real-ESRGAN ×4
 *
 * Everything that touches the GPU is split into small "atoms" (one DiT step, one decode, one SR tile, one
 * compile) that run strictly one after another in a single loop.  After every atom the loop re-evaluates what is
 * most important, so a refine job started from the viewer pre-empts the background feed at step granularity
 * without losing any already-computed step of the feed image that was in flight.
 */
import { loadWeights, type Manifest } from "./assets";
import { onehot, type Vocab } from "./attributes";
import { DECODER_FILES, FEED_DIT_FILE, FEED_STEPS, HQ_FILES, HQ_STEPS, SR_FILE, SR_TILE, type HqKind } from "./config";
import type { FeedItem, FeedStore } from "./feed";
import { Pipeline, assertAlive, ensureRuntime, flowSchedule, gaussianNoise, timeFeatures, webgpuUsable, type Backend, type BackendChoice, type Loaded } from "./pipeline";
import { SrCompositor, imageDataToBlob, toUnit, unitToImageData } from "./sr";

export type Key = "fast" | "dec" | "hq" | "sr";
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

interface Sampler { x: Float32Array; i: number; times: Float32Array; gOne: Float32Array; lOne: Float32Array; seed: number }
interface FeedJob extends Sampler { item: FeedItem; fails: number }
interface RefineJob extends Sampler {
  id: number; cancelled: boolean; stage: "sampling" | "decoding" | "sr";
  comp?: SrCompositor; ti: number; fails: number; srOnWasm?: boolean;
}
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
  private srFailed = false;
  private srWantWasm = false;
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
  ) {
    const [, MH, MW] = manifest.dit.pose_mask_nhwc;
    this.zeroMask = new Float32Array(MH * MW);
    const m = (): ModelInfo => ({ state: "idle", loaded: 0, total: 0 });
    if (hqKind === "cfg8" && !manifest.files[HQ_FILES.cfg8]) hqKind = "cfg4";
    this.st = { phase: "idle", backend: null, precision: pipe.precision, hqKind, models: { fast: m(), dec: m(), hq: m(), sr: m() }, done: 0, rate: 0, paused: false, busy: "" };
    this.status = this.st;
    document.addEventListener("visibilitychange", this.onVis);
  }

  // ------------------------------------------------------------------ observable status
  subscribe = (cb: () => void) => { this.subs.add(cb); return () => { this.subs.delete(cb); }; };
  getStatus = () => this.status;
  private emit(now = false) {
    const fire = () => {
      this.emitTimer = null;
      this.status = { ...this.st, models: { fast: { ...this.st.models.fast }, dec: { ...this.st.models.dec }, hq: { ...this.st.models.hq }, sr: { ...this.st.models.sr } } };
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
    if (kind === this.st.hqKind || (kind === "cfg8" && !this.manifest.files[HQ_FILES.cfg8])) return;
    if (this.st.hqKind === "cfg8") this.freeModel("hq");
    delete this.loaded.hq; delete this.bytes.hq; delete this.dl.hq;
    this.st.hqKind = kind;
    this.setModel("hq", { state: "idle", loaded: 0, total: 0, note: undefined }, true);
    if (this.ready) this.download("hq").catch(() => {});
  }

  /**
   * Viewer opened `id`: immediately start the 8-step re-generation (same seed) and then super-resolution.
   * Returns a cancel function (viewer closed / moved to another image).
   */
  refine(id: number): () => void {
    const it = this.store.items[id];
    if (!it) return () => {};
    if (it.sr) { this.store.update(id, { rstage: "done" }); return () => {}; }
    if (this.refineJob && this.refineJob.id === id && !this.refineJob.cancelled) { const j = this.refineJob; return () => this.cancelRefine(j); }
    if (this.refineJob) this.cancelRefine(this.refineJob);
    const job: RefineJob = {
      ...this.sampler(it, HQ_STEPS), id, cancelled: false, stage: it.hq && it.raw ? "sr" : "sampling", ti: 0, fails: 0,
    };
    this.refineJob = job;
    this.store.update(id, { rstage: job.stage === "sr" ? "sr" : "wait-model", rstep: 0, rtile: 0, rtiles: 0, rmsg: undefined });
    // the HQ weights (and SR) are only downloaded when needed – make sure that has started
    this.download("hq").catch(() => {});
    if (!this.srFailed && this.manifest.files[SR_FILE]) this.download("sr").catch(() => {});
    this.wake();
    return () => this.cancelRefine(job);
  }

  private cancelRefine(job: RefineJob) {
    if (job.cancelled) return;
    job.cancelled = true;
    if (this.refineJob === job) this.refineJob = null;
    const it = this.store.items[job.id];
    if (it && it.rstage !== "done" && it.rstage !== "unavailable") this.store.update(job.id, { rstage: "idle" });
  }

  // ------------------------------------------------------------------ models
  private fileOf(k: Key): string {
    return k === "fast" ? FEED_DIT_FILE : k === "dec" ? DECODER_FILES.taef2 : k === "sr" ? SR_FILE : HQ_FILES[this.st.hqKind];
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
    let l: Loaded;
    try {
      l = await this.pipe.compile(bytes, k === "sr" && this.srWantWasm ? "wasm" : this.backend, file);
    } catch (e) {
      // the tiny SR model may still run on Wasm when WebGPU refuses it
      if (k === "sr" && this.backend === "webgpu") { this.say(`SR: WebGPU compile failed (${errMsg(e)}) → Wasm`); this.srWantWasm = true; l = await this.pipe.compile(bytes, "wasm", file); }
      else throw e;
    }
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
    if (!this.manifest.files[FEED_DIT_FILE]) throw new Error(`The release has no ${FEED_DIT_FILE} (4-step student) – feed mode needs it.`);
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
    // in the background: SR weights (tiny) and the 8-step weights – downloads only, no GPU work yet
    if (this.manifest.files[SR_FILE]) void this.download("sr").catch(() => {});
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

    // 2. background compiles (never while a refine job still has runnable work – handled above)
    if (!this.srFailed && !this.loaded.sr && this.bytes.sr && this.manifest.files[SR_FILE] && this.st.done >= 1)
      return { name: "compiling SR", kind: "compile", key: "sr", run: async () => { await this.compileModel("sr"); } };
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
    const [, H, W, C] = this.manifest.dit.latent_nhwc;
    const io = this.manifest.dit;
    return {
      x: gaussianNoise(H * W * C, it.seed), i: 0, seed: it.seed,
      times: flowSchedule(steps, io.sampling.shift),
      gOne: onehot(this.vocab, "global", it.labels.global, io.global_onehot[2]),
      lOne: onehot(this.vocab, "local", it.labels.local, io.local_onehot[2]),
    };
  }

  private async ditStep(l: Loaded, s: Sampler, what: string) {
    const io = this.manifest.dit;
    const [, H, W, C] = io.latent_nhwc;
    const [, MH, MW] = io.pose_mask_nhwc;
    const t = s.times[s.i], dt = Math.fround(s.times[s.i] - s.times[s.i + 1]);
    const v = await this.pipe.run(l, {
      x: [s.x, [1, H, W, C]],
      time_feat: [timeFeatures(t), [1, 256]],
      step_feat: [timeFeatures(dt), [1, 256]],
      global_onehot: [s.gOne, io.global_onehot],
      local_onehot: [s.lOne, io.local_onehot],
      pose_mask: [this.zeroMask, [1, MH, MW, 1]],
      pose_present: [new Float32Array([0]), [1]],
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
    const [, H, W, C] = this.manifest.dit.latent_nhwc;
    const img = await this.pipe.run(dec, { latent: [x, [1, H, W, C]] });
    if (dec.backend === "webgpu") assertAlive(img, "TAEF2 decoder", dec.precision);
    for (let i = 0; i < img.length; i++) if (!Number.isFinite(img[i])) throw new Error(`TAEF2 decoder: NaN/Inf (${dec.backend}, ${dec.precision})`);
    const s = Math.round(Math.sqrt(img.length / 3 / (H * W)));
    return { img, w: W * s, h: H * s };
  }

  // ------------------------------------------------------------------ feed atoms
  private feedAtom(job: FeedJob): Atom {
    const id = job.item.id;
    if (job.i < FEED_STEPS) {
      return {
        name: `feed #${id} step ${job.i + 1}/${FEED_STEPS}`, kind: "feed", job,
        run: async () => {
          if (job.i === 0) this.store.update(id, { state: "sampling", step: 0 });
          await this.ditStep(this.loaded.fast!, job, "feed");
          this.store.update(id, { step: job.i, ...(job.i >= FEED_STEPS ? { state: "decoding" as const } : {}) });
        },
      };
    }
    return {
      name: `feed #${id} decode`, kind: "feed", job,
      run: async () => {
        const { img, w, h } = await this.decode(job.x);
        const blob = await imageDataToBlob(unitToImageData(toUnit(img), w, h), "image/jpeg", 0.9);
        this.jobs.delete(id);
        this.store.update(id, { state: "ready", fast: URL.createObjectURL(blob), readyAt: performance.now() });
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
          this.store.update(id, { rstage: "sampling", rstep: job.i, rmsg: undefined });
          if (job.i >= HQ_STEPS) job.stage = "decoding";
        },
      };
    }
    if (job.stage === "decoding") {
      return {
        name: `refine #${id} decode`, kind: "refine", job,
        run: async () => {
          this.store.update(id, { rstage: "decoding" });
          const { img, w, h } = await this.decode(job.x);
          const raw = toUnit(img);
          const blob = await imageDataToBlob(unitToImageData(raw, w, h), "image/jpeg", 0.95);
          if (job.cancelled) return;
          const noSr = this.srFailed || !this.manifest.files[SR_FILE];
          this.store.update(id, { hq: URL.createObjectURL(blob), raw, rw: w, rh: h, rstage: noSr ? "unavailable" : "sr", rmsg: noSr ? "super-resolution model unavailable" : undefined });
          job.comp = new SrCompositor(raw, w, h);
          this.store.update(id, { rtiles: job.comp.tiles.length, rtile: 0 });
          job.stage = "sr";
          if (noSr) this.refineJob = null;
        },
      };
    }
    // super-resolution
    if (this.srFailed || !this.manifest.files[SR_FILE]) {
      this.store.update(id, { rstage: "unavailable", rmsg: "super-resolution model unavailable" });
      this.refineJob = null;
      return null;
    }
    const it = this.store.items[id];
    if (!this.loaded.sr) {
      this.store.update(id, { rstage: "sr", rmsg: "preparing super-resolution…" });
      if (this.bytes.sr) return { name: "compiling SR", kind: "compile", key: "sr", run: async () => { await this.compileModel("sr"); } };
      void this.download("sr").catch(() => {});
      return null;
    }
    if (!job.comp) {
      if (!it || !it.raw || !it.rw || !it.rh) { // nothing to upscale yet → (re)do the 8-step image
        if (it) Object.assign(job, this.sampler(it, HQ_STEPS));
        job.stage = "sampling";
        return null;
      }
      job.comp = new SrCompositor(it.raw, it.rw, it.rh);
    }
    const comp = job.comp;
    return {
      name: `refine #${id} SR tile ${job.ti + 1}/${comp.tiles.length}`, kind: "refine", job,
      run: async () => {
        const sr = this.loaded.sr!;
        const tile = comp.tiles[job.ti];
        const out = await this.pipe.runSingle(sr, comp.extract(tile), [1, SR_TILE, SR_TILE, 3]);
        if (sr.backend === "webgpu") assertAlive(out, "Real-ESRGAN tile", sr.precision);
        for (let i = 0; i < out.length; i += 97) if (!Number.isFinite(out[i])) throw new Error("Real-ESRGAN: NaN/Inf output");
        comp.add(out, tile);
        job.ti++;
        this.store.update(id, { rstage: "sr", rtile: job.ti, rtiles: comp.tiles.length, rmsg: undefined });
        if (job.ti >= comp.tiles.length) {
          const blob = await imageDataToBlob(comp.toImageData(), "image/png");
          if (!job.cancelled) {
            this.store.update(id, { sr: URL.createObjectURL(blob), srBlob: blob, raw: undefined, rstage: "done" });
            this.say(`#${id}: ${comp.outW}×${comp.outH} super-resolved`);
          }
          if (this.refineJob === job) this.refineJob = null;
        }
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
      if (this.refineJob) { const it = this.store.items[this.refineJob.id]; reset(this.refineJob, HQ_STEPS, it); this.refineJob.stage = "sampling"; this.refineJob.comp = undefined; this.refineJob.ti = 0; this.store.update(it.id, { hq: undefined, raw: undefined, rstage: "wait-model" }); }
      this.emit(true);
      void this.download("sr").catch(() => {}); void this.download("hq").catch(() => {});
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
      const sr = rj.stage === "sr";
      if (sr && this.loaded.sr?.backend === "webgpu" && !rj.srOnWasm) {
        // SR failed on WebGPU → retry the tiles on Wasm
        this.say("SR failed on WebGPU → retrying on Wasm");
        rj.srOnWasm = true; this.srWantWasm = true;
        this.freeModel("sr"); delete this.loaded.sr; this.setModel("sr", { state: "idle" });
        void this.download("sr").catch(() => {});
        rj.ti = 0; rj.comp = undefined; rj.stage = "decoding";
        // decoding again is the cheap way to rebuild the compositor from the item's raw image
        const it = this.store.items[rj.id];
        if (it?.raw && it.rw && it.rh) { rj.stage = "sr"; rj.comp = new SrCompositor(it.raw, it.rw, it.rh); }
        return;
      }
      if (sr) { this.srFailed = true; this.store.update(rj.id, { rstage: "unavailable", rmsg: `super-resolution failed: ${msg}` }); }
      else this.store.update(rj.id, { rstage: "error", rmsg: msg });
      if (this.refineJob === rj) this.refineJob = null;
      return;
    }
    if (atom.kind === "compile" && atom.key) {
      const k = atom.key;
      this.setModel(k, { state: "error", note: msg }, true);
      if (k === "sr") { this.srFailed = true; return; }
      if (k === "hq" && this.st.hqKind === "cfg8") { this.say("8-step cfg8 model failed → using cfg4 for 8 steps"); this.setHqKind("cfg4"); return; }
    }
    if (atom.kind === "core") {
      this.st.phase = "error"; this.st.err = msg; this.emit(true);
    }
  }
}
