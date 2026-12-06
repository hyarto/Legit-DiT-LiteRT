import { loadLiteRt, loadAndCompile, Tensor, isWebGPUSupported, type CompiledModel } from "@litertjs/core";
import { ditIo, loadWeights, type Manifest, type Progress } from "./assets";
import { DECODER_FILES, DEFAULT_DECODER, DIT_FILE, WASM_BASE, WASM_CDN, type DecoderKind, type Variant } from "./config";
import { onehot, type Labels, type Vocab } from "./attributes";

export type Backend = "webgpu" | "wasm";
export type BackendChoice = "auto" | Backend;

export interface GenerateOptions {
  variant: Variant;
  /** latent decoder: tiny TAEF2 (default) or the FLUX.2 VAE.  Falls back to the VAE if the release has no TAEF2 file. */
  decoder?: DecoderKind;
  choice?: BackendChoice;
  /** keep only one model resident at a time (default: on when navigator.deviceMemory < 8) */
  lowMemory?: boolean;
  onProgress?: Progress;
  onLoad?: (what: string) => void;
  labels: Labels;
  seed: number;
  /** grayscale [0,1] NHWC mask (144*96) – only used when `variant === "maskrefine"` or when given */
  mask?: Float32Array | null;
  noise?: Float32Array;
  onStep?: (step: number, total: number) => void;
  onStage?: (stage: string) => void;
}

export interface GenerateResult {
  image: ImageData;
  latent: Float32Array;
  backend: Backend;
  decoder: DecoderKind;
  timings: { dit: number; decode: number; total: number };
}

// ---------------------------------------------------------------- numerics (host side, float32)
export function timeFeatures(v: number, dim = 256): Float32Array {
  const half = dim / 2;
  const out = new Float32Array(dim);
  const f32 = Math.fround;
  for (let k = 0; k < half; k++) {
    const freq = f32(Math.pow(10000, -k / half));
    const a = f32(f32(f32(v) * 1000) * freq);
    out[k] = Math.cos(a);
    out[half + k] = Math.sin(a);
  }
  return out;
}

export function flowSchedule(steps: number, shift = 3): Float32Array {
  const out = new Float32Array(steps + 1);
  for (let i = 0; i <= steps; i++) {
    const u = 1 - i / steps;
    out[i] = (shift * u) / (1 + (shift - 1) * u);
  }
  return out;
}

function mulberry32(a: number) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussianNoise(n: number, seed: number): Float32Array {
  const r = mulberry32(seed >>> 0);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = Math.max(r(), 1e-12), v = r();
    const m = Math.sqrt(-2 * Math.log(u));
    out[i] = m * Math.cos(2 * Math.PI * v);
    if (i + 1 < n) out[i + 1] = m * Math.sin(2 * Math.PI * v);
  }
  return out;
}

/** A WebGPU shader that failed to compile does not throw – the model just returns zeros / a constant. Catch that. */
export function assertAlive(a: Float32Array, what: string, precision: string) {
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < a.length; i++) { const v = a[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
  if (mx === mn) throw new Error(`${what}: output is constant (${mn}) – all zeros / WebGPU shaders probably failed to compile (${precision})`);
}

// ---------------------------------------------------------------- runtime
let runtimeReady: Promise<void> | null = null;
let runtimeFlavor = "";

async function initRuntime() {
  const tryLoad = async (base: string) => {
    // JSPI lets LiteRT.js partition a graph between WebGPU and Wasm when an op is unsupported.
    const wantJspi = typeof (WebAssembly as any).Suspending === "function";
    try {
      await loadLiteRt(base, wantJspi ? { jspi: true } : undefined);
      runtimeFlavor = wantJspi ? "jspi" : "plain";
    } catch (e) {
      if (!wantJspi) throw e;
      await loadLiteRt(base);
      runtimeFlavor = "plain";
    }
  };
  try {
    await tryLoad(WASM_BASE);
  } catch (e) {
    console.warn("local wasm failed, falling back to CDN", e);
    await tryLoad(WASM_CDN);
  }
}

export const ensureRuntime = () => (runtimeReady ??= initRuntime().catch((e) => { runtimeReady = null; throw e; }));
export const runtimeInfo = () => runtimeFlavor;

export async function webgpuUsable(): Promise<{ ok: boolean; reason?: string; f16?: boolean; adapter?: string }> {
  if (typeof navigator === "undefined" || !(navigator as any).gpu) return { ok: false, reason: "navigator.gpu is not available" };
  try {
    const a = await (navigator as any).gpu.requestAdapter();
    if (!a) return { ok: false, reason: "no WebGPU adapter" };
    const info = a.info ?? {};
    return { ok: isWebGPUSupported(), f16: a.features?.has?.("shader-f16"), adapter: [info.vendor, info.architecture].filter(Boolean).join(" ") };
  } catch (e) {
    return { ok: false, reason: String(e) };
  }
}

/** `batch` = leading dimension of the compiled graph (1 for the normal files, N for the `-b<N>` ones) */
export interface Loaded { kind?: DecoderKind; model: CompiledModel; backend: Backend; precision: string; full: boolean; inputs: string[]; outputs: string[]; batch: number }

export const defaultLowMemory = () => ((navigator as any).deviceMemory ?? 4) < 8;

export class Pipeline {
  dit: (Loaded & { variant: Variant }) | null = null;
  dec: Loaded | null = null;
  backend: Backend = "wasm";
  precision: "fp16" | "fp32" = "fp16";
  log: (msg: string) => void = () => {};

  /** vocabulary of the mask-refine students (`attributes-maskrefine.json`); null = this release has none → they share `vocab` */
  maskVocab: Vocab | null = null;

  constructor(public manifest: Manifest, public vocab: Vocab, maskVocab: Vocab | null = null) { this.maskVocab = maskVocab; }

  /** I/O spec + vocabulary of a Studio variant (the mask-refine students have their own one-hot sizes). */
  specFor(variant: Variant) {
    const mask = variant === "maskrefine" && !!this.maskVocab;
    if (variant === "maskrefine" && !mask && this.manifest.dit_variants?.maskrefine?.attributes)
      throw new Error("The mask-refine vocabulary (attributes-maskrefine.json) has not been loaded – check the connection / download source and retry.");
    return { io: mask ? ditIo(this.manifest, "maskrefine") : this.manifest.dit, vocab: mask ? this.maskVocab! : this.vocab };
  }

  async compile(bytes: Uint8Array, choice: BackendChoice, label: string, batch = 1): Promise<Loaded> {
    await ensureRuntime();
    const order: Backend[] = choice === "wasm" ? ["wasm"] : choice === "webgpu" ? ["webgpu"] : (await webgpuUsable()).ok ? ["webgpu", "wasm"] : ["wasm"];
    let lastErr: unknown;
    for (const b of order) {
      try {
        const t0 = performance.now();
        const model = await loadAndCompile(bytes, {
          accelerator: b,
          ...(b === "webgpu" ? { gpuOptions: { precision: this.precision } } : {}),
        });
        const full = b === "webgpu" ? model.isFullyAccelerated : false;
        this.log(`${label}: compiled on ${b}${b === "webgpu" ? (full ? " (fully accelerated)" : " (partially accelerated)") : ""} in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
        return {
          model, backend: b, full, precision: this.precision, batch,
          inputs: model.getInputDetails().map((d) => d.name),
          outputs: model.getOutputDetails().map((d) => d.name),
        };
      } catch (e) {
        lastErr = e;
        this.log(`${label}: ${b} compile failed – ${e instanceof Error ? e.message : e}`);
      }
    }
    throw lastErr;
  }

  async ensureDit(variant: Variant, choice: BackendChoice, onProgress?: Progress) {
    if (this.dit && this.dit.variant === variant && (choice === "auto" || this.dit.backend === choice) && (this.dit.backend === "wasm" || this.dit.precision === this.precision)) return;
    this.dit?.model.delete(); this.dit = null;
    const name = DIT_FILE[variant];
    const bytes = await loadWeights(name, this.manifest.files[name], onProgress);
    const l = await this.compile(bytes, choice, name);
    this.dit = { ...l, variant };
    this.backend = l.backend;
  }

  /** The decoder that will really be used: the requested one if the release ships it, else the FLUX.2 VAE. */
  resolveDecoder(kind: DecoderKind = DEFAULT_DECODER): DecoderKind {
    return this.manifest.files[DECODER_FILES[kind]] ? kind : "vae";
  }

  async ensureDecoder(choice: BackendChoice, onProgress?: Progress, kind: DecoderKind = DEFAULT_DECODER) {
    kind = this.resolveDecoder(kind);
    // decode on the same backend as the DiT
    const want: BackendChoice = choice === "auto" && this.dit ? this.dit.backend : choice;
    if (this.dec && this.dec.kind === kind && (want === "auto" || this.dec.backend === want) && (this.dec.backend === "wasm" || this.dec.precision === this.precision)) return;
    this.dec?.model.delete(); this.dec = null;
    const file = DECODER_FILES[kind];
    const bytes = await loadWeights(file, this.manifest.files[file], onProgress);
    this.dec = { ...(await this.compile(bytes, want, file)), kind };
  }

  dispose() { this.dit?.model.delete(); this.dec?.model.delete(); this.dit = this.dec = null; }

  private static named(l: Loaded, data: Record<string, [Float32Array, number[]]>) {
    const tensors: Record<string, Tensor> = {};
    for (const n of l.inputs) {
      const key = Object.keys(data).find((k) => n === k || n.endsWith(k) || n.includes(k));
      if (!key) throw new Error(`model input ${n} has no matching data`);
      tensors[n] = new Tensor(data[key][0], data[key][1]);
    }
    return tensors;
  }

  async run(l: Loaded, data: Record<string, [Float32Array, number[]]>): Promise<Float32Array> {
    const inputs = Pipeline.named(l, data);
    let outs: Record<string, Tensor> | undefined;
    try {
      outs = (await l.model.run(inputs)) as Record<string, Tensor>;
      const first = outs[l.outputs[0]] ?? Object.values(outs)[0];
      return new Float32Array(await first.data() as Float32Array);
    } finally {
      for (const t of Object.values(inputs)) t.delete();
      if (outs) for (const t of Object.values(outs)) t.delete();
    }
  }

  /** Run a single-input model (e.g. the Real-ESRGAN tile model) – the input name does not matter. */
  async runSingle(l: Loaded, data: Float32Array, shape: number[]): Promise<Float32Array> {
    const t = new Tensor(data, shape);
    let outs: Record<string, Tensor> | undefined;
    try {
      outs = (await l.model.run({ [l.inputs[0]]: t })) as Record<string, Tensor>;
      const first = outs[l.outputs[0]] ?? Object.values(outs)[0];
      return new Float32Array(await first.data() as Float32Array);
    } finally {
      t.delete();
      if (outs) for (const o of Object.values(outs)) o.delete();
    }
  }

  /** `precision: "fp16"` on an adapter without `shader-f16` silently yields garbage → settle on fp32 there. */
  async settlePrecision(choice: BackendChoice): Promise<void> {
    if (this.precision === "fp16" && choice !== "wasm") {
      const g = await webgpuUsable();
      if (g.ok && !g.f16) { this.precision = "fp32"; this.log("adapter has no shader-f16 → using fp32 GPU precision"); }
    }
  }

  async generate(o: GenerateOptions): Promise<GenerateResult> {
    const choice = o.choice ?? "auto";
    const low = o.lowMemory ?? defaultLowMemory();
    // LiteRT.js emits `f16` WGSL for precision "fp16" even when the adapter lacks `shader-f16`; the shaders are then
    // invalid and the GPU silently returns zeros.  Never request fp16 on such adapters.
    await this.settlePrecision(choice);
    const kind = this.resolveDecoder(o.decoder);
    // TAEF2 is only ~6 MB, so it can stay resident next to the DiT even in low-memory mode
    const keepDec = !low || kind === "taef2";
    if (!keepDec || (this.dec && this.dec.kind !== kind)) { this.dec?.model.delete(); this.dec = null; }
    o.onLoad?.("DiT");
    await this.ensureDit(o.variant, choice, o.onProgress);
    if (keepDec) { o.onLoad?.(kind === "taef2" ? "TAEF2 decoder" : "VAE decoder"); await this.ensureDecoder(choice, o.onProgress, kind); }
    const { io, vocab } = this.specFor(o.variant);
    const [, H, W, C] = io.latent_nhwc;
    const [, MH, MW] = io.pose_mask_nhwc;
    const gOne = onehot(vocab, "global", o.labels.global, io.global_onehot[2]);
    const lOne = onehot(vocab, "local", o.labels.local, io.local_onehot[2]);
    const hasMask = !!o.mask && o.mask.some((v) => v > 0);
    const mask = hasMask ? o.mask! : new Float32Array(MH * MW);
    const steps = io.sampling.steps;
    const times = flowSchedule(steps, io.sampling.shift);

    let x = o.noise ? new Float32Array(o.noise) : gaussianNoise(H * W * C, o.seed);
    const t0 = performance.now();
    o.onStage?.("sampling");
    for (let i = 0; i < steps; i++) {
      const t = times[i], dt = Math.fround(times[i] - times[i + 1]);
      const v = await this.run(this.dit!, {
        x: [x, [1, H, W, C]],
        time_feat: [timeFeatures(t), [1, 256]],
        step_feat: [timeFeatures(dt), [1, 256]],
        global_onehot: [gOne, io.global_onehot],
        local_onehot: [lOne, io.local_onehot],
        pose_mask: [mask, [1, MH, MW, 1]],
        pose_present: [new Float32Array([hasMask ? 1 : 0]), [1]],
      });
      if (this.backend === "webgpu") assertAlive(v, `DiT step ${i + 1}`, this.precision);
      for (let k = 0; k < x.length; k++) {
        if (!Number.isFinite(v[k])) throw new Error(`step ${i + 1}: DiT produced NaN/Inf (backend ${this.backend}, ${this.precision})`);
        x[k] -= dt * v[k];
      }
      this.log(`step ${i + 1}/${steps} done (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
      o.onStep?.(i + 1, steps);
    }
    const tDit = performance.now();
    if (!keepDec) {
      this.dit?.model.delete(); this.dit = null;
      o.onLoad?.("VAE decoder");
      await this.ensureDecoder(choice, o.onProgress, kind);
    }
    o.onStage?.("decoding");
    this.log(`decoding latent with ${kind === "taef2" ? "TAEF2" : "FLUX.2 VAE"}`);
    const img = await this.run(this.dec!, { latent: [x, [1, H, W, C]] });
    const tEnd = performance.now();
    if (!keepDec) { this.dec?.model.delete(); this.dec = null; }

    if (this.backend === "webgpu") assertAlive(img, "VAE decoder", this.precision);
    const [h, w] = this.decShape(img.length);
    const px = new Uint8ClampedArray(h * w * 4);
    for (let i = 0; i < h * w; i++) {
      for (let c = 0; c < 3; c++) px[i * 4 + c] = Math.round((img[i * 3 + c] + 1) * 127.5);
      px[i * 4 + 3] = 255;
    }
    return { image: new ImageData(px, w, h), latent: x, backend: this.backend, decoder: kind, timings: { dit: tDit - t0, decode: tEnd - tDit, total: tEnd - t0 } };
  }

  private decShape(n: number): [number, number] {
    const [, H, W] = this.manifest.dit.latent_nhwc;
    const s = Math.round(Math.sqrt(n / 3 / (H * W)));
    return [H * s, W * s];
  }
}
