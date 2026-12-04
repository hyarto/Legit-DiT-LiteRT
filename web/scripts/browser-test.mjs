// End-to-end browser test (headless Chromium via playwright-core).
//
//   node scripts/browser-test.mjs [--url http://localhost:4173] [--backend webgpu|wasm] [--variant original|maskrefine]
//                                 [--decoder taef2|vae] [--latent-file l.f32 --ref-file ref.f32  (with --decoder-only)]
//                                 [--precision fp32|fp16] [--out out.png] [--seed 42] [--mask] [--chrome /path/to/chrome]
//
// Needs `playwright-core` (set PW_DIR to a directory that has it in node_modules) and a Chromium.
// WebGPU is enabled through the SwiftShader software adapter if there is no real GPU.
// Exit code 0 = an image was produced and it is not blank.
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";

const require = createRequire((process.env.PW_DIR ? process.env.PW_DIR + "/" : process.cwd() + "/") + "x.js");
const { chromium } = require("playwright-core");

const arg = (k, d) => {
  const i = process.argv.indexOf(`--${k}`);
  if (i < 0) return d;
  const v = process.argv[i + 1];
  return v === undefined || v.startsWith("--") ? true : v;
};
const url = arg("url", "http://localhost:4173");
const backend = arg("backend", "webgpu");
const variant = arg("variant", "original");
const precision = arg("precision", "fp32");
const seed = +arg("seed", 42);
const out = arg("out", `out-${variant}-${backend}-${precision}.png`);
const useMask = !!arg("mask", false);
const decoderOnly = !!arg("decoder-only", false);
const decoder = arg("decoder", "taef2");
const latentFile = arg("latent-file", null), refFile = arg("ref-file", null);
const f32 = (f) => { const b = readFileSync(f); return Array.from(new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4)); };
const latentIn = latentFile ? f32(latentFile) : null;
const timeoutMs = +arg("timeout", 1500) * 1000;

const browser = await chromium.launch({
  executablePath: arg("chrome", undefined) || undefined,
  headless: true,
  args: [
    "--enable-unsafe-webgpu", "--enable-webgpu-developer-features", "--ignore-gpu-blocklist",
    "--enable-features=Vulkan,WebAssemblyJSPI,SharedArrayBuffer", "--enable-experimental-webassembly-jspi",
    "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader", "--disable-vulkan-surface", "--no-sandbox",
  ],
});
const page = await browser.newPage();
page.on("console", (m) => { const t = m.text(); if (/legit|error|warn|fail/i.test(t) || m.type() === "error") console.log(`[page:${m.type()}]`, t.slice(0, 500)); });
page.on("pageerror", (e) => console.log("[pageerror]", e.message));

await page.goto(url, { waitUntil: "load" });
await page.waitForFunction(() => window.__legit?.pipe?.(), null, { timeout: 60000 });
console.log("webgpu info:", JSON.stringify(await page.evaluate(async () => {
  if (!navigator.gpu) return "navigator.gpu missing";
  const a = await navigator.gpu.requestAdapter();
  return a ? { features: [...a.features], info: a.info && { vendor: a.info.vendor, arch: a.info.architecture, desc: a.info.description } } : "no adapter";
})));

const t0 = Date.now();
const res = await Promise.race([
  page.evaluate(async ({ backend, variant, precision, seed, useMask, decoderOnly, decoder, latentIn }) => {
    const p = window.__legit.pipe();
    p.precision = precision;
    const labels = {
      global: { outfit: "miniskirt", style: "lolita" },
      local: { garment_color: "black", hosiery_presence: "present", hosiery_color: "black", shoe_presence: "present", shoe_type: "boot", shoe_color: "black", skin_tone: "light", leg_build: "slim" },
    };
    let mask = null;
    if (useMask) { // a simple standing silhouette in the 144x96 mask
      mask = new Float32Array(144 * 96);
      for (let y = 10; y < 140; y++) for (let x = 36; x < 60; x++) mask[y * 96 + x] = 1;
    }
    if (decoderOnly) { // VAE decoder alone on a random latent
      const [, H, W, C] = p.manifest.dit.latent_nhwc;
      p.dit = null;
      await p.ensureDecoder(backend, undefined, decoder);
      const lat = new Float32Array(H * W * C); for (let i = 0; i < lat.length; i++) lat[i] = latentIn ? latentIn[i] : Math.sin(i * 12.9898) * 0.5;
      const t = performance.now();
      const img = await p.run(p.dec, { latent: [lat, [1, H, W, C]] });
      const full = p.dec.full;
      const bytes = new Uint8Array(img.buffer.slice(0));
      let mn = 1e9, mx = -1e9, bad = 0; for (const v of img) { if (!Number.isFinite(v)) bad++; else { mn = Math.min(mn, v); mx = Math.max(mx, v); } }
      let b64 = ""; for (let i = 0; i < bytes.length; i += 32768) b64 += String.fromCharCode(...bytes.subarray(i, i + 32768));
      return { decoderOnly: true, decoder: p.dec.kind, backend: p.dec.backend, fullyAccelerated: full, ms: performance.now() - t, n: img.length, min: mn, max: mx, nonFinite: bad, out: btoa(b64), png: "data:,", std: 99 };
    }
    const r = await p.generate({ variant, decoder, choice: backend, lowMemory: true, labels, seed, mask });
    const cv = document.createElement("canvas"); cv.width = r.image.width; cv.height = r.image.height;
    cv.getContext("2d").putImageData(r.image, 0, 0);
    const d = r.image.data; let sum = 0, sq = 0, n = 0;
    for (let i = 0; i < d.length; i += 4) { const v = (d[i] + d[i + 1] + d[i + 2]) / 3; sum += v; sq += v * v; n++; }
    const mean = sum / n;
    return { png: cv.toDataURL("image/png"), w: r.image.width, h: r.image.height, backend: r.backend, timings: r.timings, mean, std: Math.sqrt(sq / n - mean * mean), latent: Array.from(r.latent.slice(0, 8)) };
  }, { backend, variant, precision, seed, useMask, decoderOnly, decoder, latentIn }),
  new Promise((_, rej) => setTimeout(() => rej(new Error(`timeout after ${timeoutMs / 1000}s`)), timeoutMs)),
]).catch((e) => ({ error: e.message }));

if (res.error) { console.log("FAILED:", res.error); await browser.close(); process.exit(1); }
if (res.png.length > 10) writeFileSync(out, Buffer.from(res.png.split(",")[1], "base64"));
const { png, out: outB64, ...rest } = res;
if (outB64) {
  const b = Buffer.from(outB64, "base64"); const got = Array.from(new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4));
  writeFileSync(out.replace(/\.png$/, ".f32"), b);
  if (refFile) { const ref = f32(refFile); let m = 0, s2 = 0; for (let i = 0; i < ref.length; i++) { const d = Math.abs(got[i] - ref[i]); m = Math.max(m, d); s2 += d; } rest.vsRef = { maxAbs: m, meanAbs: s2 / ref.length }; }
}
console.log(JSON.stringify(rest, null, 1), `\nwall ${((Date.now() - t0) / 1000).toFixed(1)}s → ${out}`);
await browser.close();
process.exit(res.std > 5 ? 0 : 2);
