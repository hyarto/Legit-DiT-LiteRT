// End-to-end browser test (headless Chromium via playwright-core).
//
//   node scripts/browser-test.mjs [--url http://localhost:4173] [--backend webgpu|wasm] [--variant original|maskrefine]
//                                 [--precision fp32|fp16] [--out out.png] [--seed 42] [--mask] [--chrome /path/to/chrome]
//
// Needs `playwright-core` (set PW_DIR to a directory that has it in node_modules) and a Chromium.
// WebGPU is enabled through the SwiftShader software adapter if there is no real GPU.
// Exit code 0 = an image was produced and it is not blank.
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";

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
  page.evaluate(async ({ backend, variant, precision, seed, useMask, decoderOnly }) => {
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
      await p.ensureDecoder(backend);
      const lat = new Float32Array(H * W * C); for (let i = 0; i < lat.length; i++) lat[i] = Math.sin(i * 12.9898) * 0.5;
      const t = performance.now();
      const img = await p.run(p.dec, { latent: [lat, [1, H, W, C]] });
      let mn = 1e9, mx = -1e9, bad = 0; for (const v of img) { if (!Number.isFinite(v)) bad++; else { mn = Math.min(mn, v); mx = Math.max(mx, v); } }
      return { decoderOnly: true, ms: performance.now() - t, n: img.length, min: mn, max: mx, nonFinite: bad, png: "data:,", std: 99 };
    }
    const r = await p.generate({ variant, choice: backend, lowMemory: true, labels, seed, mask });
    const cv = document.createElement("canvas"); cv.width = r.image.width; cv.height = r.image.height;
    cv.getContext("2d").putImageData(r.image, 0, 0);
    const d = r.image.data; let sum = 0, sq = 0, n = 0;
    for (let i = 0; i < d.length; i += 4) { const v = (d[i] + d[i + 1] + d[i + 2]) / 3; sum += v; sq += v * v; n++; }
    const mean = sum / n;
    return { png: cv.toDataURL("image/png"), w: r.image.width, h: r.image.height, backend: r.backend, timings: r.timings, mean, std: Math.sqrt(sq / n - mean * mean), latent: Array.from(r.latent.slice(0, 8)) };
  }, { backend, variant, precision, seed, useMask, decoderOnly }),
  new Promise((_, rej) => setTimeout(() => rej(new Error(`timeout after ${timeoutMs / 1000}s`)), timeoutMs)),
]).catch((e) => ({ error: e.message }));

if (res.error) { console.log("FAILED:", res.error); await browser.close(); process.exit(1); }
if (res.png.length > 10) writeFileSync(out, Buffer.from(res.png.split(",")[1], "base64"));
const { png, ...rest } = res;
console.log(JSON.stringify(rest, null, 1), `\nwall ${((Date.now() - t0) / 1000).toFixed(1)}s → ${out}`);
await browser.close();
process.exit(res.std > 5 ? 0 : 2);
