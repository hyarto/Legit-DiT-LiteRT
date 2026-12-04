// Browser check for the Real-ESRGAN x4v3 (t128) tile model: runs one 128x128 tile on Wasm (XNNPACK) and WebGPU and
// compares them (finite? not constant? in range? WebGPU == Wasm?).  Uses the built app (window.__legit.pipe()).
//
//   node scripts/sr-test.mjs [--url http://localhost:4173] [--precision fp32|fp16] [--model file.tflite]
import { createRequire } from "node:module";
const require = createRequire((process.env.PW_DIR ? process.env.PW_DIR + "/" : process.cwd() + "/") + "x.js");
const { chromium } = require("playwright-core");
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1]; };
const url = arg("url", "http://localhost:4173");
const precision = arg("precision", "fp32");
const model = arg("model", "realesr-general-x4v3-t128-fp16.tflite");

const browser = await chromium.launch({
  headless: true,
  args: ["--enable-unsafe-webgpu", "--enable-webgpu-developer-features", "--ignore-gpu-blocklist",
    "--enable-features=Vulkan,WebAssemblyJSPI,SharedArrayBuffer", "--enable-experimental-webassembly-jspi",
    "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader", "--disable-vulkan-surface", "--no-sandbox"],
});
const page = await browser.newPage();
page.on("console", (m) => { const t = m.text(); if (/legit|error|warn|fail/i.test(t)) console.log(`[page:${m.type()}]`, t.slice(0, 400)); });
page.on("pageerror", (e) => console.log("[pageerror]", e.message));
await page.goto(url, { waitUntil: "load" });
await page.waitForFunction(() => window.__legit?.pipe?.(), null, { timeout: 60000 });

const res = await page.evaluate(async ({ model, precision }) => {
  const p = window.__legit.pipe();
  p.precision = precision;
  const T = 128;
  const x = new Float32Array(T * T * 3);
  for (let y = 0; y < T; y++) for (let xx = 0; xx < T; xx++) {
    const i = (y * T + xx) * 3;
    x[i] = xx / T; x[i + 1] = y / T; x[i + 2] = 0.5 + 0.5 * Math.sin(8 * Math.PI * (xx + y) / T);
    if (y > 40 && y < 64 && xx > 32 && xx < 64) { x[i] = 0.9; x[i + 1] = 0.1; x[i + 2] = 0.2; }
  }
  const buf = new Uint8Array(await (await fetch(`/api/asset?name=${model}`)).arrayBuffer());
  const out = {};
  for (const backend of ["wasm", "webgpu"]) {
    try {
      const t0 = performance.now();
      const l = await p.compile(buf, backend, `sr-${backend}`);
      const tc = performance.now() - t0;
      const t1 = performance.now();
      const o = await p.runSingle(l, x, [1, T, T, 3]);
      const tr = performance.now() - t1;
      let mn = 1e9, mx = -1e9, bad = 0, sum = 0;
      for (const v of o) { if (!Number.isFinite(v)) bad++; else { mn = Math.min(mn, v); mx = Math.max(mx, v); sum += v; } }
      out[backend] = { full: l.full, outLen: o.length, mn, mx, mean: sum / o.length, bad, compileMs: Math.round(tc), runMs: Math.round(tr), head: Array.from(o.slice(0, 6)) };
      out[backend + "_data"] = o;
      l.model.delete();
    } catch (e) { out[backend] = { error: String(e && e.message || e) }; }
  }
  if (out.wasm_data && out.webgpu_data) {
    let m = 0; for (let i = 0; i < out.wasm_data.length; i++) m = Math.max(m, Math.abs(out.wasm_data[i] - out.webgpu_data[i]));
    out.maxDiff = m;
  }
  delete out.wasm_data; delete out.webgpu_data;
  return out;
}, { model, precision });
console.log(JSON.stringify(res, null, 1));
await browser.close();
const ok = res.wasm && !res.wasm.error && !res.wasm.bad && res.wasm.mx > res.wasm.mn;
process.exit(ok ? 0 : 1);
