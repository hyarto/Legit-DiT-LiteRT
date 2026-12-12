// End-to-end test of the endless feed in headless Chromium.
//   PW_DIR=/path/with/playwright-core node scripts/feed-test.mjs [--backend wasm|webgpu] [--ready 3] [--viewport 1280x800] [--shots dir] [--timeout 900]
// Waits for N feed images, opens one, and follows the 4-step → 8-step → ×4 swap.
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
const require = createRequire((process.env.PW_DIR ? process.env.PW_DIR + "/" : process.cwd() + "/") + "x.js");
const { chromium } = require("playwright-core");
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1]; };
const url = arg("url", "http://localhost:4173");
const backend = arg("backend", "wasm");
const wantReady = +arg("ready", 3);
const [vw, vh] = arg("viewport", "1280x800").split("x").map(Number);
const shots = arg("shots", "/tmp/shots");
const timeout = +arg("timeout", 900) * 1000;
mkdirSync(shots, { recursive: true });

const browser = await chromium.launch({
  headless: true,
  args: ["--enable-unsafe-webgpu", "--enable-webgpu-developer-features", "--ignore-gpu-blocklist",
    "--enable-features=Vulkan,WebAssemblyJSPI,SharedArrayBuffer", "--enable-experimental-webassembly-jspi",
    "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader", "--disable-vulkan-surface", "--no-sandbox"],
});
const page = await browser.newPage({ viewport: { width: vw, height: vh } });
page.on("console", (m) => { const t = m.text(); if (/\[legit\]|error|fail/i.test(t) && !/npu_registry/.test(t)) console.log(`[page:${m.type()}]`, t.slice(0, 300)); });
page.on("pageerror", (e) => console.log("[pageerror]", e.message));
const t0 = Date.now();
const el = () => ((Date.now() - t0) / 1000).toFixed(0).padStart(4) + "s";
await page.goto(`${url}/?${arg("q","")}&backend=${backend}&precision=fp32&lowmem=${arg("lowmem", "1")}#feed`, { waitUntil: "load" });
await page.waitForFunction(() => window.__feed?.engine, null, { timeout: 60000 });
console.log(el(), "feed mounted; geometry", JSON.stringify(await page.evaluate(() => ({ g: window.__feed.geometry, n: window.__feed.store.items.length, h: window.__feed.layout.height }))));

// software rendering is slow: freeze the engine while taking a screenshot
const shot = async (name) => {
  await page.evaluate(() => window.__feed.engine.pause(true));
  await page.screenshot({ path: `${shots}/${name}`, timeout: 120000 });
  await page.evaluate(() => window.__feed.engine.pause(false));
};
const state = () => page.evaluate(() => {
  const f = window.__feed, it = f.store.items;
  return { phase: f.status.phase, err: f.status.err, busy: f.status.busy, done: f.status.done, n: it.length,
    ready: it.filter((x) => x.state === "ready").length, sampling: it.filter((x) => x.state === "sampling").map((x) => x.id + ":" + x.step),
    models: Object.fromEntries(Object.entries(f.status.models || {}).map(([k, m]) => [k, m.state + (m.full ? "✓" : "")])) };
});
let last = "";
while (Date.now() - t0 < timeout) {
  const s = await state();
  const line = JSON.stringify(s);
  if (line !== last) { console.log(el(), line); last = line; }
  if (s.phase === "error") { console.log("ENGINE ERROR", s.err); await browser.close(); process.exit(2); }
  if (s.ready >= wantReady) break;
  await page.waitForTimeout(3000);
}
await shot("feed.png");
const s1 = await state();
if (s1.ready < wantReady) { console.log("TIMEOUT waiting for feed images"); await browser.close(); process.exit(3); }

// open the first ready card
const id = await page.evaluate(() => window.__feed.store.items.find((x) => x.state === "ready").id);
console.log(el(), "opening card", id);
await page.evaluate((id) => { [...document.querySelectorAll("[role=button][aria-label]")].find((b) => b.getAttribute("aria-label") === window.__feed.store.items[id].title && (b.style.translate || b.style.transform.includes("translate")))?.click(); }, id).catch(() => {});
await page.waitForTimeout(1500);
await shot("viewer-0-preview.png");
let lastV = "";
while (Date.now() - t0 < timeout) {
  const v = await page.evaluate((id) => { const it = window.__feed.store.items[id]; return { r: it.rstage, step: it.rstep, hq: !!it.hq, msg: it.rmsg, quality: it.hq ? 2 : 1 }; }, id);
  const line = JSON.stringify(v);
  if (line !== lastV) { console.log(el(), "refine", line); lastV = line; }
  if (v.hq && !globalThis.__shotHq) { globalThis.__shotHq = 1; await page.waitForTimeout(900); await shot("viewer-1-8step.png"); }
  if (v.r === "done" || v.r === "error") break;
  await page.waitForTimeout(2000);
}
await page.waitForTimeout(1200);
await shot("viewer-2-final.png");
const fin = await page.evaluate((id) => { const it = window.__feed.store.items[id]; return { hq: it.hqBlob ? it.hqBlob.size : 0, hasSr: "sr" in it && !!it.sr, rstage: it.rstage, msg: it.rmsg }; }, id);
console.log(el(), "final", JSON.stringify(fin));
await browser.close();
process.exit(fin.hq && !fin.hasSr ? 0 : 4);
