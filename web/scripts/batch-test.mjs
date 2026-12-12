// Batched feed end-to-end in headless Chromium (Wasm or WebGPU backend).
//   PW_DIR=/path/with/playwright-core node scripts/batch-test.mjs --mode parity [--backend wasm] [--batch 4] [--cards 4] [--model aspen|vinca|anime]
//   PW_DIR=... node scripts/batch-test.mjs --mode bench [--backend wasm]
// parity: the same pinned feed (?feedseed) is generated with batch 1 and with batch N; the first cards must come out the same
//         (pixel diff) – this exercises slot bookkeeping, padding, mixed steps per slot and the batched decoder.
// bench : Settings → Feed inference → Benchmark batch sizes; prints the result table (needs the -bN files from the release / ASSET_DIR).
import { createRequire } from "node:module";
const require = createRequire((process.env.PW_DIR ? process.env.PW_DIR + "/" : process.cwd() + "/") + "x.js");
const { chromium } = require("playwright-core");
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1]; };
const url = arg("url", "http://localhost:4173"), mode = arg("mode", "parity"), backend = arg("backend", "wasm");
const N = +arg("batch", 4), cards = +arg("cards", 4), timeout = +arg("timeout", 1500) * 1000;
const prec = arg("precision", "fp32");
const model = arg("model", "aspen"); // aspen | vinca | anime

const browser = await chromium.launch({
  headless: true,
  args: ["--enable-unsafe-webgpu", "--enable-webgpu-developer-features", "--ignore-gpu-blocklist",
    "--enable-features=Vulkan,WebAssemblyJSPI,SharedArrayBuffer", "--enable-experimental-webassembly-jspi",
    "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader", "--disable-vulkan-surface", "--no-sandbox"],
});
const t0 = Date.now();
const el = () => ((Date.now() - t0) / 1000).toFixed(0).padStart(5) + "s";
const open = async (q) => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  page.on("console", (m) => { const t = m.text(); if ((/\[legit\]|ERROR|failed|crash|memory/i.test(t) || mode === "bench") && !/npu_registry/.test(t)) console.log(`[page:${m.type()}]`, t.slice(0, 300)); });
  page.on("pageerror", (e) => console.log("[pageerror]", e.message));
  await page.goto(`${url}/?${q}`, { waitUntil: "load" });
  return page;
};

if (mode === "parity") {
  const run = async (batch) => {
    const page = await open(`backend=${backend}&model=${model}&feedprec=${prec}&precision=${prec}&batch=${batch}&mem=3000&lowmem=0&feedseed=424242#feed`);
    await page.waitForFunction(() => window.__feed?.engine, null, { timeout: 60000 });
    let last = "";
    for (;;) {
      const s = await page.evaluate((cards) => { const f = window.__feed; const it = f.store.items; return { phase: f.status.phase, err: f.status.err, batch: f.status.batch, busy: f.status.busy, ready: it.slice(0, cards).filter((x) => x.state === "ready").length }; }, cards);
      const line = JSON.stringify(s);
      if (line !== last) { console.log(el(), `[batch ${batch}]`, line); last = line; }
      if (s.phase === "error") throw new Error(s.err);
      if (s.ready >= cards) break;
      if (Date.now() - t0 > timeout) throw new Error("timeout");
      await page.waitForTimeout(2000);
    }
    const out = await page.evaluate(async (cards) => {
      const f = window.__feed;
      const imgs = [];
      for (const it of f.store.items.slice(0, cards)) {
        const bm = await createImageBitmap(await (await fetch(it.fast)).blob());
        const c = new OffscreenCanvas(bm.width, bm.height); const g = c.getContext("2d"); g.drawImage(bm, 0, 0);
        imgs.push({ w: bm.width, h: bm.height, d: Array.from(g.getImageData(0, 0, bm.width, bm.height).data) });
      }
      return { batch: f.status.batch, seeds: f.store.items.slice(0, cards).map((x) => x.seed), imgs };
    }, cards);
    await page.close();
    return out;
  };
  const a = await run(1);
  const b = await run(N);
  console.log(el(), "effective batch:", a.batch, "vs", b.batch, " seeds equal:", JSON.stringify(a.seeds) === JSON.stringify(b.seeds));
  let worst = 0;
  a.imgs.forEach((x, i) => {
    let mx = 0, sum = 0;
    for (let k = 0; k < x.d.length; k++) { const d = Math.abs(x.d[k] - b.imgs[i].d[k]); mx = Math.max(mx, d); sum += d; }
    console.log(`card ${i}: ${x.w}x${x.h}  max |Δ| = ${mx}  mean |Δ| = ${(sum / x.d.length).toFixed(4)} (8-bit levels)`);
    worst = Math.max(worst, mx);
  });
  console.log(worst <= 3 && b.batch === N ? "PARITY OK" : "PARITY FAILED");
  await browser.close();
  process.exit(worst <= 3 && b.batch === N ? 0 : 4);
} else {
  const page = await open(`backend=${backend}&model=${model}&precision=${prec}&feedprec=${prec}&lowmem=0&mem=3000`);
  await page.getByRole("button", { name: /Settings/ }).first().click();
  await page.getByRole("button", { name: /Benchmark batch sizes/ }).click();
  let last = "";
  for (;;) {
    const msg = await page.evaluate(() => [...document.querySelectorAll("section")].find((s) => /Feed inference/.test(s.textContent))?.innerText ?? "");
    const status = (msg.match(/(downloading|compiling|timing|reading|verifying)[^\n]*/) || [""])[0];
    if (status !== last) { console.log(el(), status); last = status; }
    if (/Best:/.test(msg)) { console.log("\n" + msg.slice(Math.max(0, msg.search(/batch size/i))).replace(/\n+/g, "\n")); break; }
    if (Date.now() - t0 > timeout) throw new Error("timeout");
    await page.waitForTimeout(3000);
  }
  await browser.close();
}
