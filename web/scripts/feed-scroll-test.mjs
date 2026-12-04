// Feed policy test: cards-per-screen for different window shapes, scroll → current screen generated first, prefetch ≤ 5 screens below.
import { createRequire } from "node:module";
const require = createRequire((process.env.PW_DIR ? process.env.PW_DIR + "/" : process.cwd() + "/") + "x.js");
const { chromium } = require("playwright-core");
const url = process.argv[2] || "http://localhost:4173";
const browser = await chromium.launch({ headless: true, args: ["--no-sandbox"] });
let fail = 0;
const check = (c, m) => { console.log(c ? "ok  " : "FAIL", m); if (!c) fail++; };
for (const [w, h] of [[390, 844], [820, 1180], [1280, 800], [1920, 1080], [2560, 1080]]) {
  const page = await browser.newPage({ viewport: { width: w, height: h } });
  await page.goto(`${url}/?backend=wasm&lowmem=1#feed`);
  await page.waitForFunction(() => window.__feed?.store.items.length > 0, null, { timeout: 60000 });
  await page.evaluate(() => window.__feed.engine.pause(true));
  const r = await page.evaluate(() => ({ g: window.__feed.geometry, n: window.__feed.store.items.length, h: window.__feed.layout.height }));
  console.log(`${w}x${h}: ${r.g.cols} cols × ${Math.round(r.g.perScreen / r.g.cols)} rows = ${r.g.perScreen} cards/screen, ${r.n} laid out, layout ${(r.h / h).toFixed(1)} screens`);
  check(r.h >= h * 6, `${w}x${h}: ≥6 screens of placeholders laid out`);
  await page.close();
}
// scroll behaviour on 1280x800
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
await page.goto(`${url}/?backend=wasm&precision=fp32&lowmem=1#feed`);
await page.waitForFunction(() => window.__feed?.engine?.ready, null, { timeout: 90000 });
await page.evaluate(() => window.__feed.engine.pause(true));
const n0 = await page.evaluate(() => window.__feed.store.items.length);
await page.waitForTimeout(3000); // let the in-flight image settle
await page.evaluate(() => window.__feed.engine.pause(true));
const before = await page.evaluate(() => window.__feed.store.items.filter((x) => x.state !== "queued").map((x) => x.id));
await page.evaluate(() => window.scrollTo(0, 5000));
await page.waitForTimeout(800);
const after = await page.evaluate(() => ({ n: window.__feed.store.items.length, h: window.__feed.layout.height, sy: scrollY, top: document.querySelector("[style*='height']")?.getBoundingClientRect().top + scrollY }));
check(after.n > n0, `scrolling appends screens (${n0} → ${after.n})`);
await page.evaluate(() => window.__feed.engine.pause(false));
await page.waitForTimeout(20000);
const pos = await page.evaluate((before) => {
  const f = window.__feed, pl = f.layout.pos, wrapTop = scrollY - (scrollY - 0);
  const rel = scrollY - (document.querySelector(".relative.mx-auto")?.getBoundingClientRect().top + scrollY);
  const done = f.store.items.filter((x) => x.state === "ready" || x.state === "sampling" || x.state === "decoding").filter((x) => !before.includes(x.id)).map((x) => ({ id: x.id, y: pl[x.id].y, bot: pl[x.id].y + pl[x.id].h }));
  return { rel, vh: innerHeight, done, ready: f.store.items.filter((x) => x.state === "ready").length };
}, before);
console.log("scroll rel", Math.round(pos.rel), "generated/active:", pos.done.length, "ids", pos.done.map((d) => d.id).join(","));
check(pos.done.length > 0, "something was generated after the scroll");
check(pos.done.every((d) => d.bot > pos.rel - pos.vh && d.y < pos.rel + pos.vh * 2 + 1), "wasm: only the current screen (+1 prefetch screen) was generated");
check(!pos.done.some((d) => d.y < pos.rel - pos.vh), "nothing far above the viewport was generated while scrolled away");
await browser.close();
process.exit(fail ? 1 : 0);
