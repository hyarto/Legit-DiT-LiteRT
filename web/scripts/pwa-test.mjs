// PWA smoke test (headless Chromium): service worker installs, the shell is cached, the app reloads while offline,
// the manifest/icons are valid.  Needs `npm run build` first and playwright-core (PW_DIR=<dir containing node_modules/playwright-core>).
//   ASSET_DIR=/dir/with/manifest.json+attributes.json node scripts/serve-local.mjs &   PW_DIR=/tmp/pw node scripts/pwa-test.mjs
import { createRequire } from "node:module";
const require = createRequire((process.env.PW_DIR || process.cwd()) + "/");
const { chromium } = require("playwright-core");
const URL0 = process.env.URL0 || "http://localhost:4173/";
const shots = process.env.SHOTS || "/tmp/shots";
import { mkdirSync } from "node:fs";
mkdirSync(shots, { recursive: true });

let fails = 0;
const ok = (c, m) => { console.log(c ? "PASS" : "FAIL", m); if (!c) fails++; };

const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 });
const page = await ctx.newPage();
page.on("pageerror", (e) => console.log("pageerror", e.message));
await page.goto(URL0 + "#feed");
await page.waitForFunction(() => navigator.serviceWorker?.controller || false, null, { timeout: 15000 }).catch(() => {});
await page.waitForFunction(async () => { const c = await caches.open("legit-shell-v1"); return (await c.keys()).length >= 6; }, null, { timeout: 15000 }).catch(() => {});
const info = await page.evaluate(async () => {
  const c = await caches.open("legit-shell-v1");
  const keys = (await c.keys()).map((r) => new URL(r.url).pathname);
  return { controlled: !!navigator.serviceWorker.controller, keys };
});
console.log(info);
ok(info.controlled, "service worker controls the page");
ok(info.keys.includes("/") && info.keys.some((k) => k.startsWith("/assets/") && k.endsWith(".js")) && info.keys.some((k) => k.endsWith(".css")), "shell (index + js + css) cached");
ok(info.keys.includes("/icons/icon-512.png") && info.keys.includes("/manifest.webmanifest"), "icons + manifest cached");

const mf = await page.evaluate(async () => { const r = await fetch("/manifest.webmanifest"); return r.json(); });
ok(mf.display === "standalone" && mf.icons.some((i) => i.purpose === "maskable"), "manifest: standalone + maskable icon");
for (const i of mf.icons) { const s = await page.evaluate(async (u) => (await fetch("/" + u)).status, i.src); ok(s === 200, `icon ${i.src} → ${s}`); }
const meta = await page.evaluate(() => ({ vp: document.querySelector('meta[name=viewport]').content, link: !!document.querySelector('link[rel=manifest]'), theme: document.querySelector('meta[name=theme-color]').content }));
ok(/viewport-fit=cover/.test(meta.vp) && meta.link, "viewport-fit=cover + manifest link");

await page.waitForTimeout(2500);
await page.screenshot({ path: `${shots}/pwa-online-feed.png` });

// ---- offline reload
await ctx.setOffline(true);
await page.reload();
await page.waitForSelector("h1", { timeout: 15000 }).catch(() => {});
const off = await page.evaluate(() => ({ h1: document.querySelector("h1")?.textContent, title: document.title, hash: location.hash, body: document.body.innerText.slice(0, 200) }));
console.log(off);
ok(/Legit-DiT/.test(off.h1 || ""), "app shell renders offline");
await page.waitForTimeout(2500);
const offState = await page.evaluate(() => ({ chips: [...document.querySelectorAll("button,span")].some((e) => e.textContent?.trim() === "offline"), boot: document.body.innerText.includes("Could not load manifest") }));
ok(offState.chips, "offline pill shown");
ok(!offState.boot, "manifest/attributes come from the on-device copy (no boot error)");
await page.screenshot({ path: `${shots}/pwa-offline-feed.png` });

// settings sheet
await ctx.setOffline(false);
await page.click('button[aria-label^="Settings"]');
await page.waitForTimeout(600);
await page.screenshot({ path: `${shots}/pwa-settings.png` });
const st = await page.evaluate(() => /app & offline/i.test(document.body.textContent) && /save feed essentials|feed essentials saved/i.test(document.body.textContent));
ok(st, "Settings → App & offline lists the models");

await browser.close();
console.log(fails ? `${fails} FAILED` : "ALL OK");
process.exit(fails ? 1 : 0);
