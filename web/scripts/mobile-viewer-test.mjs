// Mobile feed/viewer interaction test (headless Chromium, 390×844 touch): opens a card, swipes, back button, "Studio" button.
// The models are not needed: finished cards are faked through window.__feed.   PW_DIR=<dir with node_modules/playwright-core>
import { createRequire } from "node:module";
const require = createRequire((process.env.PW_DIR || process.cwd()) + "/");
const { chromium } = require("playwright-core");
import { mkdirSync } from "node:fs";
const URL0 = process.env.URL0 || "http://localhost:4173/";
const shots = process.env.SHOTS || "/tmp/shots";
mkdirSync(shots, { recursive: true });
let fails = 0;
const ok = (c, m) => { console.log(c ? "PASS" : "FAIL", m); if (!c) fails++; };

const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 });
const page = await ctx.newPage();
page.on("pageerror", (e) => { console.log("pageerror", e.message); fails++; });
await page.goto(URL0 + "#feed");
await page.waitForFunction(() => window.__feed?.store?.items?.length >= 4, null, { timeout: 20000 });

// fake four finished cards (a gradient picture each)
await page.evaluate(() => {
  const mk = (h) => { const c = document.createElement("canvas"); c.width = 192; c.height = 288; const g = c.getContext("2d"); const gr = g.createLinearGradient(0, 0, 192, 288); gr.addColorStop(0, `hsl(${h},80%,60%)`); gr.addColorStop(1, `hsl(${h + 60},70%,25%)`); g.fillStyle = gr; g.fillRect(0, 0, 192, 288); g.fillStyle = "#fff"; g.font = "bold 90px sans-serif"; g.fillText(String(h / 60), 70, 170); return c.toDataURL("image/jpeg"); };
  const { store } = window.__feed;
  for (let i = 0; i < 4; i++) store.update(i, { state: "ready", fast: mk(i * 60), readyAt: performance.now() - 5000 });
});
await page.waitForTimeout(500);
const hist0 = await page.evaluate(() => history.length);
await page.locator("button[aria-label]:not([disabled])").filter({ hasNot: page.locator("svg") }).nth(0).evaluate((b) => b.closest("div.relative")); // sanity: cards exist
await page.evaluate(() => [...document.querySelectorAll("button.group")][0].click());
await page.waitForSelector('[role="dialog"]');
await page.waitForTimeout(400);
await page.screenshot({ path: `${shots}/viewer-mobile-open.png` });
ok(await page.evaluate(() => history.state?.legitViewer === true && history.length === 1 + 0 + (history.length - 1)), "viewer pushed a history entry");
ok(await page.evaluate((h) => history.length === h + 1, hist0), "history grew by exactly one entry");

const box = await page.locator(".viewer-img").boundingBox();
ok(box && Math.abs(box.height / box.width - 1.5) < 0.02, `image keeps 2:3 (${Math.round(box.width)}×${Math.round(box.height)})`);
ok(box.y >= 0 && box.y + box.height <= 844 - 60, "image clears the bottom bar");

const label0 = await page.evaluate(() => document.querySelector('[role="dialog"]').getAttribute("aria-label"));
// swipe left with synthetic touch pointers
const swipe = (dx, dy = 0) => page.evaluate(({ dx, dy }) => {
  const el = document.querySelector(".viewer-img").parentElement;
  const r = el.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
  const ev = (t, ox, oy) => el.dispatchEvent(new PointerEvent(t, { pointerType: "touch", pointerId: 7, isPrimary: true, clientX: x + ox, clientY: y + oy, bubbles: true }));
  ev("pointerdown", 0, 0); ev("pointermove", dx / 2, dy / 2); ev("pointermove", dx, dy); ev("pointerup", dx, dy);
  return el.style.transition;
}, { dx, dy });
const tr = await swipe(-140);
await page.waitForTimeout(30);
const snapTr = await page.evaluate(() => document.querySelector(".viewer-img").parentElement.style.transition);
ok(tr === "none" || snapTr === "none", `after a swipe the drag offset resets instantly (transition: ${snapTr})`);
await page.waitForTimeout(500);
await page.screenshot({ path: `${shots}/viewer-mobile-next.png` });
const label1 = await page.evaluate(() => document.querySelector('[role="dialog"]').getAttribute("aria-label"));
const img1 = await page.evaluate(() => document.querySelector(".viewer-img img")?.src.slice(-40));
ok(await page.evaluate(() => !!document.querySelector('[role="dialog"]')), "viewer still open after the swipe");
ok(await page.evaluate(() => history.length) === hist0 + 1, "swiping does not add history entries");
console.log("labels", label0, "→", label1, img1);
await page.waitForTimeout(800);
ok(await page.evaluate(() => document.querySelectorAll(".viewer-img img").length) === 1, "no stacked crossfade layers");

// small drag must spring back and not navigate
await swipe(-20);
await page.waitForTimeout(400);
ok(await page.evaluate(() => !!document.querySelector('[role="dialog"]')), "short drag keeps the viewer open");

// swipe down closes
await swipe(0, 220);
await page.waitForTimeout(500);
ok(await page.evaluate(() => !document.querySelector('[role="dialog"]')), "swipe down closes the viewer");
ok(await page.evaluate((h) => history.length === h + 1 || history.length === h, hist0) && (await page.evaluate(() => location.hash)) === "#feed", "still on #feed after closing");

// back button closes the viewer (not the app)
await page.evaluate(() => [...document.querySelectorAll("button.group")][1].click());
await page.waitForSelector('[role="dialog"]');
await page.waitForTimeout(200);
await page.goBack();
await page.waitForTimeout(500);
ok(await page.evaluate(() => !document.querySelector('[role="dialog"]')), "browser back closes the viewer");
ok(await page.evaluate(() => location.hash) === "#feed" && await page.evaluate(() => !!document.querySelector(".sticky")), "…and stays in the feed");

// "Studio" from the viewer: URL must follow the tab
await page.evaluate(() => [...document.querySelectorAll("button.group")][2].click());
await page.waitForSelector('[role="dialog"]');
await page.waitForTimeout(200);
await page.getByRole("button", { name: "Studio", exact: true }).last().click();
await page.waitForTimeout(700);
const studio = await page.evaluate(() => ({ hash: location.hash, attrs: /Attributes/.test(document.body.textContent), dlg: !!document.querySelector('[role="dialog"]') }));
console.log(studio);
ok(studio.attrs && !studio.dlg, "Edit in Studio switches tab and closes the viewer");
ok(studio.hash === "", "URL hash follows the tab (no stale #feed)");
await page.screenshot({ path: `${shots}/viewer-mobile-studio.png` });

await browser.close();
console.log(fails ? `${fails} FAILED` : "ALL OK");
process.exit(fails ? 1 : 0);
