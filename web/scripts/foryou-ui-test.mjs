// UI test of the like / dislike interactions and the evolving pose window (headless Chromium, no model needed:
// the cards are marked ready with a placeholder picture).
//   PW_DIR=/path/with/playwright-core ASSET_DIR=... node scripts/serve-local.mjs &   node scripts/foryou-ui-test.mjs [--url http://localhost:4173] [--shots dir]
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
const require = createRequire((process.env.PW_DIR ? process.env.PW_DIR + "/" : process.cwd() + "/") + "x.js");
const { chromium } = require("playwright-core");
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1]; };
const url = arg("url", "http://localhost:4173"), shots = arg("shots", "/tmp/shots");
mkdirSync(shots, { recursive: true });
let fails = 0;
const ok = (c, m) => { console.log(`${c ? "PASS" : "FAIL"}  ${m}`); if (!c) fails++; };

const browser = await chromium.launch({ headless: true, args: ["--no-sandbox"] });
for (const mobile of [false, true]) {
  const ctx = await browser.newContext(mobile ? { viewport: { width: 390, height: 780 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 } : { viewport: { width: 1280, height: 800 } });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => { console.log("[pageerror]", e.message); fails++; });
  console.log(`\n== ${mobile ? "mobile 390×780 (touch)" : "desktop 1280×800"}`);
  await page.goto(`${url}/?mask=1&backend=wasm&precision=fp32&lowmem=1#feed`, { waitUntil: "load" });
  await page.evaluate(() => localStorage.removeItem("legit.foryou.v1"));
  await page.reload({ waitUntil: "load" });
  await page.waitForFunction(() => window.__feed?.store?.flavor === "mask" && window.__feed.store.items.length > 6, null, { timeout: 60000 });
  // placeholders → "ready" pictures
  const makeReady = (n) => page.evaluate((n) => {
    const f = window.__feed; f.engine?.pause(true);
    const c = document.createElement("canvas"); c.width = 64; c.height = 96;
    f.store.items.slice(0, n).forEach((it, i) => {
      const g = c.getContext("2d"); g.fillStyle = `hsl(${(i * 47) % 360} 40% 35%)`; g.fillRect(0, 0, 64, 96);
      g.fillStyle = "#fff"; g.font = "16px sans-serif"; g.fillText(String(i), 24, 52);
      f.store.update(it.id, { state: "ready", fast: c.toDataURL() });
    });
  }, n);
  await makeReady(8);
  await page.waitForFunction(() => document.querySelectorAll('[role="button"][aria-label] img').length >= 6, null, { timeout: 30000 });
  await page.waitForTimeout(300);
  const card = (i) => page.locator('[role="button"][aria-label]').nth(i);
  const ratings = () => page.evaluate(() => window.__feed.store.items.slice(0, 10).map((i) => i.rating ?? 0));
  const stats = () => page.evaluate(() => window.__feed.taste.stats);

  // 1. long press → menu → like
  const box = await card(0).boundingBox();
  const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
  if (mobile) {
    // a real touch long-press through CDP
    const cdp = await ctx.newCDPSession(page);
    await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: cx, y: cy }] });
    await page.waitForTimeout(700);
    await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  } else {
    await page.mouse.move(cx, cy); await page.mouse.down(); await page.waitForTimeout(650); await page.mouse.up();
  }
  await page.waitForTimeout(200);
  ok(await card(0).getByText("Teach For you").count() > 0, "long-press opens the rate menu");
  ok(await page.locator('[role="dialog"]').count() === 0, "long-press does not open the viewer");
  await page.screenshot({ path: `${shots}/${mobile ? "m" : "d"}-menu.png` });
  await card(0).getByText("Teach For you").locator("..").locator('button[aria-label="like"]').click();
  await page.waitForTimeout(150);
  ok((await ratings())[0] === 1, "👍 in the menu likes the card");
  ok((await stats()).likes === 1, "taste model recorded the like");
  ok(await page.getByRole("status").count() > 0, "toast shown");

  // 2. dislike through the menu of another card (right-click on desktop, long-press on mobile)
  const b1 = await card(1).boundingBox();
  if (!mobile) { await page.mouse.click(b1.x + 20, b1.y + 60, { button: "right" }); }
  else {
    const cdp = await ctx.newCDPSession(page);
    await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: b1.x + b1.width / 2, y: b1.y + b1.height / 2 }] });
    await page.waitForTimeout(700); await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  }
  await page.waitForTimeout(150);
  ok(await card(1).getByText("Teach For you").count() > 0, `${mobile ? "long-press" : "right-click"} opens the menu on another card`);
  await card(1).getByText("Teach For you").locator("..").locator('button[aria-label="not for me"]').click();
  await page.waitForTimeout(150);
  ok((await ratings())[1] === -1, "👎 dislikes the card");

  // 3. tap closes the menu without opening
  const b2 = await card(2).boundingBox();
  if (!mobile) await page.mouse.click(b2.x + 20, b2.y + 60, { button: "right" });
  else { const cdp = await ctx.newCDPSession(page); await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: b2.x + 40, y: b2.y + 80 }] }); await page.waitForTimeout(700); await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] }); }
  await page.waitForTimeout(150);
  ok(await card(2).getByText("Teach For you").count() > 0, "menu on card 3");
  await page.keyboard.press("Escape");
  await page.waitForTimeout(150);
  ok(await card(2).getByText("Teach For you").count() === 0, "Escape closes the menu");

  // 4. open a card, rate in the viewer
  await card(3).click();
  await page.waitForSelector('[role="dialog"]');
  await page.waitForTimeout(250);
  await page.screenshot({ path: `${shots}/${mobile ? "m" : "d"}-viewer.png` });
  await page.locator('[role="dialog"] button[aria-label="like"]').first().click();
  await page.waitForTimeout(150);
  ok((await ratings())[3] === 1, "viewer 👍 likes the card");
  await page.locator('[role="dialog"] button[aria-label="like"]').first().click();
  await page.waitForTimeout(100);
  ok((await ratings())[3] === 0, "same verdict again takes it back");
  await page.keyboard.press("d");
  await page.waitForTimeout(100);
  ok((await ratings())[3] === -1, "key D = not for me");
  await page.keyboard.press("Escape");
  await page.waitForTimeout(250);

  // 5. For you adapts: queued cards are redrawn after a rating
  const before = await page.evaluate(() => window.__feed.store.items.slice(12, 30).map((i) => i.key).join());
  await page.evaluate(() => window.__feed.store.rate(4, 1));
  const after = await page.evaluate(() => window.__feed.store.items.slice(12, 30).map((i) => i.key).join());
  ok(before !== after, "queued cards are redrawn from the updated taste model");
  ok(await page.evaluate(() => window.__feed.store.items.slice(0, 8).every((i) => i.state === "ready")), "cards that already have a picture are untouched");

  // 6. taste popover
  await page.getByText("🎯 Taste").first().click();
  await page.waitForTimeout(200);
  ok(await page.getByText("Your taste").count() > 0, "taste popover opens");
  await page.screenshot({ path: `${shots}/${mobile ? "m" : "d"}-taste.png` });
  await page.getByText("🎯 Taste").first().click();

  // 7. evolving poses: scroll far down, early and late cards share no pose
  for (let k = 0; k < 14; k++) { await page.evaluate(() => window.scrollBy(0, window.innerHeight * 3)); await page.waitForTimeout(350); }
  const info = await page.evaluate(() => {
    const it = window.__feed.store.items, sig = (x) => x.maskSpec ? `${x.maskSpec.pose}|${x.maskSpec.yaw}|${x.maskSpec.pitch}|${x.maskSpec.jitter ?? 0}` : "";
    const A = new Set(it.slice(0, 18).map(sig)), n = it.length, B = new Set(it.slice(n - 18).map(sig));
    return { n, shared: [...A].filter((k) => B.has(k)).length, a: A.size, b: B.size, head: window.__feed.poseHead };
  });
  console.log("      ", JSON.stringify(info));
  ok(info.n > 60, `endless: ${info.n} cards laid out after scrolling`);
  ok(info.shared === 0 && info.a >= 3 && info.b >= 3, "first and last cards of the feed share no pose (old poses retired, new ones introduced)");
  await ctx.close();
}
await browser.close();
console.log(fails ? `\n${fails} FAILED` : "\nall passed");
process.exit(fails ? 1 : 0);
