// Unit test for lib/scrollActivity.ts (bundled with esbuild, run against jsdom): scroll / wheel / touch-drag / keys → hold, idle callback once.
//   PW_DIR=<dir with jsdom installed> node scripts/scroll-activity-test.mjs
import { createRequire } from "node:module";
import { build } from "esbuild";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
const req = createRequire((process.env.PW_DIR ? process.env.PW_DIR + "/" : process.cwd() + "/") + "x.js");
const { JSDOM } = req("jsdom");
const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const out = await build({ entryPoints: [resolve(root, "src/lib/scrollActivity.ts")], bundle: true, format: "esm", write: false });
const dom = new JSDOM("<!doctype html><body><div id=strip></div></body>", { pretendToBeVisual: true });
for (const k of ["window", "document"]) Object.defineProperty(globalThis, k, { value: dom.window[k], configurable: true });
const mod = await import("data:text/javascript;base64," + Buffer.from(out.outputFiles[0].text).toString("base64"));
const { isScrolling, onScrollIdle, IDLE_MS } = mod;
const w = dom.window, sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fail = 0, idle = 0;
const check = (c, m) => { console.log(c ? "ok  " : "FAIL", m); if (!c) fail++; };
const off = onScrollIdle(() => idle++);
const touch = (type, x, y) => { const e = new w.Event(type, { bubbles: true }); e.touches = type === "touchend" ? [] : [{ clientX: x, clientY: y }]; w.dispatchEvent(e); };

check(!isScrolling(), "idle at start");
w.document.dispatchEvent(new w.Event("scroll")); // page scroll: target = document
check(isScrolling(), "page scroll → scrolling");
await sleep(IDLE_MS / 2); w.document.dispatchEvent(new w.Event("scroll"));
await sleep(IDLE_MS / 2 + 20);
check(isScrolling() && idle === 0, "continuous scroll events keep the hold, no idle callback yet");
await sleep(IDLE_MS + 60);
check(!isScrolling() && idle === 1, `idle after ${IDLE_MS} ms of calm, callback fired once (${idle})`);

w.document.getElementById("strip").dispatchEvent(new w.Event("scroll"));
check(!isScrolling(), "scroll of an inner element (chip strip) is ignored");

w.dispatchEvent(new w.Event("wheel")); check(isScrolling(), "wheel → scrolling");
await sleep(IDLE_MS + 60); check(!isScrolling() && idle === 2, "wheel → idle again");

touch("touchstart", 100, 100); touch("touchmove", 102, 103);
await sleep(IDLE_MS + 60);
check(!isScrolling(), "tap / long-press jitter (<6px) is not a drag");
touch("touchmove", 100, 160);
await sleep(IDLE_MS + 100);
check(isScrolling() && idle === 2, "finger down and moved, then paused → hold stays while the finger is down");
touch("touchend");
check(isScrolling(), "finger lifted: momentum scroll may follow → still on hold");
await sleep(IDLE_MS + 100); check(!isScrolling() && idle === 3, "…idle once the momentum has stopped");

const key = (k, t = w.document) => t.dispatchEvent(new w.KeyboardEvent("keydown", { key: k, bubbles: true }));
key("PageDown"); check(isScrolling(), "PageDown → scrolling");
await sleep(IDLE_MS + 60);
const inp = w.document.createElement("input"); w.document.body.appendChild(inp); key(" ", inp);
check(!isScrolling(), "space typed in an input is not scrolling");
off(); w.document.dispatchEvent(new w.Event("scroll")); await sleep(IDLE_MS + 60);
check(idle === 4 || idle === 3, "unsubscribed listener is no longer called");
process.exit(fail ? 1 : 0);
