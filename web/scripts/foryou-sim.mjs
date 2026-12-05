// Offline check of the two feed features (no browser, no models):
//   node scripts/foryou-sim.mjs [--vocab attributes-maskrefine.json] [--flavor mask|refine|plain]
//  1. the evolving pose window: which pose entries a long mask-guided feed uses, and how fast they turn over
//  2. the For-you taste model: a simulated user with a hidden taste (pair combinations) rates cards; the share of
//     cards they like should climb well above the random baseline
import { build } from "esbuild";
import { readFileSync, mkdirSync } from "node:fs";
import { pathToFileURL } from "node:url";
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1]; };
mkdirSync("/tmp/foryou-sim", { recursive: true });
await build({ entryPoints: ["src/lib/feed.ts", "src/lib/foryou.ts", "src/lib/posestream.ts"], bundle: true, format: "esm", platform: "node", outdir: "/tmp/foryou-sim", splitting: true, logLevel: "error", define: { "import.meta.env": "{}" } });
const feed = await import(pathToFileURL("/tmp/foryou-sim/feed.js"));
const fy = await import(pathToFileURL("/tmp/foryou-sim/foryou.js"));
const ps = await import(pathToFileURL("/tmp/foryou-sim/posestream.js"));
const vocab = JSON.parse(readFileSync(arg("vocab", process.env.VOCAB ?? "/tmp/voc/attributes-maskrefine.json"), "utf8"));
const flavor = arg("flavor", "mask");

// ---------------------------------------------------------------- 1. pose window
{
  const seed = 12345, used = new Map();
  const t0 = performance.now();
  const N = 240;
  const store = new feed.FeedStore(vocab, seed, "mix", flavor);
  store.append(N);
  const ms = performance.now() - t0;
  const rows = [];
  store.items.forEach((it, i) => {
    if (!it.maskSpec) return;
    const head = ps.poseHead(i);
    const k = [...Array(ps.POSE_WINDOW)].map((_, a) => ps.poseEntry(seed, head - a)).findIndex((e) => e.pose === it.maskSpec.pose && e.yaw === it.maskSpec.yaw && e.pitch === it.maskSpec.pitch && (e.jitter ?? 0) === (it.maskSpec.jitter ?? 0));
    rows.push({ i, age: k });
    used.set(`${it.maskSpec.pose}|${it.maskSpec.yaw}|${it.maskSpec.pitch}|${it.maskSpec.jitter ?? 0}`, (used.get(`${it.maskSpec.pose}|${it.maskSpec.yaw}|${it.maskSpec.pitch}|${it.maskSpec.jitter ?? 0}`) ?? 0) + 1);
  });
  console.log(`1. pose window  (${flavor}): ${N} cards in ${ms.toFixed(0)} ms (${(ms / N).toFixed(1)} ms/card incl. silhouettes)`);
  if (rows.length) {
    console.log(`   cards whose pose is outside the live window: ${rows.filter((r) => r.age < 0).length} (fallbacks when a pose is invalid for the build/shoe)`);
    const seg = (a, b) => { const s = new Set(); store.items.slice(a, b).forEach((it) => s.add(`${it.maskSpec.pose}|${it.maskSpec.yaw}|${it.maskSpec.pitch}|${it.maskSpec.jitter ?? 0}`)); return s; };
    const A = seg(0, 30), B = seg(60, 90), C = seg(210, 240);
    const overlap = (x, y) => [...x].filter((k) => y.has(k)).length;
    console.log(`   distinct poses: cards 0-29: ${A.size}, 60-89: ${B.size}, 210-239: ${C.size}; shared 0-29 ∩ 60-89: ${overlap(A, B)}, 0-29 ∩ 210-239: ${overlap(A, C)}, 60-89 ∩ 210-239: ${overlap(B, C)}`);
    console.log(`   distinct poses over the whole feed: ${used.size}`);
  }
}

// ---------------------------------------------------------------- 2. taste model
{
  const L = (it, f) => it.labels.global[f] ?? it.labels.local[f];
  // hidden taste = combinations
  const hidden = (it) => {
    const col = L(it, "garment_color"), shoe = L(it, "shoe_type"), sty = L(it, "style"), outfit = L(it, "outfit");
    let p = 0.05;
    if (col === "black" && /boot|chelsea/.test(shoe ?? "")) p = 0.92;
    else if (/lolita|balletcore|cottage/.test(sty ?? "") && (L(it, "hosiery_type") === "knee_high" || L(it, "hosiery_type") === "thigh_high")) p = 0.85;
    else if (outfit === "shorts" && L(it, "shoe_color") === "white") p = 0.6;
    return p;
  };
  let seed = 7;
  const rng = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const run = (personal) => {
    fy.taste.reset();
    fy.taste.setEnabled(personal);
    const st = new feed.FeedStore(vocab, 999, "mix", flavor === "mask" ? "refine" : flavor); // silhouettes not needed here
    const out = []; let likes = 0;
    const B = 25;
    for (let b = 0; b < 12; b++) {
      st.append(B);
      let l = 0, shown = 0;
      for (let i = st.items.length - B; i < st.items.length; i++) {
        const it = st.items[i];
        const p = hidden(it);
        shown++; if (rng() < p) l++;
        // user rates ~55 % of the cards: like when they like it, dislike when not
        if (rng() < 0.55) st.rate(it.id, rng() < p ? 1 : -1);
      }
      out.push(l / shown);
    }
    return out;
  };
  const base = run(false), pers = run(true);
  const avg = (a, from, to) => a.slice(from, to).reduce((x, y) => x + y, 0) / (to - from);
  const fmt = (a) => a.map((x) => (x * 100).toFixed(0).padStart(3)).join(" ");
  console.log(`2. taste model (like-rate per batch of 25 cards, %; hidden taste = black+boot / lolita+knee-high / white-shoe shorts)`);
  console.log(`   no personalisation: ${fmt(base)}   mean ${(avg(base, 0, 12) * 100).toFixed(0)}%`);
  console.log(`   For you           : ${fmt(pers)}   mean ${(avg(pers, 0, 12) * 100).toFixed(0)}%, last 6 batches ${(avg(pers, 6, 12) * 100).toFixed(0)}%`);
  fy.taste.setEnabled(true);
  console.log("   learned likes   :", fy.taste.top("like", 5).map((t) => `${t.label} (${t.w.toFixed(2)})`).join("; "));
  console.log("   learned dislikes:", fy.taste.top("dislike", 4).map((t) => `${t.label} (${t.w.toFixed(2)})`).join("; "));
}
