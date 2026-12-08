// Regression test for src/lib/download.ts – the resumable multi-source downloader.
//
//   node scripts/download-test.mjs
//
// Bug it guards against: the progress bar climbed to ~15 % and then kept falling back to it (failed pieces were rolled back and
// restarted from byte 0, workers of an abandoned source kept reporting, a source switch threw every received byte away).
// A mock "fetch" misbehaves in the ways real ghproxy mirrors do; every scenario must finish with the right bytes and
// – where no hash mismatch forces a real reset – a progress counter that never decreases.
import { build } from "esbuild";
import { createHash, randomBytes } from "node:crypto";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, join } from "node:path";
import { tmpdir } from "node:os";

const here = dirname(fileURLToPath(import.meta.url));
const out = join(tmpdir(), `dl-test-${process.pid}.mjs`);
await build({ entryPoints: [join(here, "../src/lib/download.ts")], bundle: true, format: "esm", platform: "node", outfile: out, logLevel: "silent" });
const { downloadVerified } = await import(pathToFileURL(out).href);

const MiB = 1024 * 1024;
const TOTAL = 20 * MiB + 12345; // not a multiple of the piece size on purpose
const DATA = randomBytes(TOTAL);
const SHA = createHash("sha256").update(DATA).digest("hex");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const abortErr = () => Object.assign(new Error("aborted"), { name: "AbortError" });

/** behaviours: cut | stall | throttle | bad | norange | dead | deadAfter:N | slow */
function makeFetch(behaviour, stats) {
  let inflight = 0, count = 0;
  return async (url, init = {}) => {
    const sig = init.signal;
    const n = ++count; stats.requests++;
    if (sig?.aborted) throw abortErr();
    const m = /bytes=(\d+)-(\d+)/.exec(init.headers?.Range ?? "");
    const [kind, arg] = behaviour.split(":");
    if (kind === "dead") return new Response("boom", { status: 500 });
    if (kind === "deadAfter" && n > Number(arg)) return new Response("boom", { status: 500 });
    if (kind === "missing") return new Response("nope", { status: 404 });
    let a = 0, b = TOTAL - 1;
    if (m && kind !== "norange") { a = Number(m[1]); b = Number(m[2]); }
    stats.ranges.push([a, b]);
    if (kind === "throttle") {
      if (inflight >= 2) return new Response("slow down", { status: 429 });
    }
    let slice = DATA.subarray(a, b + 1);
    if (kind === "bad") { slice = Buffer.from(slice); slice[7] ^= 0xff; }
    const headers = m && kind !== "norange" ? { "content-range": `bytes ${a}-${b}/${TOTAL}` } : {};
    const status = m && kind !== "norange" ? 206 : 200;
    inflight++;
    const CH = 256 * 1024;
    let pos = 0, sent = 0;
    const body = new ReadableStream({
      async pull(ctrl) {
        try {
          if (sig?.aborted) throw abortErr();
          if (kind === "stall" && n % 3 === 0 && sent >= 300 * 1024) await new Promise((_, rej) => sig?.addEventListener("abort", () => rej(abortErr())));
          if (kind === "cut" && sent >= 3.2 * MiB / 4) throw new Error("connection reset"); // every request dies after ~0.8 MiB
          if (kind === "slow") await sleep(2);
          if (pos >= slice.length) { inflight--; ctrl.close(); return; }
          const piece = slice.subarray(pos, Math.min(pos + CH, slice.length));
          pos += piece.length; sent += piece.length;
          ctrl.enqueue(new Uint8Array(piece));
        } catch (e) { inflight--; ctrl.error(e); }
      },
      cancel() { inflight--; },
    });
    return new Response(body, { status, headers });
  };
}

let failures = 0;
async function scenario(title, sources, { expectMonotonic = true, check, opts = {} } = {}) {
  const stats = { per: {} };
  const fetchers = new Map();
  const seen = [];
  let last = -1, regress = 0, maxLoaded = 0;
  const t0 = Date.now();
  let res, err;
  try {
    res = await downloadVerified({
      name: "mock.tflite", total: TOTAL, sha256: SHA,
      sources: () => sources.map((b, i) => ({ label: `${b}#${i}`, url: `mock://${i}/${b}` })),
      fetchImpl: (url, init) => {
        let f = fetchers.get(url);
        if (!f) { const st = (stats.per[url] = { requests: 0, ranges: [] }); f = makeFetch(url.split("/").pop(), st); fetchers.set(url, f); }
        return f(url, init);
      },
      pieceSize: 1 * MiB, parallel: 4, stallMs: 250, backoffMs: 5, roundPauseMs: 10, maxStrikes: 4, rounds: 2, ...opts,
      onProgress: (i) => {
        seen.push(i.loaded);
        if (i.loaded < last) regress++;
        last = i.loaded; maxLoaded = Math.max(maxLoaded, i.loaded);
      },
    });
  } catch (e) { err = e; }
  const okBytes = res && Buffer.compare(Buffer.from(res), DATA) === 0;
  const problems = [];
  if (!okBytes) problems.push(err ? `failed: ${err.message}` : "bytes differ");
  if (expectMonotonic && regress) problems.push(`progress went backwards ${regress}×`);
  if (check) problems.push(...(check({ stats, seen, maxLoaded }) ?? []));
  const pct = (maxLoaded / TOTAL * 100).toFixed(0);
  console.log(`${problems.length ? "FAIL" : "ok  "} ${title}  (${Date.now() - t0} ms, ${seen.length} progress events, peak ${pct}%)${problems.length ? "\n      - " + problems.join("\n      - ") : ""}`);
  if (problems.length) failures++;
}

await scenario("healthy source", ["good"]);
await scenario("every request is cut after ~0.8 MiB (resume, never restart)", ["cut"], {
  check: ({ stats }) => {
    // 21 pieces of 1 MiB; each needs at most 2 requests when resuming. Restarting from zero would loop forever (strikes).
    const n = Object.values(stats.per ?? {}).reduce((s, v) => s + v.requests, 0);
    return n > 120 ? [`too many requests: ${n}`] : [];
  },
});
await scenario("one in three requests stalls", ["stall"]);
await scenario("server answers 429 above 2 connections (concurrency adapts)", ["throttle"]);
await scenario("slow stream", ["slow"]);
await scenario("source without Range support falls back to a single stream", ["norange"]);
await scenario("404 on the first source → next source", ["missing", "good"]);
await scenario("source dies after 10 requests → next source resumes (bytes are kept)", ["deadAfter:10", "good"], {
  check: ({ stats }) => {
    const per = Object.entries(stats.per ?? {});
    const second = per.find(([u]) => u.startsWith("mock://1/"));
    if (!second) return ["second source never used"];
    const fetched = second[1].ranges.reduce((s, [a, b]) => s + (b - a + 1), 0);
    // first source delivered 10 pieces (≈10 MiB) before dying – the second must only fetch the rest
    return fetched > TOTAL - 8 * MiB ? [`second source re-downloaded too much: ${(fetched / MiB).toFixed(1)} MiB`] : [];
  },
});
await scenario("first source dead, second cut-prone, third fine", ["dead", "cut", "good"]);
await scenario("source serving wrong bytes → hash mismatch → next source (progress may restart)", ["bad", "good"], { expectMonotonic: false });

rmSyncSafe(out);
function rmSyncSafe(p) { import("node:fs").then((fs) => fs.rmSync(p, { force: true })); }
if (failures) { console.error(`\n${failures} scenario(s) failed`); process.exit(1); }
console.log("\nall download scenarios passed");
