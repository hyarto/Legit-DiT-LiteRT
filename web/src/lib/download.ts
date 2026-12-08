/**
 * Resumable, verified, multi-source file download (no browser-only / build-time dependencies, so it is unit-testable in Node).
 *
 * Design rules (they exist because of a real bug: progress used to climb to ~15 % and then keep falling back to it):
 *
 *  1. Progress never goes backwards.  A piece that fails half-way keeps the bytes it already received and the retry resumes at
 *     `bytes=<start+got>-<end>` – nothing is subtracted from the counter and nothing is downloaded twice.
 *  2. The buffer and the per-piece "bytes received" table outlive a source: when a mirror gives up, the next source continues with
 *     the remaining pieces instead of starting again from zero.  The final sha256 guards against a mirror that served wrong bytes
 *     (on a mismatch everything is dropped and the counter really restarts).
 *  3. Before a source is abandoned, all of its workers are aborted *and awaited* – no zombie worker keeps writing / reporting.
 *  4. Concurrency adapts: every failure halves the number of parallel connections (a throttling mirror usually tolerates 1–2),
 *     a streak of good pieces raises it again.  Only failures that made no progress count towards giving a source up.
 *  5. Several callers asking for the same file share one download (see `loadWeights` in assets.ts) so their progress cannot interleave.
 */

export interface DlInfo { loaded: number; total: number; phase: "download" | "verify"; /** transient status ("retrying …") */ note?: string }
export interface DlSource { label: string; url: string }

export interface DlOptions {
  name: string;
  total: number;
  sha256: string;
  /** called once per round; sources are tried in the order they are yielded (may be lazy) */
  sources: () => AsyncIterable<DlSource> | Iterable<DlSource>;
  onProgress?: (i: DlInfo) => void;
  onSource?: (label: string) => void;
  /** test hooks */
  fetchImpl?: typeof fetch;
  pieceSize?: number;
  parallel?: number;
  stallMs?: number;
  /** consecutive no-progress failures before a source is abandoned */
  maxStrikes?: number;
  /** how many times the whole source list is walked through (the bytes are kept between rounds) */
  rounds?: number;
  roundPauseMs?: number;
  backoffMs?: number;
  verify?: (buf: Uint8Array) => Promise<string>;
  /** key of the partial-download store (default: sha256) – bytes received by a failed call are picked up by the next call with the same key */
  partialKey?: string;
}

const MiB = 1024 * 1024;
const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

class HttpError extends Error {
  constructor(public status: number, msg?: string) { super(msg ?? `HTTP ${status}`); }
}
/** the file is simply not there / not allowed on this source – retrying cannot help */
const isFatalStatus = (s: number) => s === 404 || s === 401 || s === 403 || s === 410;

export async function sha256Hex(buf: Uint8Array): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", buf as BufferSource);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * What a download has received so far – survives a failed call.  Without this, every layer above (engine retry button, the
 * "WebGPU failed → Wasm" fallback, a second `loadWeights` after an error …) started a brand-new download at 0 %, which is exactly
 * the "bar climbs to ~15 % and falls back" symptom.  Entries are dropped on success; at most MAX_PARTIALS are kept (LRU).
 */
interface Partial { buf: Uint8Array; got: Float64Array; total: number; piece: number }
const partials = new Map<string, Partial>();
const MAX_PARTIALS = 2;
const MAX_PARTIAL_BYTES = 600 * MiB; // memory guard: failed downloads of several big files must not pile up on the heap

/** bytes already stored for `key` (0 if none) – lets callers show the real starting point of a resumed download */
export function partialBytes(key: string): number {
  const p = partials.get(key);
  return p ? p.got.reduce((s, v) => s + v, 0) : 0;
}
export function dropPartial(key?: string) { if (key === undefined) partials.clear(); else partials.delete(key); }

export async function downloadVerified(o: DlOptions): Promise<Uint8Array> {
  const f = o.fetchImpl ?? fetch.bind(globalThis);
  const total = o.total;
  const PIECE = o.pieceSize ?? 8 * MiB;
  const PARALLEL = o.parallel ?? 4;
  const STALL = o.stallMs ?? 20_000;
  const MAX_STRIKES = o.maxStrikes ?? 6;
  const ROUNDS = o.rounds ?? 2;
  const BACKOFF = o.backoffMs ?? 300;
  const digest = o.verify ?? sha256Hex;

  const nPieces = Math.max(1, Math.ceil(total / PIECE));
  const pkey = o.partialKey ?? o.sha256;
  let part = partials.get(pkey);
  if (!part || part.total !== total || part.piece !== PIECE) {
    part = { buf: new Uint8Array(total), got: new Float64Array(nPieces), total, piece: PIECE };
  }
  partials.delete(pkey); partials.set(pkey, part); // most recently used last
  const held = () => { let n = 0; for (const v of partials.values()) n += v.total; return n; };
  while (partials.size > 1 && (partials.size > MAX_PARTIALS || held() > MAX_PARTIAL_BYTES)) partials.delete(partials.keys().next().value as string);
  const buf = part.buf;
  const got = part.got; // bytes of piece i already stored in buf (contiguous from the piece start)
  const plen = (i: number) => Math.min(PIECE, total - i * PIECE);
  let loaded = 0;
  for (let i = 0; i < nPieces; i++) loaded += got[i];
  let shown = loaded; // high-water mark: what the UI is shown never decreases (until a hash mismatch really resets everything)
  let note: string | undefined;
  let lastEmit = 0;
  const contrib = new Set<string>(); // sources that delivered bytes since the last (re)start – blamed on a hash mismatch
  const banned = new Set<string>();  // sources that served wrong bytes on their own – not used again in this call

  const emit = (phase: "download" | "verify" = "download", force = false) => {
    shown = Math.max(shown, loaded);
    const now = Date.now();
    if (!force && now - lastEmit < 80) return;
    lastEmit = now;
    o.onProgress?.({ loaded: shown, total, phase, note });
  };
  const resetAll = (why?: string) => { got.fill(0); loaded = 0; shown = 0; note = why; emit("download", true); };
  const complete = () => { for (let i = 0; i < nPieces; i++) if (got[i] !== plen(i)) return false; return true; };
  const backoff = (strikes: number) => sleep(Math.min(BACKOFF * 13, BACKOFF * 2 ** Math.min(strikes, 4)));

  /** Read `res` into `sink`; abort `ac` (→ read rejects) if nothing arrives for STALL ms. */
  const pump = async (res: Response, ac: AbortController, sink: (v: Uint8Array) => void) => {
    const reader = res.body!.getReader();
    let timer = setTimeout(() => ac.abort(), STALL);
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        clearTimeout(timer); timer = setTimeout(() => ac.abort(), STALL);
        sink(value);
      }
    } finally { clearTimeout(timer); reader.cancel().catch(() => {}); }
  };

  /** Ranged download of every piece that is not complete yet.  Returns "ok" | "unsupported"; throws when the source gives up. */
  const ranged = async (src: DlSource): Promise<"ok" | "unsupported"> => {
    const pending: number[] = [];
    for (let i = 0; i < nPieces; i++) if (got[i] < plen(i)) pending.push(i);
    if (!pending.length) return "ok";

    const ac = new AbortController(); // whole-source abort
    let conc = Math.min(PARALLEL, pending.length);
    let active = 0, strikes = 0, okStreak = 0, unsupported = false, ok206 = false;
    let fatal: Error | null = null;
    const running = new Set<Promise<void>>();
    const fail = (e: Error) => { if (!fatal) fatal = e; ac.abort(); };

    /** one attempt at piece `i`, resuming where the previous one stopped; true = done with it (complete or source aborted) */
    const fetchPiece = async (i: number): Promise<boolean> => {
      const a = i * PIECE, b = a + plen(i) - 1;
      const start = a + got[i];
      const req = new AbortController(); // this request only (stall timer or source abort)
      const onAbort = () => req.abort();
      ac.signal.addEventListener("abort", onAbort);
      let progressed = false;
      try {
        const res = await f(src.url, { headers: { Range: `bytes=${start}-${b}` }, signal: req.signal });
        if (res.status === 200) {
          res.body?.cancel().catch(() => {});
          // Only the very first answer of a source decides "no Range support".  A 200 after earlier 206s is a cache miss /
          // hiccup on the mirror: count it as a failed attempt and retry – never throw the received bytes away for it.
          if (!ok206) { unsupported = true; ac.abort(); return true; }
          throw new Error("mirror ignored the Range header");
        }
        if (isFatalStatus(res.status)) throw new HttpError(res.status);
        if (res.status !== 206 || !res.body) throw new HttpError(res.status);
        ok206 = true;
        const cr = res.headers.get("content-range");
        const m = cr && /bytes\s+(\d+)-(\d+)\//.exec(cr);
        if (m && Number(m[1]) !== start) throw new Error(`misaligned range (wanted ${start}, got ${m[1]})`);
        await pump(res, req, (v) => {
          if (a + got[i] + v.byteLength > b + 1) throw new Error("range overflow");
          buf.set(v, a + got[i]); got[i] += v.byteLength; loaded += v.byteLength;
          progressed = true; note = undefined; contrib.add(src.label); emit();
        });
        if (got[i] !== plen(i)) throw new Error(`short piece ${got[i]}/${plen(i)}`);
        strikes = 0;
        return true;
      } catch (e) {
        if (ac.signal.aborted) return true; // source cancelled (fatal / unsupported) – the main flow decides what happens
        if (e instanceof HttpError && isFatalStatus(e.status)) { fail(e); return true; }
        const msg = req.signal.aborted ? "stalled" : e instanceof Error ? e.message : String(e);
        if (progressed) strikes = 0; else strikes++;
        conc = Math.max(1, conc >> 1); okStreak = 0;
        note = `${src.label}: ${msg} – retrying (${Math.min(strikes, MAX_STRIKES)}/${MAX_STRIKES}), ${conc} connection${conc > 1 ? "s" : ""}`;
        emit("download", true);
        if (strikes >= MAX_STRIKES) fail(new Error(`Failed to download ${o.name} via ${src.label}: ${msg}`));
        return false;
      } finally { ac.signal.removeEventListener("abort", onAbort); }
    };

    const topUp = () => { for (let k = Math.min(conc - active, pending.length); k > 0; k--) spawn(); };

    const worker = async () => {
      let retired = false;
      try {
        for (;;) {
          if (ac.signal.aborted) return;
          if (active > conc) { active--; retired = true; return; } // surplus after a concurrency cut
          const i = pending.shift();
          if (i === undefined) return;
          if (await fetchPiece(i)) {
            if (got[i] < plen(i)) return; // source aborted mid-piece
            if (++okStreak >= 3 && conc < PARALLEL) { conc++; okStreak = 0; }
            topUp();
          } else {
            pending.unshift(i); // keeps its bytes; resumed by whoever picks it up
            await backoff(strikes);
          }
        }
      } finally { if (!retired) active--; }
    };
    const spawn = () => { active++; const p: Promise<void> = worker().finally(() => running.delete(p)); running.add(p); };

    // piece 0 alone first: it tells us whether the source honours Range at all (cheap to find out, nothing wasted)
    const first = pending.shift()!;
    while (!(await fetchPiece(first))) {
      if (fatal) break;
      await backoff(strikes);
    }
    if (!fatal && !unsupported && got[first] === plen(first)) {
      topUp();
      while (running.size) await Promise.allSettled([...running]);
    }
    if (unsupported) return "unsupported";
    if (fatal) throw fatal;
    if (!complete()) throw new Error(`${o.name}: incomplete after all pieces were fetched`);
    return "ok";
  };

  /**
   * Single-stream fallback for sources that ignore Range.  It has to read from byte 0, but it never throws away what is already
   * stored: a piece counts as received once the stream has passed its end, and a failed stream keeps those pieces.
   */
  const stream = async (src: DlSource) => {
    const ac = new AbortController();
    const res = await f(src.url, { signal: ac.signal });
    if (!res.ok || !res.body) throw new HttpError(res.status, `HTTP ${res.status}`);
    let off = 0, done = 0;
    try {
      await pump(res, ac, (v) => {
        if (off + v.byteLength > total) throw new Error(`${o.name}: larger than manifest says`);
        buf.set(v, off); off += v.byteLength; contrib.add(src.label); note = undefined;
        const upto = off === total ? nPieces : Math.floor(off / PIECE); // pieces the stream has fully passed
        while (done < upto) { got[done] = plen(done); done++; }
        let l = 0; for (let i = 0; i < nPieces; i++) l += got[i];
        loaded = l; emit();
      });
    } catch (e) { throw ac.signal.aborted ? new Error(`${o.name}: download stalled`) : e; }
    if (off !== total) throw new Error(`${o.name}: truncated download (${off}/${total} bytes)`);
    for (let i = 0; i < nPieces; i++) got[i] = plen(i);
    loaded = total;
  };

  let lastErr: unknown = null;
  for (let round = 0; round < ROUNDS; round++) {
    if (round > 0) { note = "all sources failed – trying again"; emit("download", true); await sleep(o.roundPauseMs ?? 1500); }
    let retryable = false;
    for await (const src of o.sources()) {
      if (banned.has(src.label)) continue;
      try {
        o.onSource?.(src.label);
        emit("download", true);
        const r = await ranged(src);
        if (r === "unsupported") await stream(src);
        emit("verify", true);
        const sum = await digest(buf);
        if (sum !== o.sha256) {
          // bytes came from a source that served something else – drop everything.  If exactly one source delivered bytes it is
          // the culprit (stale / corrupt mirror cache): do not ask it again.
          if (contrib.size === 1) banned.add([...contrib][0]);
          const blame = [...contrib].join(", ") || src.label;
          contrib.clear();
          resetAll(`checksum mismatch (${blame}) – starting over`);
          throw new Error(`${o.name}: sha256 mismatch from ${blame} (got ${sum.slice(0, 12)}…)`);
        }
        note = undefined;
        partials.delete(pkey); // complete – the caller owns the buffer now
        return buf;
      } catch (e) {
        lastErr = e;
        console.warn(`[legit] ${o.name} via ${src.label} failed:`, e);
        if (e instanceof HttpError && isFatalStatus(e.status)) continue; // this source does not have it; keep what we have for the next
        retryable = true;
        note = `${src.label} failed – switching source (${Math.round((loaded / total) * 100)} % kept)`;
        emit("download", true);
      }
    }
    if (!retryable) break;
  }
  throw lastErr instanceof Error ? lastErr : new Error(`Failed to download ${o.name}`);
}
