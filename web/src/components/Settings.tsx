import { TastePanel } from "./Taste";
import { POSE_EVERY, POSE_WINDOW } from "../lib/posestream";
import { useCallback, useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { cachedNames, clearWeightCache, deleteWeight, loadWeights, type Manifest } from "../lib/assets";
import { ANIME_DECODER_FILE, DECODER_FILES, decoderFile, isAnime, DIT_FILE, FEED_DIT_FILE, MODEL_LABEL, VARIANTS, GH_REPO, GH_TAG, HAS_EXPLICIT_BASE } from "../lib/config";
import { getFeedSettings, resolveFlavor, setFeedSettings, subscribeFeedSettings } from "../lib/feedSettings";
import { MASK_H, MASK_W, POSE_NAMES, legMask, maskToImageData } from "../lib/legrig";
import { ensureRuntime, webgpuUsable, type BackendChoice } from "../lib/pipeline";
import { runFeedBench, benchCost } from "../lib/feedBench";
import {
  autoBudgetMB, availableBatches, benchKey, budgetMB, chooseBatch, footprintMB, getBenchState, getFeedPerf, setBenchState, setFeedPerf,
  subscribeBench, subscribeFeedPerf, type PrecisionPref,
} from "../lib/feedPerf";
import { batchName, feedFile, hqFile, prefetchScreens, feedSteps } from "../lib/config";
import { currentModel, subscribeModel } from "../lib/model";
import { BUILD, applyUpdate, buildLabel, checkForUpdate, getPwa, promptInstall, refreshStorage, repairApp, requestPersist, subscribePwa } from "../lib/pwa";
import {
  MIRRORS, getActiveSource, getSettings, normalizeMirror, setSettings, subscribeSource, testMirrors,
  type MirrorResult, type SourceMode,
} from "../lib/source";

/** Bottom sheet on phones, centred dialog on larger screens. */
export function Sheet({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <div className="fixed inset-0 z-[60] flex items-end justify-center bg-black/70 backdrop-blur-sm animate-[xfade_.15s_ease-out_both] sm:items-center sm:p-4" onClick={onClose} role="dialog" aria-modal="true" aria-label={title}>
      <div className="max-h-[88dvh] w-full overflow-y-auto overscroll-contain rounded-t-3xl border border-white/10 bg-zinc-950 p-4 pb-[max(1rem,env(safe-area-inset-bottom))] shadow-2xl animate-[sheet_.22s_ease-out_both] sm:max-w-lg sm:rounded-3xl"
        onClick={(e) => e.stopPropagation()}>
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-base font-semibold text-white">{title}</h2>
          <button className="chip !px-3 !py-1.5" onClick={onClose} aria-label="close">✕</button>
        </div>
        {children}
      </div>
    </div>
  );
}

/** One cached leg-pose silhouette, drawn exactly as it is fed to the mask-refine students. */
function PoseThumb({ pose }: { pose: (typeof POSE_NAMES)[number] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const t = setTimeout(() => {
      try {
        const m = legMask({ pose, build: "athletic", shoe: "sneaker", yaw: 0, pitch: 0 });
        ref.current?.getContext("2d")?.putImageData(maskToImageData(m), 0, 0);
      } catch { /* a pose that does not fit the crop is simply left blank */ }
    }, 0);
    return () => clearTimeout(t);
  }, [pose]);
  return (
    <figure className="m-0 text-center">
      <canvas ref={ref} width={MASK_W} height={MASK_H} className="mx-auto h-20 w-auto rounded-md border border-white/10 bg-black" />
      <figcaption className="mt-1 truncate text-[10px] text-zinc-500">{pose.replace(/_/g, " ")}</figcaption>
    </figure>
  );
}

/** One radio-style row of the feed settings. */
function Choice({ sel, disabled, title, badge, desc, onClick }: { sel: boolean; disabled?: boolean; title: string; badge?: string; desc: string; onClick: () => void }) {
  return (
    <button disabled={disabled} onClick={onClick} aria-pressed={sel}
      className={`rounded-xl border px-3 py-2.5 text-left transition disabled:opacity-40 ${sel ? "border-fuchsia-400/60 bg-fuchsia-400/10" : "border-white/10 bg-white/[0.03] hover:bg-white/[0.06]"}`}>
      <div className="flex items-center gap-2 text-sm font-medium text-white">
        <span className={`inline-block h-3 w-3 shrink-0 rounded-full border ${sel ? "border-fuchsia-300 bg-fuchsia-400" : "border-zinc-500"}`} />{title}
        {badge && <span className="text-[11px] font-normal text-zinc-500">· {badge}</span>}
      </div>
      <div className="mt-0.5 pl-5 text-[11px] text-zinc-400">{desc}</div>
    </button>
  );
}

const PREC_ROWS: { id: PrecisionPref; title: string; desc: string }[] = [
  { id: "auto", title: "Auto", desc: "fp16 when the GPU supports it (shader-f16) and it has not failed here before, else fp32" },
  { id: "fp16", title: "Allow fp16", desc: "Half-precision GPU math for the feed: faster, half the activation memory. If it produces NaN / blank output the feed switches itself to fp32" },
  { id: "fp32", title: "fp32 only", desc: "Full precision – slowest, always safe" },
];

/**
 * Settings → Endless feed → Inference: feed-only GPU precision, batch size and the GPU-memory budget the batch is checked against.
 * Browsers cannot report free GPU memory, so the footprint is an estimate (file size + measured activation peak × batch) and the
 * budget is a setting; the benchmark measures what batching really buys on this device.
 */
export function FeedInferenceSection({ manifest, maskReady, studioPrecision, choice, lowMemory }: { manifest: Manifest | null; maskReady: boolean; studioPrecision: "fp16" | "fp32"; choice: BackendChoice; lowMemory: boolean }) {
  const perf = useSyncExternalStore(subscribeFeedPerf, getFeedPerf);
  const bench = useSyncExternalStore(subscribeBench, getBenchState);
  const fs = useSyncExternalStore(subscribeFeedSettings, getFeedSettings);
  const model = useSyncExternalStore(subscribeModel, currentModel);   // feedFile / hqFile / benchKey follow the feed model (legs: Aspen / Vinca, or Anime)
  const [gpu, setGpu] = useState<{ ok: boolean; f16: boolean; adapter: string } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const cancel = useRef(false);
  useEffect(() => { let off = false; webgpuUsable().then((g) => { if (!off) setGpu({ ok: g.ok, f16: !!g.f16, adapter: g.adapter ?? "" }); }); return () => { off = true; }; }, []);

  const flavor = resolveFlavor(fs, !!manifest?.files[FEED_DIT_FILE[model]] && maskReady);
  const hq = lowMemory || !manifest?.files[hqFile(flavor, "cfg8")] ? "cfg4" : "cfg8";
  const adapter = gpu?.adapter ?? "";
  const effPrec: "fp16" | "fp32" = perf.precision === "auto" ? (studioPrecision === "fp16" && !perf.fp16Bad.includes(adapter) ? "fp16" : "fp32") : perf.precision;
  const backend = choice === "wasm" || !gpu?.ok ? "wasm" : "webgpu";
  const avail = availableBatches(manifest, flavor);
  const bc = chooseBatch(perf, manifest, flavor, effPrec, hq, adapter, backend);
  const budget = budgetMB(perf);
  const summary = perf.bench.find((b) => b.key === benchKey(adapter, effPrec, flavor));
  const f16Missing = !!gpu?.ok && !gpu.f16;
  const dlBytes = manifest ? avail.filter((b) => b > 1).reduce((n, b) => n + (manifest.files[batchName(feedFile(flavor), b)]?.bytes ?? 0) + (manifest.files[batchName(decoderFile(model), b)]?.bytes ?? 0), 0) : 0;

  const run = async () => {
    if (!manifest || bench.running) return;
    cancel.current = false; setErr(null);
    setBenchState({ running: true, msg: "starting…" });
    try {
      const r = await runFeedBench({ manifest, flavor, hq, precision: effPrec, choice, budgetMB: budget, onStatus: (m) => setBenchState({ msg: m }), isCancelled: () => cancel.current });
      setFeedPerf({ bench: [r, ...getFeedPerf().bench.filter((b) => b.key !== r.key)].slice(0, 8) });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally { setBenchState({ running: false, msg: "" }); }
  };

  return (
    <section>
      <h3 className="label !mb-2">Feed inference</h3>
      <h4 className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-zinc-500">GPU precision (feed only)</h4>
      <div className="grid gap-2">
        {PREC_ROWS.map((r) => (
          <Choice key={r.id} sel={perf.precision === r.id} disabled={r.id === "fp16" && f16Missing} title={r.title} badge={r.id === "auto" ? `now ${effPrec}` : undefined}
            onClick={() => setFeedPerf({ precision: r.id })} desc={r.id === "fp16" && f16Missing ? "This GPU has no shader-f16 – fp16 would give garbage, so it is unavailable here" : r.desc} />
        ))}
      </div>
      {perf.fp16Bad.includes(adapter) && perf.precision === "auto" && (
        <p className="mt-1.5 text-[11px] text-amber-300/90">fp16 failed on this GPU before, so Auto uses fp32. <button className="underline" onClick={() => setFeedPerf({ fp16Bad: perf.fp16Bad.filter((a) => a !== adapter) })}>Forget that</button></p>
      )}

      <h4 className="mb-1.5 mt-3 text-[11px] font-medium uppercase tracking-wide text-zinc-500">Batch size (cards per GPU call)</h4>
      <div className="flex flex-wrap gap-2">
        {[0, 1, 2, 4].map((b) => {
          const have = b === 0 || avail.includes(b);
          return (
            <button key={b} disabled={!have} onClick={() => setFeedPerf({ batch: b })} className={`chip !py-1.5 text-xs ${perf.batch === b ? "chip-on" : ""} ${have ? "" : "opacity-40"}`}
              title={have ? undefined : "not in the release"}>{b === 0 ? "Auto" : b === 1 ? "1 (off)" : `${b}`}</button>
          );
        })}
      </div>
      <p className="mt-1.5 text-[11px] text-zinc-400">
        Using <b className="text-zinc-200">batch {bc.batch}</b>{perf.batch === 0 ? (summary ? ` (Auto → benchmark result: ${summary.best})` : " (Auto stays at 1 until you run the benchmark – batching is not guaranteed to help)") : ""}.
        {backend === "wasm" ? " On the CPU (Wasm) backend batching is a ~1.1× gain at most; Auto keeps 1 there." : ""}
        {bc.note ? <span className="text-amber-300/90"> {bc.note}.</span> : null}
      </p>

      <h4 className="mb-1.5 mt-3 text-[11px] font-medium uppercase tracking-wide text-zinc-500">GPU memory budget</h4>
      <div className="flex items-center gap-2">
        <input className="field !w-28" type="number" min={256} step={128} placeholder={`auto (${autoBudgetMB()})`} value={perf.memMB || ""}
          onChange={(e) => setFeedPerf({ memMB: Math.max(0, Math.floor(Number(e.target.value) || 0)) })} aria-label="GPU memory budget in MB" />
        <span className="text-xs text-zinc-400">MB</span>
        {perf.memMB > 0 && <button className="chip !py-1 text-[11px]" onClick={() => setFeedPerf({ memMB: 0 })}>Auto</button>}
      </div>
      <p className="mt-1.5 text-[11px] text-zinc-500">
        Browsers cannot tell how much GPU memory is free, so this is <i>your</i> limit: the page estimates what each batch size needs and never uses one that exceeds it. Auto = 30 % of the device memory the browser reports ({autoBudgetMB()} MB here).
      </p>
      {manifest && avail.length > 0 && (
        <ul className="mt-2 space-y-1 rounded-xl border border-white/5 bg-black/30 p-2 text-[11px]">
          {avail.map((b) => {
            const fp = footprintMB(manifest, flavor, b, effPrec, hq);
            const over = fp.total > budget;
            return (
              <li key={b} className="grid grid-cols-[3.5rem_1fr_auto] items-center gap-2">
                <span className={bc.batch === b ? "font-medium text-fuchsia-300" : "text-zinc-300"}>batch {b}</span>
                <span className="h-1.5 overflow-hidden rounded-full bg-white/10"><span className={`block h-full ${over ? "bg-red-400" : "bg-emerald-400"}`} style={{ width: `${Math.min(100, (fp.total / budget) * 100)}%` }} /></span>
                <span className={over ? "text-red-300" : "text-zinc-400"} title={`weights ${Math.round(fp.weights)} + activations ${Math.round(fp.acts)} + decoders ${Math.round(fp.decoder)}${fp.hq ? ` + 8-step model ${Math.round(fp.hq)}` : ""} + runtime ${fp.overhead}`}>≈{Math.round(fp.total)} MB</span>
              </li>
            );
          })}
        </ul>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2">
        {bench.running
          ? <button className="chip !py-1.5 text-xs" onClick={() => { cancel.current = true; }}>Stop</button>
          : <button className="chip !py-1.5 text-xs" disabled={!manifest || avail.length < 2} onClick={() => void run()}>⏱ Benchmark batch sizes</button>}
        <span className="text-[11px] text-zinc-500">{bench.running ? bench.msg : avail.length < 2 ? "this release has no batched models" : `downloads ≈${fmtMb(dlBytes)} once (cached), pauses the feed meanwhile`}</span>
      </div>
      {err && <p className="mt-1.5 text-[11px] text-red-300">{err}</p>}
      {summary && (
        <div className="mt-2 rounded-xl border border-white/5 bg-black/30 p-2 text-[11px]">
          <div className="mb-1 text-zinc-400">{summary.backend} · {summary.precision} · {new Date(summary.at).toLocaleString()} · per finished card ({feedSteps(model)} DiT steps + decode)</div>
          <table className="w-full text-left">
            <thead className="text-zinc-500"><tr><th>batch</th><th>DiT call</th><th>per card</th><th>speed-up</th><th>max Δ</th></tr></thead>
            <tbody>
              {summary.rows.map((r) => {
                const base = summary.rows.find((x) => x.batch === 1 && !x.skipped);
                const sp = base && !r.skipped && r.ms > 0 ? benchCost(base) / benchCost(r) : 0;
                return r.skipped
                  ? <tr key={r.batch}><td>{r.batch}</td><td colSpan={4} className="text-amber-300/90">{r.skipped}</td></tr>
                  : <tr key={r.batch} className={summary.best === r.batch ? "text-fuchsia-300" : "text-zinc-300"}>
                      <td>{r.batch}</td><td>{r.ms.toFixed(0)} ms</td><td>{benchCost(r).toFixed(0)} ms</td><td>{sp ? `${sp.toFixed(2)}×` : "—"}</td><td>{r.batch > 1 ? r.maxDiff.toExponential(1) : "—"}</td>
                    </tr>;
              })}
            </tbody>
          </table>
          <p className="mt-1 text-zinc-500">Best: <b className="text-zinc-300">{summary.best === 1 ? "no batching (< 8 % gain)" : `batch ${summary.best}`}</b>. “max Δ” = batched vs single-card DiT output on the same inputs.</p>
          {summary.best !== bc.batch && perf.batch !== 0 && <button className="chip mt-1 !py-1 text-[11px]" onClick={() => setFeedPerf({ batch: 0 })}>Use Auto (benchmark result)</button>}
        </div>
      )}
    </section>
  );
}

/**
 * Settings → Endless feed.  The feed always runs the Feather Mix V2 mask-refine students (the old text-only models are retired), so
 * the model row is informational; the one choice is the guidance – a cached leg-pose silhouette per card (default) or attributes only.
 */
export function FeedSettingsSection({ manifest, maskReady }: { manifest: Manifest | null; maskReady: boolean }) {
  const fs = useSyncExternalStore(subscribeFeedSettings, getFeedSettings);
  const model = useSyncExternalStore(subscribeModel, currentModel);
  const inRelease = !!manifest?.files[FEED_DIT_FILE[model]];
  const available = inRelease && maskReady;
  const flavor = resolveFlavor(fs, available);
  const guided = flavor === "mask";
  const mb = (f: string) => (manifest?.files[f] ? fmtMb(manifest.files[f].bytes) : undefined);
  return (
    <section>
      <h3 className="label !mb-2">Endless feed</h3>

      <h4 className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-zinc-500">Feed model</h4>
      <div className="grid gap-2">
        {isAnime(model) ? (
          <Choice sel title="Anime Aspen cfg6" badge={mb(FEED_DIT_FILE[model])} onClick={() => undefined}
            desc="Anime feed (switch Legs / Anime in the feed bar): the Anime Aspen Refine student – 6-step previews, 12-step refine (cfg12, or cfg6×12 in low-memory mode), its own attribute vocabulary, the original TAEF2 decoder. It runs without a silhouette, so the mask guidance below does not apply." />
        ) : (
        <Choice sel title={`${MODEL_LABEL[model]} cfg4`} badge={mb(FEED_DIT_FILE[model])} onClick={() => undefined}
          desc={`The feed runs the ${MODEL_LABEL[model]} 4-step student – it works without any silhouette (it is simply told there is no mask) and with the full mask-refine vocabulary. Its 8-step refine uses ${MODEL_LABEL[model]} cfg8 (or cfg4×8 in low-memory mode). Switch Aspen / Vinca in “Generation model” above`} />
        )}
      </div>

      <h4 className="mb-1.5 mt-3 text-[11px] font-medium uppercase tracking-wide text-zinc-500">Guidance</h4>
      <div className="grid gap-2">
        <Choice sel={!guided} title="Attributes only" onClick={() => setFeedSettings({ mask: false })}
          desc="Random attributes, no silhouette – the mask-refine model draws the legs on its own" />
        <Choice sel={guided} title="Silhouette-guided" onClick={() => setFeedSettings({ mask: true })}
          desc="Every card gets a leg-pose silhouette; leg build, shoe family and pose come from the mask, everything else is random but consistent with the garment. The poses evolve as you scroll down: new ones keep joining, old ones retire. Uses the mask-refine model" />
      </div>

      {!available && <p className="mt-2 text-[11px] text-amber-300/90">{inRelease ? "Loading the mask-refine vocabulary…" : `This release has no ${MODEL_LABEL[model]} feed model.`}</p>}
      {available && (
        <details className="mt-2" open={guided}>
          <summary className="cursor-pointer text-[11px] text-zinc-400">Pose presets ({POSE_NAMES.length} base poses – each card draws from a sliding window of ever-new variations: {POSE_WINDOW} live at a time, one new every {POSE_EVERY} cards)</summary>
          <div className="mt-2 grid grid-cols-3 gap-2 sm:grid-cols-6">{POSE_NAMES.map((p) => <PoseThumb key={p} pose={p} />)}</div>
        </details>
      )}
      <p className="mt-2 text-[11px] text-zinc-500">Also switchable with the 🦵 button on the feed bar, or <code>?mask=1</code> / <code>?mask=0</code> in the URL. Switching starts a fresh batch; the models you already saved stay saved.</p>

      <h4 className="mb-1.5 mt-4 text-[11px] font-medium uppercase tracking-wide text-zinc-500">Scrolling</h4>
      <div className="grid gap-2">
        <Choice sel={!fs.smooth} title="Normal" onClick={() => setFeedSettings({ smooth: false })}
          desc={`Generate in the background all the time, a frame of breathing room between steps; up to ${prefetchScreens(false, false)} screens ahead`} />
        <Choice sel={fs.smooth} title="🐢 Low-power smooth scroll" onClick={() => setFeedSettings({ smooth: true })}
          desc={`For weak phones / integrated GPUs that stutter while the feed is generating. The feed starts no GPU work while you scroll (a step that is already running finishes first) and runs flat out the moment you stop – and since scrolling costs generation time, it looks up to ${prefetchScreens(false, true)} screens ahead instead of ${prefetchScreens(false, false)} (Wasm: ${prefetchScreens(true, true)} instead of ${prefetchScreens(true, false)}). Opening an image still refines it right away.`} />
      </div>
      <p className="mt-2 text-[11px] text-zinc-500">Also on the feed bar (🐢) or <code>?smooth=1</code> / <code>?smooth=0</code> in the URL.</p>

      <h4 className="mb-1.5 mt-4 text-[11px] font-medium uppercase tracking-wide text-zinc-500">For you</h4>
      <div className="card"><TastePanel compact /></div>
    </section>
  );
}

const MODES: { id: SourceMode; title: string; desc: string }[] = [
  { id: "auto", title: "Auto", desc: "Vercel edge first, ghproxy mirrors if it is slow or blocked" },
  { id: "ghproxy", title: "ghproxy", desc: "Public GitHub mirrors – usually faster from mainland China" },
  { id: "vercel", title: "Vercel", desc: "Same-origin edge function only" },
];

export function SourceSettings() {
  const s = useSyncExternalStore(subscribeSource, getSettings);
  const active = useSyncExternalStore(subscribeSource, getActiveSource);
  const [results, setResults] = useState<MirrorResult[] | null>(null);
  const [testing, setTesting] = useState(false);
  const customOk = !s.custom || !!normalizeMirror(s.custom);

  const test = async () => {
    setTesting(true);
    try { setResults(await testMirrors(true)); } finally { setTesting(false); }
  };

  return (
    <section>
      <h3 className="label !mb-2">Download source for the weights</h3>
      {HAS_EXPLICIT_BASE && <p className="mb-2 rounded-lg bg-amber-500/10 p-2 text-[11px] text-amber-300">This page was opened with <code>?assets=</code>, so that base is used and the options below are ignored.</p>}
      <div className="grid gap-2">
        {MODES.map((m) => (
          <button key={m.id} onClick={() => setSettings({ mode: m.id })}
            className={`rounded-xl border px-3 py-2.5 text-left transition ${s.mode === m.id ? "border-fuchsia-400/60 bg-fuchsia-400/10" : "border-white/10 bg-white/[0.03] hover:bg-white/[0.06]"}`}>
            <div className="flex items-center gap-2 text-sm font-medium text-white">
              <span className={`inline-block h-3 w-3 rounded-full border ${s.mode === m.id ? "border-fuchsia-300 bg-fuchsia-400" : "border-zinc-500"}`} />{m.title}
            </div>
            <div className="mt-0.5 pl-5 text-[11px] text-zinc-400">{m.desc}</div>
          </button>
        ))}
      </div>

      <div className={`mt-3 space-y-2 ${s.mode === "vercel" ? "opacity-50" : ""}`}>
        <label className="block">
          <span className="label">ghproxy mirror</span>
          <select className="field" value={s.mirror} onChange={(e) => setSettings({ mirror: e.target.value })}>
            <option value="auto">Fastest (measured in your browser)</option>
            {MIRRORS.map((m) => <option key={m.url} value={m.url}>{m.label}</option>)}
            <option value="custom">Custom…</option>
          </select>
        </label>
        {s.mirror === "custom" && (
          <label className="block">
            <span className="label">Custom mirror prefix</span>
            <input className={`field ${customOk ? "" : "!border-red-400/70"}`} placeholder="https://my-ghproxy.example.com" inputMode="url" autoCapitalize="off" autoCorrect="off" spellCheck={false}
              value={s.custom} onChange={(e) => setSettings({ custom: e.target.value.trim() })} />
            <span className="mt-1 block text-[11px] text-zinc-500">Requests go to <code className="break-all">{"<prefix>/https://github.com/" + GH_REPO + "/releases/download/" + GH_TAG + "/<file>"}</code>. The mirror must send CORS headers and support <code>Range</code>.</span>
          </label>
        )}
        <div className="flex items-center gap-2">
          <button className="chip !py-1.5 text-xs" onClick={test} disabled={testing}>{testing ? "Testing mirrors…" : "⚡ Test mirror speed"}</button>
          <span className="text-[11px] text-zinc-500">256 KB ranged read from each</span>
        </div>
        {results && (
          <ul className="space-y-1 rounded-xl border border-white/5 bg-black/30 p-2 text-[11px]">
            {results.map((r, i) => (
              <li key={r.url} className="flex items-center justify-between gap-2">
                <span className="truncate text-zinc-300">{i === 0 && r.ms != null ? "🏆 " : ""}{r.label}</span>
                <span className={r.ms == null ? "text-red-300" : "text-emerald-300"}>{r.ms == null ? r.err ?? "failed" : `${r.ms} ms`}</span>
              </li>
            ))}
          </ul>
        )}
      </div>

      <p className="mt-3 text-[11px] text-zinc-500">
        Last used: <span className="text-zinc-300">{active ?? "—"}</span>. Every file is checked against the sha256 in <code>manifest.json</code>, so a mirror can never hand you a corrupted or stale model; if one fails the next source is tried automatically.
      </p>
    </section>
  );
}

// ------------------------------------------------------------------ app & offline
const MODEL_ROWS: { file: string; title: string; note: string; model?: "maskrefine" | "vinca" | "anime" }[] = [
  ...VARIANTS.flatMap((v) => [
    { file: FEED_DIT_FILE[v], title: `Feed model · ${MODEL_LABEL[v]} cfg4`, note: `endless feed + its 8-step refine${v === "vinca" ? " (Vinca: attention at two scales)" : ""}`, model: v },
    { file: batchName(FEED_DIT_FILE[v], 2), title: `${MODEL_LABEL[v]} feed ×2 batch`, note: "optional – 2 cards per GPU call (Feed inference)", model: v },
    { file: batchName(FEED_DIT_FILE[v], 4), title: `${MODEL_LABEL[v]} feed ×4 batch`, note: "optional – 4 cards per GPU call (Feed inference)", model: v },
  ]),
  { file: DECODER_FILES.taef2, title: "TAEF2 decoder", note: "tiny latent → image decoder (feed + Studio)" },
  { file: FEED_DIT_FILE.anime, title: "Anime feed model · Anime Aspen cfg6", note: "anime endless feed (6-step previews)", model: "anime" },
  { file: batchName(FEED_DIT_FILE.anime, 2), title: "Anime feed ×2 batch", note: "optional – 2 anime cards per GPU call (Feed inference)", model: "anime" },
  { file: batchName(FEED_DIT_FILE.anime, 4), title: "Anime feed ×4 batch", note: "optional – 4 anime cards per GPU call (Feed inference)", model: "anime" },
  { file: DIT_FILE.anime, title: "Anime refine · Anime Aspen cfg12", note: "12-step refine when an anime card is opened (or cfg6×12 in low-memory mode)", model: "anime" },
  { file: ANIME_DECODER_FILE, title: "Anime decoder · original TAEF2", note: "the undistilled TAEF2 decoder the anime students are decoded with", model: "anime" },
  { file: batchName(ANIME_DECODER_FILE, 2), title: "Anime decoder ×2 batch", note: "optional – decodes 2 anime cards at once", model: "anime" },
  { file: batchName(ANIME_DECODER_FILE, 4), title: "Anime decoder ×4 batch", note: "optional – decodes 4 anime cards at once", model: "anime" },
  ...VARIANTS.map((v) => ({ file: DIT_FILE[v], title: `Studio · ${MODEL_LABEL[v]} cfg8`, note: "best 8-step quality, optional pose silhouette", model: v })),
  { file: DECODER_FILES.vae, title: "FLUX.2 VAE decoder", note: "sharpest decoder (Studio)" },
];
const fmtMb = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`);


const ago = (t: number) => { const s = Math.max(0, Math.round((Date.now() - t) / 1000)); return s < 60 ? "just now" : s < 3600 ? `${Math.round(s / 60)} min ago` : `${Math.round(s / 3600)} h ago`; };

/** App version + "Check for updates".  An update replaces the app code only – saved models are never touched or re-downloaded. */
function AppVersion({ savedModels, savedBytes }: { savedModels: number; savedBytes: number }) {
  const pwa = useSyncExternalStore(subscribePwa, getPwa);
  const built = BUILD.time ? new Date(BUILD.time).toLocaleString() : null;
  const status = pwa.checking ? "Checking…"
    : pwa.updateReady ? "A new version is downloaded and ready."
    : pwa.lastResult === "offline" ? "Offline – can't check right now."
    : pwa.lastResult === "error" ? `Couldn't check${pwa.updateError ? `: ${pwa.updateError}` : ""}`
    : pwa.lastResult === "current" ? "You're on the latest version." : null;
  return (
    <div className="mt-3 rounded-xl border border-white/10 bg-white/[0.03] p-3 text-sm">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="font-medium text-white">App version <span className="font-normal text-zinc-300">{buildLabel(BUILD)}</span></div>
          <div className="mt-0.5 text-[11px] text-zinc-500">{built ? `built ${built}` : "development build"}{pwa.lastChecked ? ` · checked ${ago(pwa.lastChecked)}` : ""}</div>
        </div>
        {pwa.updateReady
          ? <button className="chip chip-on shrink-0 !py-1.5 text-sm" onClick={applyUpdate}>Update now</button>
          : <button className="chip shrink-0 !py-1.5 text-sm" disabled={pwa.checking || pwa.repairing} onClick={() => void checkForUpdate()}>{pwa.checking ? "Checking…" : "Check for updates"}</button>}
      </div>
      {status && <p className={`mt-2 text-[11px] ${pwa.updateReady ? "text-fuchsia-300" : pwa.lastResult === "error" ? "text-amber-300" : "text-zinc-400"}`} role="status">{status}</p>}
      <p className="mt-2 text-[11px] text-zinc-500">
        Updating only swaps the app code (≈1–2 MB). {savedModels > 0 ? <>Your <b className="text-zinc-300">{savedModels} saved model{savedModels > 1 ? "s" : ""}</b> ({fmtMb(savedBytes)}) stay on this device and are <b className="text-zinc-300">not downloaded again</b>.</> : "Models you save are kept across updates and never downloaded again."}
        {" "}New versions are looked for automatically when the app opens, comes back to the foreground, and every 20 min.
      </p>
      {pwa.swSupported && (
        <div className="mt-2 flex flex-wrap items-center gap-2 text-[11px] text-zinc-500">
          <button className="chip !py-0.5 text-[11px]" disabled={pwa.repairing || pwa.checking} onClick={() => void repairApp()} title="Re-download the app code only (models are kept) – for an install that looks stuck on an old or broken version">{pwa.repairing ? "Repairing…" : "Repair app code"}</button>
          <span>re-downloads the app code, keeps your models</span>
        </div>
      )}
    </div>
  );
}

export function OfflineSettings({ manifest }: { manifest: Manifest | null }) {
  const pwa = useSyncExternalStore(subscribePwa, getPwa);
  useSyncExternalStore(subscribeModel, currentModel);   // "Save feed essentials" follows the feed model
  const [saved, setSaved] = useState<Set<string>>(new Set());
  const [prog, setProg] = useState<Record<string, { loaded: number; total: number; phase: string; note?: string }>>({});
  const [running, setRunning] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const rows = manifest ? MODEL_ROWS.filter((r) => manifest.files[r.file]) : [];
  const refresh = useCallback(async () => {
    if (manifest) setSaved(await cachedNames(manifest, MODEL_ROWS.map((r) => r.file)));
    void refreshStorage();
  }, [manifest]);
  useEffect(() => { void refresh(); }, [refresh]);

  const save = async (files: string[]) => {
    if (!manifest || running) return;
    setErr(null);
    void requestPersist();
    try {
      setRunning("runtime");
      await ensureRuntime().catch(() => {}); // pulls the Wasm runtime through the service worker cache
      for (const f of files) {
        if (saved.has(f)) continue;
        setRunning(f);
        await loadWeights(f, manifest.files[f], (i) => setProg((p) => ({ ...p, [f]: { loaded: i.loaded, total: i.total, phase: i.phase, note: i.note } })));
        setSaved((x) => new Set(x).add(f));
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(null);
      void refresh();
    }
  };
  const remove = async (f: string) => {
    if (!manifest) return;
    await deleteWeight(manifest, f);
    setSaved((x) => { const n = new Set(x); n.delete(f); return n; });
    void refresh();
  };
  const clearAll = async () => {
    await clearWeightCache();
    setSaved(new Set());
    void refresh();
  };

  const essentials = [FEED_DIT_FILE[currentModel()], decoderFile(currentModel())].filter((f) => manifest?.files[f]);
  const essentialsMissing = essentials.filter((f) => !saved.has(f));
  const essentialsBytes = essentialsMissing.reduce((a, f) => a + (manifest?.files[f]?.bytes ?? 0), 0);
  const pct = (f: string) => { const p = prog[f]; return p && p.total ? Math.min(100, Math.round((p.loaded / p.total) * 100)) : 0; };

  return (
    <section>
      <h3 className="label !mb-2">App &amp; offline</h3>

      <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3 text-sm">
        <div className="flex items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="font-medium text-white">{pwa.installed ? "Installed app ✓" : "Install as an app"}</div>
            <div className="mt-0.5 text-[11px] text-zinc-400">
              {pwa.installed ? "Running standalone – models you saved below work without a network."
                : pwa.canInstall ? "Own window / home-screen icon, and it starts offline."
                : pwa.iosHint ? <>On iPhone / iPad: <b className="text-zinc-200">Share ⬆ → Add to Home Screen</b>.</>
                : "Use your browser's menu (Install app / Add to Home Screen) – the button appears here when the browser offers it."}
            </div>
          </div>
          {pwa.canInstall && <button className="chip shrink-0 !py-1.5 text-sm" onClick={() => void promptInstall()}>Install</button>}
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-zinc-400">
          <span><span className={`mr-1 inline-block h-2 w-2 rounded-full ${pwa.offlineReady ? "bg-emerald-400" : "bg-zinc-600"}`} />{pwa.swSupported ? (pwa.offlineReady ? "app shell cached" : "app shell not cached yet (reload once online)") : "no service worker support"}</span>
          <span><span className={`mr-1 inline-block h-2 w-2 rounded-full ${pwa.online ? "bg-emerald-400" : "bg-amber-400"}`} />{pwa.online ? "online" : "offline"}</span>
        </div>
      </div>


      <AppVersion savedModels={saved.size} savedBytes={manifest ? [...saved].reduce((a, f) => a + (manifest.files[f]?.bytes ?? 0), 0) : 0} />

      <h4 className="label !mb-1.5 mt-4">Models saved on this device</h4>
      {!manifest ? <p className="text-[11px] text-zinc-500">The model list has not loaded yet.</p> : (
        <>
          <button className="chip w-full !py-2 text-sm" disabled={!!running || essentialsMissing.length === 0} onClick={() => void save(essentials)}>
            {essentialsMissing.length === 0 ? "✓ Feed essentials saved" : `⬇ Save feed essentials for offline (${fmtMb(essentialsBytes)})`}
          </button>
          <ul className="mt-2 space-y-1.5">
            {rows.map((r) => {
              const meta = manifest.files[r.file], isSaved = saved.has(r.file), isRun = running === r.file;
              return (
                <li key={r.file} className="rounded-xl border border-white/5 bg-black/20 p-2">
                  <div className="flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="truncate text-xs font-medium text-zinc-200">{isSaved ? "✓ " : ""}{r.title} <span className="font-normal text-zinc-500">· {fmtMb(meta.bytes)}</span></div>
                      <div className={`truncate text-[11px] ${isRun && prog[r.file]?.note ? "text-amber-300/80" : "text-zinc-500"}`} title={isRun ? prog[r.file]?.note : undefined}>{isRun && prog[r.file]?.note ? prog[r.file]!.note : r.note}</div>
                    </div>
                    {isSaved
                      ? <button className="chip shrink-0 !py-0.5 text-[11px]" disabled={!!running} onClick={() => void remove(r.file)}>Remove</button>
                      : <button className="chip shrink-0 !py-0.5 text-[11px]" disabled={!!running} onClick={() => void save([r.file])}>{isRun ? `${pct(r.file)}%` : "Save"}</button>}
                  </div>
                  {isRun && <div className="mt-1.5 h-1 overflow-hidden rounded bg-white/10"><div className="h-full bg-fuchsia-400 transition-all" style={{ width: `${prog[r.file]?.phase === "verify" ? 100 : pct(r.file)}%` }} /></div>}
                </li>
              );
            })}
          </ul>
        </>
      )}
      {running === "runtime" && <p className="mt-2 text-[11px] text-zinc-400">Preparing the Wasm runtime…</p>}
      {err && <p className="mt-2 break-words rounded-lg bg-red-500/10 p-2 text-[11px] text-red-300">{err}</p>}

      <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[11px] text-zinc-500">
        <span>{pwa.usage != null ? `Storage used: ${fmtMb(pwa.usage)}${pwa.quota ? ` of ${fmtMb(pwa.quota)}` : ""}` : "Storage: n/a"}</span>
        {pwa.persisted === false && <button className="chip !py-0.5 text-[11px]" onClick={() => void requestPersist()}>Keep my models (persistent storage)</button>}
        {pwa.persisted && <span className="text-emerald-300/80">persistent ✓</span>}
        {saved.size > 0 && <button className="chip !py-0.5 text-[11px]" disabled={!!running} onClick={() => void clearAll()}>Clear saved models</button>}
      </div>
      <p className="mt-2 text-[11px] text-zinc-500">Models are downloaded once (sha256-verified, from the source chosen above) and kept in your browser's cache, so they are never fetched twice – and the installed app runs without any network.</p>
    </section>
  );
}
