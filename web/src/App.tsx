import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { Feed } from "./components/Feed";
import type { FeedItem } from "./lib/feed";
import { clearWeightCache, fetchJson, getCachedJson, type Manifest, type Progress } from "./lib/assets";
import { GROUPS, PRESETS, pretty, randomLabels, sanitize, sortedFields, type Labels, type Vocab } from "./lib/attributes";
import { REPO_URL, RELEASE_PAGE, probeAssetBase, DECODER_FILES, DECODER_LABEL, DEFAULT_DECODER, DIT_FILE, type DecoderKind, type Variant } from "./lib/config";
import { Pipeline, defaultLowMemory, runtimeInfo, webgpuUsable, type BackendChoice } from "./lib/pipeline";
import { MaskEditor, type MaskHandle } from "./components/MaskEditor";
import { FeedInferenceSection, FeedSettingsSection, OfflineSettings, Sheet, SourceSettings } from "./components/Settings";
import { BUILD, applyUpdate, buildLabel, dismissJustUpdated, getPwa, promptInstall, subscribePwa } from "./lib/pwa";
import { getSettings } from "./lib/source";

interface Dl { loaded: number; total: number; phase: string }
const mb = (n: number) => (n / 1e6).toFixed(0);

export default function App() {
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [vocab, setVocab] = useState<Vocab | null>(null);
  /** the mask-refine students' own vocabulary (Feather Mix V2); null while loading / when the release has none */
  const [maskVocab, setMaskVocab] = useState<Vocab | null>(null);
  const [bootErr, setBootErr] = useState<string | null>(null);
  const [gpu, setGpu] = useState<{ ok: boolean; reason?: string; f16?: boolean; adapter?: string } | null>(null);

  const [mode, setMode] = useState<"studio" | "feed">(() => (location.hash === "#feed" ? "feed" : "studio"));
  const [feedSeen, setFeedSeen] = useState(() => location.hash === "#feed");
  const [variant, setVariant] = useState<Variant>("original");
  const [decoder, setDecoder] = useState<DecoderKind>(DEFAULT_DECODER);
  // ?backend=wasm|webgpu  ?precision=fp32|fp16  ?lowmem=1  – handy for support / testing
  const qp = useMemo(() => new URLSearchParams(location.search), []);
  const [choice, setChoice] = useState<BackendChoice>(() => (qp.get("backend") === "wasm" || qp.get("backend") === "webgpu" ? (qp.get("backend") as BackendChoice) : "auto"));
  const [precision, setPrecision] = useState<"fp16" | "fp32">(() => (qp.get("precision") === "fp32" ? "fp32" : "fp16"));
  const [labels, setLabels] = useState<Labels>(PRESETS[0].labels);
  const [seed, setSeed] = useState(42);
  const [hasMask, setHasMask] = useState(false);
  const [lowMemory, setLowMemory] = useState(() => (qp.has("lowmem") ? qp.get("lowmem") !== "0" : defaultLowMemory()));

  const [settingsOpen, setSettingsOpen] = useState(false);
  const pwa = useSyncExternalStore(subscribePwa, getPwa);
  const [busy, setBusy] = useState(false);
  const [stage, setStage] = useState("");
  const [step, setStep] = useState<[number, number] | null>(null);
  const [dl, setDl] = useState<Record<string, Dl>>({});
  const [err, setErr] = useState<string | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [result, setResult] = useState<{ url: string; timings: { dit: number; decode: number; total: number }; backend: string; decoder: DecoderKind; seed: number; variant: Variant } | null>(null);
  const [gallery, setGallery] = useState<{ url: string; seed: number }[]>([]);

  const pipe = useRef<Pipeline | null>(null);
  const maskRef = useRef<MaskHandle>(null);
  const log = useCallback((m: string) => { console.log("[legit]", m); setLogs((l) => [...l.slice(-60), `${new Date().toLocaleTimeString()}  ${m}`]); }, []);

  useEffect(() => {
    (async () => {
      let started = false;
      const start = (m: Manifest, v: Vocab) => {
        if (started) return;
        started = true;
        const p = new Pipeline(m, v); p.log = log; pipe.current = p;
        setManifest(m); setVocab(v);
        setLabels((l) => sanitize(v, l));
        // the mask-refine students ship their own vocabulary; load it next to the main one (feed mask mode + Studio mask-refine)
        const mf = m.dit_variants?.maskrefine?.attributes ?? m.files[DIT_FILE.maskrefine]?.attributes;
        if (mf) fetchJson<Vocab>(mf).then((mv) => { p.maskVocab = mv; setMaskVocab(mv); }).catch((e) => log(`mask-refine vocabulary unavailable: ${e instanceof Error ? e.message : e}`));
      };
      // Installed / returning visitors: the last good manifest is kept on the device.  If the network has not answered after
      // 3 s (blocked host, flaky link) start from that copy; the network attempt carries on and refreshes the copy for next time.
      const fallback = (async () => {
        await new Promise((r) => setTimeout(r, getPwa().online ? 3000 : 0));
        const [m, v] = await Promise.all([getCachedJson<Manifest>("manifest.json"), getCachedJson<Vocab>("attributes.json")]);
        if (m && v && !started) { log("network is slow – starting from the manifest saved on this device"); start(m, v); }
      })();
      try {
        if (getSettings().mode !== "ghproxy") await probeAssetBase(); // ghproxy mode does not need the edge function
        const [m, v] = await Promise.all([fetchJson<Manifest>("manifest.json"), fetchJson<Vocab>("attributes.json")]);
        start(m, v);
      } catch (e) {
        await fallback;
        if (!started) setBootErr(e instanceof Error ? e.message : String(e));
      }
    })();
    webgpuUsable().then((g) => { setGpu(g); if (g.ok && !g.f16) setPrecision("fp32"); });
  }, [log]);

  const generate = useCallback(async (opts?: { noise?: Float32Array; seed?: number; mask?: Float32Array }) => {
    const p = pipe.current;
    if (!p || busy) return;
    setBusy(true); setErr(null); setResult(null);
    p.precision = precision;
    const onProg: Progress = ({ name, loaded, total, phase }) => setDl((d) => ({ ...d, [name]: { loaded, total, phase } }));
    try {
      const t0 = performance.now();
      const useSeed = opts?.seed ?? seed;
      const mask = opts?.mask ?? (variant === "maskrefine" ? maskRef.current?.read() ?? null : null);
      const r = await p.generate({
        variant, decoder, labels, seed: useSeed, mask, noise: opts?.noise, choice, lowMemory, onProgress: onProg,
        onLoad: (w) => setStage(`Loading ${w}`),
        onStage: (s) => { setStage(s === "sampling" ? "Sampling" : "Decoding"); setStep(null); },
        onStep: (i, n) => setStep([i, n]),
      });
      const cv = document.createElement("canvas");
      cv.width = r.image.width; cv.height = r.image.height;
      cv.getContext("2d")!.putImageData(r.image, 0, 0);
      const url = cv.toDataURL("image/png");
      setResult({ url, timings: r.timings, backend: r.backend, decoder: r.decoder, seed: useSeed, variant });
      setGallery((g) => [{ url, seed: useSeed }, ...g].slice(0, 12));
      log(`done in ${((performance.now() - t0) / 1000).toFixed(1)}s (DiT ${(r.timings.dit / 1000).toFixed(2)}s, VAE ${(r.timings.decode / 1000).toFixed(2)}s, ${r.decoder === "taef2" ? "TAEF2" : "VAE"})`);
      return r;
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      log(`ERROR ${msg}`);
      if (/NaN\/Inf|output is constant/.test(msg) && precision === "fp16" && p.backend === "webgpu") {
        log("fp16 produced NaN/Inf – retrying with fp32 GPU precision");
        setPrecision("fp32"); p.precision = "fp32";
        setBusy(false); setErr("fp16 overflowed on this GPU – switched to fp32, press Generate again.");
        return;
      }
      setErr(msg);
    } finally {
      setBusy(false); setStage(""); setStep(null);
    }
  }, [busy, choice, decoder, labels, log, lowMemory, precision, seed, variant]);

  // debug / test hook
  useEffect(() => {
    (window as any).__legit = { generate, pipe: () => pipe.current, setLabels, setVariant, setChoice, setDecoder, setPrecision, setLowMemory, logs: () => logs };
  });

  /** the vocabulary the Studio's attribute controls use: the mask-refine students have their own */
  const studioVocab = variant === "maskrefine" && maskVocab ? maskVocab : vocab;
  const changeVariant = useCallback((v: Variant) => {
    setVariant(v);
    const target = v === "maskrefine" && maskVocab ? maskVocab : vocab;
    if (target) setLabels((l) => sanitize(target, l));
  }, [maskVocab, vocab]);

  const setField = (g: "global" | "local", f: string, val: string) =>
    setLabels((l) => { const n = { ...l[g] }; if (val) n[f] = val; else delete n[f]; return { ...l, [g]: n }; });

  const urlFor = (m: "studio" | "feed") => (m === "feed" ? "#feed" : location.pathname + location.search);
  const switchMode = useCallback((m: "studio" | "feed") => {
    setMode(m);
    if (m === "feed") setFeedSeen(true);
    history.replaceState(history.state, "", urlFor(m));
  }, []);
  // The URL follows the tab.  Closing the feed viewer pops a history entry asynchronously (back button / swipe / "Edit in Studio"),
  // which can land on an entry whose URL belongs to the other tab – put it right again.
  const modeRef = useRef(mode);
  modeRef.current = mode;
  useEffect(() => {
    const fix = (e: PopStateEvent) => { if (!e.state?.legitViewer) history.replaceState(null, "", urlFor(modeRef.current)); };
    window.addEventListener("popstate", fix);
    return () => window.removeEventListener("popstate", fix);
  }, []);

  const openInStudio = useCallback((it: FeedItem) => {
    // a card made by the mask-refine model goes back as mask-refine (its attributes are in that vocabulary), with its pose
    // silhouette if it had one; a plain one as the original student
    const asRefine = it.variant === "maskrefine" && !!maskVocab;
    setLabels(it.labels); setSeed(it.seed); setVariant(asRefine ? "maskrefine" : "original");
    if (asRefine && it.mask) setTimeout(() => maskRef.current?.load(it.mask!), 0);
    switchMode("studio");
    window.scrollTo(0, 0);
  }, [switchMode, maskVocab]);

  const localFields = useMemo(() => (studioVocab ? sortedFields(studioVocab, "local") : []), [studioVocab]);
  const groups = useMemo(() => {
    const used = new Set<string>();
    const gs = GROUPS.map((g) => { const f = localFields.filter(g.match); f.forEach((x) => used.add(x)); return { title: g.title, fields: f }; });
    const rest = localFields.filter((f) => !used.has(f));
    if (rest.length) gs.push({ title: "Other", fields: rest });
    return gs;
  }, [localFields]);

  const totalDl = Object.values(dl);
  const dlBusy = busy && totalDl.some((d) => d.phase !== "cache" && d.loaded < d.total);
  const gpuLabel = gpu == null ? "checking WebGPU…" : gpu.ok ? `WebGPU${gpu.adapter ? ` · ${gpu.adapter}` : ""}${gpu.f16 ? " · f16" : ""}` : `No WebGPU (${gpu.reason ?? "unsupported"}) → CPU/Wasm`;

  return (
    <div className="min-h-screen bg-[radial-gradient(ellipse_at_top,rgba(192,38,211,0.14),transparent_55%)]">
      <header className={`mx-auto px-3 pb-1 pt-[max(0.75rem,env(safe-area-inset-top))] sm:px-5 sm:pt-6 ${mode === "feed" ? "max-w-[1800px] sm:px-6" : "max-w-6xl"}`}>
        <div className="flex items-center justify-between gap-2">
          <h1 className="min-w-0 truncate text-lg font-semibold tracking-tight text-white sm:text-2xl">
            Legit-DiT <span className="text-fuchsia-400">· LiteRT</span> <span className="hidden font-normal text-zinc-500 sm:inline">web demo</span>
          </h1>
          <nav className="flex shrink-0 items-center gap-1.5 text-sm sm:gap-2">
            <div className="flex rounded-full border border-white/10 bg-white/5 p-0.5">
              {(["studio", "feed"] as const).map((m) => (
                <button key={m} onClick={() => switchMode(m)} className={`whitespace-nowrap rounded-full px-3 py-1.5 transition sm:px-3.5 sm:py-1 ${mode === m ? "bg-fuchsia-500/80 text-white" : "text-zinc-300 hover:text-white"}`}>
                  {m === "studio" ? "Studio" : <><span className="sm:hidden">Feed</span><span className="hidden sm:inline">Endless feed</span></>}
                </button>
              ))}
            </div>
            {!pwa.online && <span className="chip whitespace-nowrap !border-amber-400/40 !bg-amber-400/10 !py-1 text-xs text-amber-200" title="No network – saved models still work">offline</span>}
            {pwa.canInstall && !pwa.installed && <button className="chip whitespace-nowrap !py-1.5 text-xs" onClick={() => void promptInstall()} title="Install as an app">⤓ Install</button>}
            <a className="chip hidden sm:inline-block" href={REPO_URL} target="_blank" rel="noreferrer">GitHub</a>
            <a className="chip hidden sm:inline-block" href={RELEASE_PAGE} target="_blank" rel="noreferrer">Weights</a>
            <button className="chip relative !px-2.5 !py-1.5 text-base leading-none" onClick={() => setSettingsOpen(true)} aria-label="Settings: feed, download source and offline" title={pwa.updateReady ? "Settings – a new version is ready" : "Settings"}>⚙{pwa.updateReady && <span className="absolute -right-0.5 -top-0.5 h-2.5 w-2.5 rounded-full bg-fuchsia-400 ring-2 ring-[#0a0a0f]" />}</button>
          </nav>
        </div>
        <p className={`mt-1 text-xs text-zinc-400 sm:text-sm ${mode === "feed" ? "hidden sm:block" : "line-clamp-2 sm:line-clamp-none"}`}>{mode === "feed"
          ? "Endless feed: 4-step distilled previews, tap an image to re-generate it in 8 steps – all in your browser, installable and usable offline."
          : "8-step CFG-distilled DiT + TAEF2 / FLUX.2 VAE decoder, running fully in your browser. Weights stream from the GitHub pre-release."}</p>
      </header>
      {settingsOpen && (
        <Sheet title="Settings" onClose={() => setSettingsOpen(false)}>
          <div className="space-y-5">
            <FeedSettingsSection manifest={manifest} maskReady={!!maskVocab} />
            <FeedInferenceSection manifest={manifest} maskReady={!!maskVocab} studioPrecision={precision} choice={choice} lowMemory={lowMemory} />
            <OfflineSettings manifest={manifest} />
            <SourceSettings />
            <div className="flex gap-2 text-sm">
              <a className="chip flex-1 py-2 text-center" href={REPO_URL} target="_blank" rel="noreferrer">GitHub</a>
              <a className="chip flex-1 py-2 text-center" href={RELEASE_PAGE} target="_blank" rel="noreferrer">Weights release</a>
            </div>
          </div>
        </Sheet>
      )}

      {pwa.updateReady ? (
        <div className="fixed inset-x-3 bottom-[max(0.75rem,env(safe-area-inset-bottom))] z-[70] mx-auto flex max-w-md items-center gap-3 rounded-2xl border border-fuchsia-400/40 bg-zinc-950/95 px-4 py-3 text-sm shadow-2xl backdrop-blur animate-[sheet_.22s_ease-out_both]" role="status">
          <span className="min-w-0 flex-1 text-zinc-200">A new version is ready.<span className="block text-[11px] text-zinc-500">App code only – your saved models stay.</span></span>
          <button className="chip chip-on !py-1.5" onClick={applyUpdate}>Update</button>
        </div>
      ) : pwa.justUpdated && (
        <div className="fixed inset-x-3 bottom-[max(0.75rem,env(safe-area-inset-bottom))] z-[70] mx-auto flex max-w-md items-center gap-3 rounded-2xl border border-emerald-400/30 bg-zinc-950/95 px-4 py-3 text-sm shadow-2xl backdrop-blur animate-[sheet_.22s_ease-out_both]" role="status">
          <span className="min-w-0 flex-1 text-zinc-200">Updated to {buildLabel(BUILD)}.<span className="block text-[11px] text-zinc-500">from {pwa.justUpdated} · saved models were kept, nothing re-downloaded</span></span>
          <button className="chip !py-1.5" onClick={dismissJustUpdated}>OK</button>
        </div>
      )}

      {feedSeen && manifest && vocab && pipe.current && (
        <Feed manifest={manifest} vocab={vocab} maskVocab={maskVocab} pipe={pipe.current} active={mode === "feed"} choice={choice} precision={precision}
          lowMemory={lowMemory} log={log} onStudio={openInStudio} />
      )}
      {mode === "feed" && !manifest && !bootErr && <p className="mt-10 text-center text-sm text-zinc-500">Loading manifest…</p>}
      {mode === "feed" && bootErr && <div className="mx-auto mt-6 max-w-2xl px-5"><div className="card border-red-500/40 text-sm text-red-300">Could not load manifest / attributes: {bootErr}</div></div>}

      <main className={`mx-auto mt-5 grid max-w-6xl gap-5 px-5 pb-16 lg:grid-cols-[minmax(0,1fr)_380px] ${mode === "feed" ? "hidden" : ""}`}>
        {/* ------------------------------------------------ controls */}
        <section className="space-y-4">
          {bootErr && (
            <div className="card border-red-500/40 text-sm text-red-300">
              Could not load manifest / attributes from the release: {bootErr}
              <div className="mt-1 text-xs text-red-300/70">Deployed on Vercel the files are proxied by <code>/api/asset</code>. For local files use <code>?assets=/path/to/dir/</code>.</div>
            </div>
          )}

          <div className="card grid gap-4 sm:grid-cols-2">
            <div>
              <span className="label">Model</span>
              <div className="flex gap-2">
                {(["original", "maskrefine"] as Variant[]).map((v) => (
                  <button key={v} onClick={() => changeVariant(v)} className={`chip flex-1 py-2 text-sm ${variant === v ? "chip-on" : ""}`}>
                    {v === "original" ? "Original CFG 8" : "Mask-refine CFG 8"}
                  </button>
                ))}
              </div>
              <p className="mt-1.5 text-xs text-zinc-500">{variant === "maskrefine" ? "Optionally guided by a pose silhouette (draw on the right)." : "Text-attribute conditioned; no pose mask."}</p>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div className="col-span-2">
                <span className="label">Decoder (latent → image)</span>
                <div className="flex gap-2">
                  {(["taef2", "vae"] as DecoderKind[]).map((k) => {
                    const missing = !!manifest && !manifest.files[DECODER_FILES[k]];
                    const mbs = manifest?.files[DECODER_FILES[k]]?.bytes;
                    return (
                      <button key={k} disabled={missing} onClick={() => setDecoder(k)}
                        title={missing ? "not in the release" : undefined}
                        className={`chip flex-1 py-2 text-xs ${decoder === k ? "chip-on" : ""} ${missing ? "opacity-40" : ""}`}>
                        {DECODER_LABEL[k]}{mbs ? ` · ${mb(mbs)} MB` : ""}
                      </button>
                    );
                  })}
                </div>
                <p className="mt-1 text-xs text-zinc-500">
                  {decoder === "taef2" ? "TAEF2 fine-tuned on Legit-DiT data (distilled from the FLUX.2 VAE): ~35× smaller and much faster, close to the VAE." : "Original FLUX.2 VAE decoder: sharpest, but 200 MB and slow."}
                </p>
              </div>
              <div>
                <span className="label">Backend</span>
                <select className="field" value={choice} onChange={(e) => setChoice(e.target.value as BackendChoice)}>
                  <option value="auto">Auto (WebGPU if available)</option>
                  <option value="webgpu">WebGPU</option>
                  <option value="wasm">CPU (Wasm)</option>
                </select>
              </div>
              <div>
                <span className="label">GPU precision</span>
                <select className="field" value={precision} onChange={(e) => setPrecision(e.target.value as "fp16" | "fp32")}>
                  <option value="fp16" disabled={!!gpu?.ok && !gpu.f16}>fp16 (fast){gpu?.ok && !gpu.f16 ? " – needs shader-f16" : ""}</option>
                  <option value="fp32">fp32 (safe)</option>
                </select>
              </div>
              <label className="col-span-2 flex cursor-pointer items-center gap-2 text-xs text-zinc-400">
                <input type="checkbox" checked={lowMemory} onChange={(e) => setLowMemory(e.target.checked)} className="accent-fuchsia-400" />
                Low-memory mode (one model resident at a time; weights re-read from cache)
              </label>
              <div className="col-span-2">
                <span className="label">Seed</span>
                <div className="flex gap-2">
                  <input type="number" className="field" value={seed} onChange={(e) => setSeed(Math.max(0, Math.floor(+e.target.value || 0)))} />
                  <button className="chip" onClick={() => setSeed(Math.floor(Math.random() * 1e6))}>🎲</button>
                </div>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-white">Attributes</h2>
              <div className="flex flex-wrap gap-1.5 text-xs">
                {PRESETS.map((p) => <button key={p.name} className="chip" onClick={() => studioVocab && setLabels(sanitize(studioVocab, p.labels))}>{p.name}</button>)}
                <button className="chip" onClick={() => studioVocab && setLabels(randomLabels(studioVocab))}>🎲 Random</button>
              </div>
            </div>
            {!studioVocab ? <p className="text-sm text-zinc-500">Loading vocabulary…</p> : (
              <div className="space-y-4">
                <div>
                  <h3 className="mb-2 text-xs font-semibold text-fuchsia-300">Global</h3>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                    {sortedFields(studioVocab, "global").map((f) => (
                      <Select key={f} name={f} values={studioVocab.global[f]} value={labels.global[f] ?? ""} onChange={(v) => setField("global", f, v)} />
                    ))}
                  </div>
                </div>
                {groups.map((g) => (
                  <div key={g.title}>
                    <h3 className="mb-2 text-xs font-semibold text-fuchsia-300">{g.title}</h3>
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                      {g.fields.map((f) => (
                        <div key={f} className={f === "garment_description" ? "col-span-2 sm:col-span-3" : ""}>
                          <Select name={f} values={studioVocab.local[f]} value={labels.local[f] ?? ""} onChange={(v) => setField("local", f, v)} />
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* ------------------------------------------------ output */}
        <aside className="space-y-4 lg:sticky lg:top-4 lg:self-start">
          <div className="card">
            <div className="mx-auto aspect-[2/3] w-full max-w-[288px] overflow-hidden rounded-xl border border-white/10 bg-zinc-950">
              {result ? (
                <img src={result.url} alt="generated" className="h-full w-full object-cover [image-rendering:auto]" />
              ) : (
                <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center text-sm text-zinc-500">
                  {busy ? <div className="h-8 w-8 animate-spin rounded-full border-2 border-fuchsia-400 border-t-transparent" /> : <span className="text-3xl">🧦</span>}
                  <span>{busy ? stage || "Working…" : "Pick attributes and press Generate"}</span>
                </div>
              )}
            </div>

            <button
              disabled={busy || !manifest || !vocab}
              onClick={() => generate()}
              className="mt-4 w-full rounded-xl bg-gradient-to-r from-fuchsia-500 to-violet-500 px-4 py-3 text-sm font-semibold text-white shadow-lg shadow-fuchsia-900/30 transition enabled:hover:brightness-110 disabled:opacity-50"
            >
              {busy ? `${stage}${step ? ` ${step[0]}/${step[1]}` : "…"}` : "Generate"}
            </button>
            {step && <div className="mt-2 h-1.5 overflow-hidden rounded bg-white/10"><div className="h-full bg-fuchsia-400 transition-all" style={{ width: `${(step[0] / step[1]) * 100}%` }} /></div>}

            {err && <p className="mt-3 break-words rounded-lg bg-red-500/10 p-2 text-xs text-red-300">{err}</p>}

            {result && (
              <div className="mt-3 flex items-center justify-between text-xs text-zinc-400">
                <span>{result.backend} · DiT {(result.timings.dit / 1000).toFixed(1)}s · {result.decoder === "taef2" ? "TAEF2" : "VAE"} {(result.timings.decode / 1000).toFixed(1)}s</span>
                <a className="chip" href={result.url} download={`legit-${result.variant}-${result.seed}.png`}>Save PNG</a>
              </div>
            )}

            {(dlBusy || (busy && totalDl.length > 0)) && (
              <div className="mt-3 space-y-1.5">
                {Object.entries(dl).map(([name, d]) => (
                  <div key={name} className="text-[11px] text-zinc-400">
                    <div className="flex justify-between"><span className="truncate">{name}</span><span>{d.phase === "cache" ? "cached" : d.phase === "verify" ? "verifying" : `${mb(d.loaded)}/${mb(d.total)} MB`}</span></div>
                    <div className="h-1 overflow-hidden rounded bg-white/10"><div className="h-full bg-violet-400" style={{ width: `${(d.loaded / Math.max(d.total, 1)) * 100}%` }} /></div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className={`card ${variant === "maskrefine" ? "" : "hidden"}`}>
            <h2 className="mb-2 flex items-center justify-between text-sm font-semibold text-white">Pose mask <span className="text-xs font-normal text-zinc-500">{hasMask ? "active" : "empty = no guidance"}</span></h2>
            <MaskEditor ref={maskRef} onChange={setHasMask} />
          </div>

          {gallery.length > 1 && (
            <div className="card">
              <h2 className="mb-2 text-sm font-semibold text-white">History</h2>
              <div className="grid grid-cols-4 gap-2">
                {gallery.map((g, i) => <img key={i} src={g.url} title={`seed ${g.seed}`} className="aspect-[2/3] w-full cursor-pointer rounded-md object-cover" onClick={() => setResult((r) => r && { ...r, url: g.url, seed: g.seed })} />)}
              </div>
            </div>
          )}

          <div className="card text-xs text-zinc-400">
            <div className="flex items-center gap-2"><span className={`h-2 w-2 rounded-full ${gpu?.ok ? "bg-emerald-400" : "bg-amber-400"}`} />{gpuLabel}</div>
            {runtimeInfo() && <div className="mt-1 text-zinc-500">LiteRT.js runtime: {runtimeInfo()}</div>}
            {manifest && <div className="mt-1 text-zinc-500">Weights: {Object.keys(manifest.files).length} files · DiT step {Object.values(manifest.files).find((f: any) => f.checkpoint_step)?.["checkpoint_step" as never] ?? "?"}</div>}
            <details className="mt-2">
              <summary className="cursor-pointer text-zinc-300">Log</summary>
              <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap text-[10px] text-zinc-500">{logs.join("\n") || "—"}</pre>
              <button className="chip mt-1" onClick={async () => { await clearWeightCache(); log("weight cache cleared"); setDl({}); }}>Clear cached weights</button>
            </details>
          </div>
        </aside>
      </main>
    </div>
  );
}

function Select({ name, values, value, onChange }: { name: string; values: string[]; value: string; onChange: (v: string) => void }) {
  return (
    <label className="block">
      <span className="label">{pretty(name)}</span>
      <select className="field" value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">— unset —</option>
        {values.map((v) => <option key={v} value={v}>{pretty(v)}</option>)}
      </select>
    </label>
  );
}
