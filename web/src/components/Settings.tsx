import { TastePanel } from "./Taste";
import { POSE_EVERY, POSE_WINDOW } from "../lib/posestream";
import { useCallback, useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { cachedNames, clearWeightCache, deleteWeight, loadWeights, type Manifest } from "../lib/assets";
import { DECODER_FILES, DIT_FILE, FEED_DIT_FILE, FEED_MASK_DIT_FILE, GH_REPO, GH_TAG, HAS_EXPLICIT_BASE } from "../lib/config";
import { getFeedSettings, resolveFlavor, setFeedSettings, subscribeFeedSettings } from "../lib/feedSettings";
import { MASK_H, MASK_W, POSE_NAMES, legMask, maskToImageData } from "../lib/legrig";
import { ensureRuntime } from "../lib/pipeline";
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

/**
 * Settings → Endless feed.  Two independent choices:
 *   model     – which cfg4 student generates the cards: Original, or the Feather Mix V2 mask-refine model
 *   guidance  – attributes only, or a cached leg-pose silhouette per card (needs the mask-refine model)
 */
export function FeedSettingsSection({ manifest, maskReady }: { manifest: Manifest | null; maskReady: boolean }) {
  const fs = useSyncExternalStore(subscribeFeedSettings, getFeedSettings);
  const inRelease = !!manifest?.files[FEED_MASK_DIT_FILE];
  const available = inRelease && maskReady;
  const flavor = resolveFlavor(fs, available);
  const refine = flavor !== "plain", guided = flavor === "mask";
  const mb = (f: string) => (manifest?.files[f] ? fmtMb(manifest.files[f].bytes) : undefined);
  return (
    <section>
      <h3 className="label !mb-2">Endless feed</h3>

      <h4 className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-zinc-500">Feed model</h4>
      <div className="grid gap-2">
        <Choice sel={!refine} title="Original cfg4" badge={mb(FEED_DIT_FILE)} onClick={() => setFeedSettings({ model: "original" })}
          desc="The classic feed student with the original attribute vocabulary" />
        <Choice sel={refine} disabled={!available} title="Mask-refine cfg4 (Feather Mix V2)" badge={mb(FEED_MASK_DIT_FILE)} onClick={() => setFeedSettings({ model: "maskrefine" })}
          desc="Use the mask model as the feed model – works without any silhouette (it is simply told there is no mask) and with the larger mask-refine vocabulary. Its 8-step refine uses mask-refine cfg8" />
      </div>

      <h4 className="mb-1.5 mt-3 text-[11px] font-medium uppercase tracking-wide text-zinc-500">Guidance</h4>
      <div className="grid gap-2">
        <Choice sel={!guided} title="Attributes only" onClick={() => setFeedSettings({ mask: false })}
          desc={refine ? "Random attributes, no silhouette – the mask-refine model draws the legs on its own" : "Random attributes, no silhouette"} />
        <Choice sel={guided} disabled={!available} title="Silhouette-guided" onClick={() => setFeedSettings({ mask: true })}
          desc="Every card gets a leg-pose silhouette; leg build, shoe family and pose come from the mask, everything else is random but consistent with the garment. The poses evolve as you scroll down: new ones keep joining, old ones retire. Needs (and switches to) the mask-refine model" />
      </div>

      {!available && <p className="mt-2 text-[11px] text-amber-300/90">{inRelease ? "Loading the mask-refine vocabulary…" : "This release has no mask-refine feed model."}</p>}
      {available && (
        <details className="mt-2" open={guided}>
          <summary className="cursor-pointer text-[11px] text-zinc-400">Pose presets ({POSE_NAMES.length} base poses – each card draws from a sliding window of ever-new variations: {POSE_WINDOW} live at a time, one new every {POSE_EVERY} cards)</summary>
          <div className="mt-2 grid grid-cols-3 gap-2 sm:grid-cols-6">{POSE_NAMES.map((p) => <PoseThumb key={p} pose={p} />)}</div>
        </details>
      )}
      <p className="mt-2 text-[11px] text-zinc-500">Also switchable with the 🧬 / 🦵 buttons on the feed bar, or <code>?feedmodel=maskrefine</code>, <code>?mask=1</code> / <code>?mask=0</code> in the URL. Switching starts a fresh batch; the models you already saved stay saved.</p>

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
const MODEL_ROWS: { file: string; title: string; note: string }[] = [
  { file: FEED_DIT_FILE, title: "Feed model (cfg4)", note: "endless feed + its 8-step refine" },
  { file: FEED_MASK_DIT_FILE, title: "Feed model · Mask-refine cfg4", note: "mask-guided endless feed (Feather Mix V2)" },
  { file: DECODER_FILES.taef2, title: "TAEF2 decoder", note: "tiny latent → image decoder (feed + Studio)" },
  { file: DIT_FILE.original, title: "Studio · Original cfg8", note: "best 8-step quality" },
  { file: DIT_FILE.maskrefine, title: "Studio · Mask-refine cfg8", note: "pose-silhouette guidance" },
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
  const [saved, setSaved] = useState<Set<string>>(new Set());
  const [prog, setProg] = useState<Record<string, { loaded: number; total: number; phase: string }>>({});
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
        await loadWeights(f, manifest.files[f], (i) => setProg((p) => ({ ...p, [f]: { loaded: i.loaded, total: i.total, phase: i.phase } })));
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

  const essentials = [FEED_DIT_FILE, DECODER_FILES.taef2].filter((f) => manifest?.files[f]);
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
                      <div className="truncate text-[11px] text-zinc-500">{r.note}</div>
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
