import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import type { Manifest } from "../lib/assets";
import type { Vocab } from "../lib/attributes";
import { PREFETCH_SCREENS, PREFETCH_SCREENS_WASM, feedFile, flavorModel, hqFile, type FeedFlavor, type HqKind } from "../lib/config";
import { getFeedSettings, resolveFlavor, setFeedSettings, subscribeFeedSettings } from "../lib/feedSettings";
import { prewarmMasks } from "../lib/legrig";
import { FeedEngine, type EngineStatus, type Key } from "../lib/engine";
import { FeedStore, THEMES, bestUrl, geometry, masonry, quality, type FeedItem, type ThemeId } from "../lib/feed";
import type { BackendChoice, Pipeline } from "../lib/pipeline";
import { Crossfade, Viewer } from "./Viewer";

interface Props {
  manifest: Manifest;
  vocab: Vocab;
  /** the mask-refine students' vocabulary (null until loaded / not in the release) */
  maskVocab: Vocab | null;
  pipe: Pipeline;
  active: boolean;
  choice: BackendChoice;
  precision: "fp16" | "fp32";
  lowMemory: boolean;
  log: (m: string) => void;
  onStudio: (it: FeedItem) => void;
}

const mb = (n: number) => (n / 1e6).toFixed(0);
const newSeed = () => Math.floor(Math.random() * 1e9) + 1;

export function Feed({ manifest, vocab, maskVocab, pipe, active, choice, precision, lowMemory, log, onStudio }: Props) {
  // Settings → Endless feed → mask guidance: Feather Mix V2 students + a pre-rendered leg-pose silhouette per card
  const fset = useSyncExternalStore(subscribeFeedSettings, getFeedSettings);
  const maskAvailable = !!maskVocab && !!manifest.files[feedFile("mask")];
  const flavor: FeedFlavor = resolveFlavor(fset, maskAvailable);
  const feedVocab = flavorModel(flavor) === "maskrefine" ? maskVocab! : vocab;
  const [theme, setTheme] = useState<ThemeId>("mix");
  const [store, setStore] = useState(() => new FeedStore(feedVocab, newSeed(), "mix", flavor));
  const [hqKind, setHqKind] = useState<HqKind>(lowMemory || !manifest.files[hqFile(flavor, "cfg8")] ? "cfg4" : "cfg8");
  const [engine, setEngine] = useState<FeedEngine | null>(null);
  const [openId, setOpenId] = useState<number | null>(null);
  const [hud, setHud] = useState(false);
  const [size, setSize] = useState({ w: typeof window !== "undefined" ? window.innerWidth : 1200, vh: typeof window !== "undefined" ? window.innerHeight : 800 });
  const [bucket, setBucket] = useState(0);
  const wrapRef = useRef<HTMLDivElement>(null);
  const savedScroll = useRef(0);
  const storeRef = useRef(store);
  storeRef.current = store;

  const version = useSyncExternalStore(store.subscribe, store.snapshot);
  const status = useSyncExternalStore(engine ? engine.subscribe : noopSub, engine ? engine.getStatus : noStatus);

  // ------------------------------------------------------------ engine lifecycle
  const engineRef = useRef<FeedEngine | null>(null);
  useEffect(() => {
    if (!active) return;
    // the Studio's models are not needed while browsing – free the GPU memory
    pipe.dispose();
    pipe.precision = precision;
    let eng = engineRef.current;
    let hq = hqKind;
    if ((eng && eng.flavor !== flavor) || storeRef.current.flavor !== flavor) {
      // the mask setting changed: other models, other vocabulary, other kind of cards → fresh engine and batch
      eng?.dispose(); eng = null; engineRef.current = null; setEngine(null);
      const s = new FeedStore(feedVocab, newSeed(), "mix", flavor);
      storeRef.current.revoke(); storeRef.current = s;
      setOpenId(null); setTheme("mix"); setStore(s);
      savedScroll.current = 0; window.scrollTo({ top: 0 });
      if (!manifest.files[hqFile(flavor, "cfg8")] && hqKind === "cfg8") { hq = "cfg4"; setHqKind("cfg4"); }
    }
    if (!eng) {
      eng = new FeedEngine(pipe, manifest, feedVocab, storeRef.current, choice, hq, flavor);
      eng.log = log;
      engineRef.current = eng;
      setEngine(eng);
    }
    eng.pause(false);
    eng.init().catch((e) => log(`feed init failed: ${e instanceof Error ? e.message : e}`));
    return () => { eng?.pause(true); eng?.release(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, flavor]);

  useEffect(() => () => { engineRef.current?.dispose(); engineRef.current = null; }, []);

  // pre-render the pose pool (every cached pose × view for the common builds / shoes) in idle slices, so cards never wait for the CPU rasteriser
  useEffect(() => {
    if (!active || flavor !== "mask") return;
    const w = prewarmMasks(["athletic", "slim", "curvy"], ["sneaker", "flat", "heel", "boot"]);
    return w.cancel;
  }, [active, flavor]);
  useEffect(() => { engine?.setHqKind(hqKind); }, [engine, hqKind]);

  // ------------------------------------------------------------ viewport
  useEffect(() => {
    // Mobile browsers resize the viewport whenever the URL bar slides in/out; treat that (small, same width) as no change,
    // otherwise the layout would be recomputed on every scroll gesture.
    const onResize = () => setSize((s) => {
      const w = wrapRef.current?.clientWidth || s.w, vh = window.innerHeight;
      return w === s.w && Math.abs(vh - s.vh) < 160 ? s : { w, vh };
    });
    window.addEventListener("resize", onResize);
    const ro = new ResizeObserver(() => { const w = wrapRef.current?.clientWidth; if (w) setSize((s) => (s.w === w ? s : { ...s, w })); });
    if (wrapRef.current) ro.observe(wrapRef.current);
    onResize();
    return () => { window.removeEventListener("resize", onResize); ro.disconnect(); };
  }, []);

  const relScroll = useCallback(() => {
    const el = wrapRef.current;
    return el ? window.scrollY - (el.getBoundingClientRect().top + window.scrollY) : window.scrollY;
  }, []);

  useEffect(() => {
    if (!active) return;
    let raf = 0;
    const onScroll = () => {
      if (raf) return;
      raf = requestAnimationFrame(() => { raf = 0; setBucket(Math.floor(relScroll() / (size.vh * 0.5))); });
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    return () => { window.removeEventListener("scroll", onScroll); if (raf) cancelAnimationFrame(raf); };
  }, [active, relScroll, size.vh]);

  // Keep each tab's own scroll position.  The position is recorded from scroll events *while the feed is shown*: reading
  // `scrollY` when the feed is being hidden is too late (the page has already been re-laid out and clamped to the Studio's height).
  useLayoutEffect(() => {
    if (!active) return;
    window.scrollTo(0, savedScroll.current);
    const rec = () => { savedScroll.current = window.scrollY; };
    window.addEventListener("scroll", rec, { passive: true });
    return () => window.removeEventListener("scroll", rec);
  }, [active]);

  // ------------------------------------------------------------ layout: how many cards per screen follows from the window's aspect ratio
  const g = useMemo(() => geometry(size.w, size.vh), [size.w, size.vh]);
  const n = store.items.length;
  const layout = useMemo(() => masonry(store.items.map((i) => i.crop), g), [n, store, g]); // eslint-disable-line react-hooks/exhaustive-deps

  // endless: keep placeholders laid out far enough below the viewer (one *screen* of cards at a time)
  useEffect(() => {
    if (!active) return;
    if (layout.height < relScroll() + size.vh * (PREFETCH_SCREENS + 2)) store.append(g.perScreen);
  }, [active, layout.height, bucket, size.vh, g.perScreen, store, relScroll, version]);

  // what to generate: the current screen first, then up to N whole screens below (only 1 on the slow Wasm backend)
  const prefetch = status.backend === "wasm" ? PREFETCH_SCREENS_WASM : PREFETCH_SCREENS;
  useEffect(() => {
    if (!engine || !active) return;
    const rel = relScroll();
    const winTop = rel - size.vh, winBot = rel + size.vh * (1 + prefetch);
    const cand: { id: number; key: number }[] = [];
    let pending = 0;
    store.items.forEach((it, i) => {
      if (it.state === "ready" || it.state === "error") return;
      const p = layout.pos[i];
      if (!p) return;
      const top = p.y, bot = p.y + p.h;
      if (bot < winTop || top > winBot) return;
      const inView = bot > rel && top < rel + size.vh;
      if (inView) pending++;
      cand.push({ id: i, key: inView ? top : top > rel ? 1e7 + top : 2e7 + (rel - top) });
    });
    cand.sort((a, b) => a.key - b.key);
    engine.setWanted(cand.map((c) => c.id), pending);
  }, [engine, active, store, layout, bucket, size.vh, version, prefetch, relScroll, status.phase]);

  // ------------------------------------------------------------ actions
  const restart = useCallback((t: ThemeId, seed = newSeed()) => {
    const s = new FeedStore(feedVocab, seed, t, flavor);
    storeRef.current.revoke(); // the old batch is gone – free its pictures
    setOpenId(null); setTheme(t); setStore(s);
    engineRef.current?.setStore(s);
    savedScroll.current = 0;
    window.scrollTo({ top: 0 });
  }, [feedVocab, flavor]);

  useEffect(() => { (window as any).__feed = { store, engine, status, geometry: g, layout }; });

  // ------------------------------------------------------------ render
  const rel = relScroll();
  const lo = rel - size.vh * 1.5, hi = rel + size.vh * 2.5;
  const visible: number[] = [];
  store.items.forEach((_, i) => { const p = layout.pos[i]; if (p && p.y + p.h > lo && p.y < hi) visible.push(i); });

  const open = openId != null ? store.items[openId] : null;
  const readyIds = (dir: 1 | -1) => {
    if (openId == null) return undefined;
    for (let i = openId + dir; i >= 0 && i < store.items.length; i += dir) if (store.items[i].state === "ready") return () => setOpenId(i);
    return undefined;
  };

  return (
    <div className={active ? "" : "hidden"}>
      {/* sticky bar: theme chips scroll sideways, the status pill stays visible */}
      <div className="sticky top-0 z-30 border-b border-white/5 bg-[#0a0a0f]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1800px] items-center gap-2 px-3 py-2 sm:px-6 sm:py-2.5">
          <div className="no-scrollbar flex min-w-0 flex-1 items-center gap-2 overflow-x-auto [mask-image:linear-gradient(to_right,black_calc(100%-24px),transparent)] pr-6">
            {THEMES.map((t) => (
              <button key={String(t.id)} className={`chip shrink-0 whitespace-nowrap py-1.5 text-sm ${theme === t.id ? "chip-on" : ""}`} onClick={() => restart(t.id)}>{t.name}</button>
            ))}
            <button className="chip shrink-0 whitespace-nowrap py-1.5 text-sm" onClick={() => restart(theme)} title="new random batch">🎲 Shuffle</button>
            <button
              className={`chip shrink-0 whitespace-nowrap py-1.5 text-sm ${flavorModel(flavor) === "maskrefine" ? "chip-on" : ""} ${maskAvailable ? "" : "opacity-40"}`}
              disabled={!maskAvailable}
              aria-pressed={flavorModel(flavor) === "maskrefine"}
              onClick={() => setFeedSettings({ model: flavorModel(flavor) === "maskrefine" ? "original" : "maskrefine" })}
              title={maskAvailable ? "Use the Feather Mix V2 mask-refine model for the feed (no silhouette needed – see Settings → Endless feed)" : "The release has no mask-refine feed model"}
            >🧬 Mask model</button>
            <button
              className={`chip shrink-0 whitespace-nowrap py-1.5 text-sm ${flavor === "mask" ? "chip-on" : ""} ${maskAvailable ? "" : "opacity-40"}`}
              disabled={!maskAvailable}
              aria-pressed={flavor === "mask"}
              onClick={() => setFeedSettings({ mask: flavor !== "mask" })}
              title={maskAvailable ? "Mask-guided feed: Feather Mix V2 students + a leg-pose silhouette per card (also in Settings)" : "The release has no mask-refine feed model"}
            >🦵 Mask guide</button>
          </div>
          <span className="hidden whitespace-nowrap text-xs text-zinc-500 lg:inline">{g.cols} cols · {g.perScreen} cards / screen</span>
          <button className="chip shrink-0 whitespace-nowrap py-1.5 text-xs" onClick={() => setHud((v) => !v)} aria-label="feed engine status">
            <span className={`mr-1.5 inline-block h-2 w-2 rounded-full ${status.phase === "ready" ? "bg-emerald-400" : status.phase === "error" ? "bg-red-400" : "animate-pulse bg-amber-400"}`} />
            {status.phase === "ready" ? <>{status.backend === "webgpu" ? "GPU" : "Wasm"}<span className="hidden sm:inline"> · {status.done} ready{status.rate > 0 ? ` · ${status.rate.toFixed(1)}/s` : ""}</span><span className="sm:hidden"> · {status.done}</span></> : status.phase === "error" ? "error" : "loading"}
          </button>
        </div>
      </div>

      {status.phase === "error" && (
        <div className="mx-auto mt-4 max-w-2xl px-4">
          <div className="card border-red-500/40 text-sm text-red-300">
            Feed could not start: {status.err}
            <div className="mt-2"><button className="chip" onClick={() => engine?.init().catch(() => {})}>Retry</button></div>
          </div>
        </div>
      )}
      {status.phase === "loading" && <LoadBanner s={status} flavor={flavor} />}

      <div ref={wrapRef} className="relative mx-auto w-full max-w-[1800px]" style={{ height: layout.height }}>
        {visible.map((i) => {
          const it = store.items[i], p = layout.pos[i];
          return <Card key={`${store.feedSeed}:${it.id}`} it={it} p={p} onOpen={() => it.state === "ready" && setOpenId(it.id)} />;
        })}
      </div>

      {hud && <Hud s={status} g={g} hqKind={hqKind} setHqKind={setHqKind} manifest={manifest} flavor={flavor} n={n} onClose={() => setHud(false)} />}

      {open && engine && (
        <Viewer item={open} engine={engine} onClose={() => setOpenId(null)} onPrev={readyIds(-1)} onNext={readyIds(1)} onStudio={(it) => { setOpenId(null); onStudio(it); }} />
      )}
    </div>
  );
}

const noopSub = () => () => {};
const NO_STATUS = { phase: "idle" } as EngineStatus;
const noStatus = () => NO_STATUS;

// ---------------------------------------------------------------- card
function Card({ it, p, onOpen }: { it: FeedItem; p: { x: number; y: number; w: number; h: number }; onOpen: () => void }) {
  const url = bestUrl(it);
  const q = quality(it);
  const fresh = it.readyAt != null && performance.now() - it.readyAt < 900;
  return (
    <button
      onClick={onOpen}
      disabled={it.state !== "ready"}
      aria-label={it.title}
      className="group absolute left-0 top-0 select-none overflow-hidden rounded-2xl bg-zinc-900 text-left outline-none ring-1 ring-white/5 transition-[scale] duration-200 enabled:cursor-zoom-in enabled:hover:scale-[1.015] enabled:active:scale-[0.97] focus-visible:ring-2 focus-visible:ring-fuchsia-400 [-webkit-touch-callout:none]"
      style={{ transform: `translate(${p.x}px, ${p.y}px)`, width: p.w, height: p.h }}
    >
      {url ? (
        // `Crossfade` decodes the new picture (8-step) off-screen and fades it in over the old one – no flash on upgrade
        <div className={`absolute inset-0 ${fresh ? "animate-[xfade_.45s_ease-out_both]" : ""}`}><Crossfade src={url} /></div>
      ) : (
        <div className="relative h-full w-full overflow-hidden" style={{ background: `linear-gradient(160deg, ${it.tint}, #14141c 75%)` }}>
          {(it.state === "sampling" || it.state === "decoding") && <div className="absolute inset-0 animate-[shimmer_1.8s_linear_infinite] bg-[linear-gradient(110deg,transparent_30%,rgba(255,255,255,0.07)_50%,transparent_70%)] bg-[length:200%_100%]" />}
          <div className="absolute inset-x-0 bottom-0 p-2.5 text-[10px] text-white/50">
            {it.state === "error" ? <span className="text-red-300/80" title={it.err}>failed</span> : it.state === "queued" ? "queued" : it.state === "decoding" ? "decoding" : `sampling ${it.step}/4`}
            <div className="mt-1 h-0.5 overflow-hidden rounded bg-white/10"><div className="h-full bg-white/40 transition-all" style={{ width: `${it.state === "decoding" ? 100 : (it.step / 4) * 85}%` }} /></div>
          </div>
        </div>
      )}
      {url && (
        <>
          <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/70 to-transparent p-2.5 pt-8 text-[11px] capitalize text-white opacity-0 transition-opacity group-hover:opacity-100">{it.title}</div>
          {q >= 2 && <span className="pointer-events-none absolute right-2 top-2 rounded-full bg-black/55 px-1.5 py-0.5 text-[9px] font-medium text-white/80 backdrop-blur">8-step</span>}
        </>
      )}
    </button>
  );
}

// ---------------------------------------------------------------- banners / HUD
function LoadBanner({ s, flavor }: { s: EngineStatus; flavor: FeedFlavor }) {
  const parts = (["fast", "dec"] as Key[]).map((k) => ({ k, m: s.models[k] }));
  return (
    <div className="mx-auto mt-4 max-w-xl px-4">
      <div className="card text-sm text-zinc-300">
        <div className="mb-2 font-medium text-white">Loading the feed models…</div>
        {parts.map(({ k, m }) => (
          <div key={k} className="mb-1.5 text-[11px] text-zinc-400">
            <div className="flex justify-between"><span>{k === "fast" ? `4-step DiT (${flavorModel(flavor) === "maskrefine" ? "mask-refine cfg4" : "cfg4"})` : "TAEF2 decoder"}</span>
              <span>{m.state === "downloading" ? `${mb(m.loaded)}/${mb(m.total)} MB` : m.state === "compiling" ? "compiling…" : m.state === "ready" ? "ready" : m.state === "downloaded" ? "downloaded" : m.state === "error" ? "error" : "…"}</span></div>
            <div className="h-1 overflow-hidden rounded bg-white/10"><div className="h-full bg-violet-400 transition-all" style={{ width: `${m.state === "ready" || m.state === "compiling" ? 100 : (m.loaded / Math.max(m.total, 1)) * 100}%` }} /></div>
          </div>
        ))}
        <p className="mt-2 text-[11px] text-zinc-500">Weights come from the GitHub pre-release and are cached in your browser after the first visit.</p>
      </div>
    </div>
  );
}

function Hud({ s, g, hqKind, setHqKind, manifest, flavor, n, onClose }: {
  s: EngineStatus; g: ReturnType<typeof geometry>; hqKind: HqKind; setHqKind: (k: HqKind) => void; manifest: Manifest; flavor: FeedFlavor; n: number; onClose: () => void;
}) {
  const row = (k: Key, label: string) => {
    const m = s.models[k];
    const alias = k === "hq" && s.hqKind === "cfg4";
    const st = alias ? s.models.fast : m;
    return (
      <div key={k} className="flex items-center justify-between gap-3 text-[11px]">
        <span className="text-zinc-300">{label}</span>
        <span className="text-right text-zinc-500">
          {alias ? (st.state === "ready" ? "shares the feed model" : "…") :
            st.state === "downloading" ? `${mb(st.loaded)}/${mb(st.total)} MB` :
            st.state === "ready" ? `ready${st.backend ? ` · ${st.backend}${st.backend === "webgpu" ? (st.full ? " ✓" : " (partial)") : ""}` : ""}` :
            st.state === "error" ? <span className="text-red-300" title={st.note}>error</span> : st.state}
        </span>
      </div>
    );
  };
  return (
    <div className="fixed inset-x-0 bottom-0 z-40 rounded-t-2xl border border-white/10 bg-zinc-950/95 p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] shadow-2xl backdrop-blur animate-[sheet_.2s_ease-out_both] sm:inset-x-auto sm:bottom-3 sm:left-3 sm:w-[300px] sm:rounded-2xl sm:pb-3">
      <div className="mb-2 flex items-center justify-between text-xs font-semibold text-white">Feed engine <button className="chip !py-0" onClick={onClose}>✕</button></div>
      <div className="space-y-1">
        {row("fast", flavorModel(flavor) === "maskrefine" ? "4-step DiT · mask-refine cfg4" : "4-step DiT · cfg4")}
        {row("dec", "TAEF2 decoder")}
        {row("hq", `8-step DiT · ${flavorModel(flavor) === "maskrefine" ? "mask-refine " : ""}${s.hqKind === "cfg8" ? "cfg8" : "cfg4×8"}`)}
      </div>
      <div className="mt-2 border-t border-white/5 pt-2 text-[11px] text-zinc-500">
        {s.backend ?? "…"} · {s.precision} · {n} cards laid out · {g.cols}×{Math.round(g.perScreen / g.cols)} per screen
        <div className="mt-0.5 truncate">{s.busy ? `working: ${s.busy}` : "idle"}</div>
      </div>
      <div className="mt-2 flex items-center gap-2 text-[11px] text-zinc-400">
        8-step model
        {(["cfg8", "cfg4"] as HqKind[]).map((k) => (
          <button key={k} disabled={k === "cfg8" && !manifest.files[hqFile(flavor, "cfg8")]} onClick={() => setHqKind(k)} className={`chip !py-0.5 text-[11px] ${hqKind === k ? "chip-on" : ""}`}>{k === "cfg8" ? "cfg8" : "cfg4×8 (less memory)"}</button>
        ))}
      </div>
    </div>
  );
}
