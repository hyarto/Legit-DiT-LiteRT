import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import type { Manifest } from "../lib/assets";
import type { Vocab } from "../lib/attributes";
import { prefetchScreens, hqFile, hqSteps, feedSteps, isAnime, ANIME_ATTRIBUTES_FILE, MODEL_LABEL, type FeedFlavor, type HqKind } from "../lib/config";
import { currentModel, getFeedModel, setDomain, subscribeModel } from "../lib/model";
import { fetchJson } from "../lib/assets";
import { isAnimeVocab } from "../lib/animefeed";
import { DomainSwitch, ModelPicker } from "./ModelPicker";
import { getFeedSettings, resolveFlavor, setFeedSettings, subscribeFeedSettings } from "../lib/feedSettings";
import { tasteOf } from "../lib/foryou";
import { POSE_EVERY, POSE_WINDOW, poseHead, upcomingEntries } from "../lib/posestream";
import { legMask, RigError } from "../lib/legrig";
import { TastePanel } from "./Taste";
import { FeedEngine, type EngineStatus, type Key } from "../lib/engine";
import { FeedStore, themesOf, bestUrl, geometry, masonry, quality, type FeedItem, type ThemeId } from "../lib/feed";
import type { BackendChoice, Pipeline } from "../lib/pipeline";
import { webgpuUsable } from "../lib/pipeline";
import { chooseBatch, getBenchState, getFeedPerf, markFp16Bad, subscribeBench, subscribeFeedPerf } from "../lib/feedPerf";
import { Crossfade, Viewer } from "./Viewer";

interface Props {
  manifest: Manifest;
  /** the mask-refine students' vocabulary (attributes-maskrefine.json) */
  vocab: Vocab;
  pipe: Pipeline;
  active: boolean;
  choice: BackendChoice;
  precision: "fp16" | "fp32";
  lowMemory: boolean;
  log: (m: string) => void;
  onStudio: (it: FeedItem) => void;
}

const mb = (n: number) => (n / 1e6).toFixed(0);
/** `?feedseed=N` pins the card sequence (used by the batch-vs-single parity test) */
const FIXED_SEED = typeof location !== "undefined" ? Number(new URLSearchParams(location.search).get("feedseed")) || 0 : 0;
const newSeed = () => FIXED_SEED || Math.floor(Math.random() * 1e9) + 1;

export function Feed({ manifest, vocab, pipe, active, choice, precision, lowMemory, log, onStudio }: Props) {
  // Settings → Endless feed → mask guidance: Feather Mix V2 students + a pre-rendered leg-pose silhouette per card
  const fset = useSyncExternalStore(subscribeFeedSettings, getFeedSettings);
  /** what the feed runs: Aspen / Vinca (legs) or Anime Aspen (Legs / Anime switch, Settings and the chips share it): a switch builds a fresh engine + cards, like the mask setting */
  const model = useSyncExternalStore(subscribeModel, getFeedModel);
  const anime = isAnime(model);
  // the anime students take no silhouette: always the "refine" (attributes-only) flavour
  const flavor: FeedFlavor = anime ? "refine" : resolveFlavor(fset);
  const smooth = fset.smooth;
  // the anime vocabulary is only fetched when the anime feed is opened
  const [animeVocab, setAnimeVocab] = useState<Vocab | null>(null);
  useEffect(() => {
    if (!anime || animeVocab) return;
    let off = false;
    fetchJson<Vocab>(ANIME_ATTRIBUTES_FILE).then((v) => { if (!off) setAnimeVocab(v); }).catch((e) => {
      log(`anime vocabulary: ${e instanceof Error ? e.message : e} → back to the leg feed`);
      if (!off) setDomain("leg", false);
    });
    return () => { off = true; };
  }, [anime, animeVocab, log]);
  const feedVocab = anime && animeVocab ? animeVocab : vocab;
  const taste = tasteOf(anime ? "anime" : "leg");
  const [theme, setTheme] = useState<ThemeId>("mix");
  const [store, setStore] = useState(() => new FeedStore(feedVocab, newSeed(), "mix", flavor));
  const [hqKind, setHqKind] = useState<HqKind>(lowMemory || !manifest.files[hqFile(flavor, "cfg8", model)] ? "cfg4" : "cfg8");
  const [engine, setEngine] = useState<FeedEngine | null>(null);
  const [openId, setOpenId] = useState<number | null>(null);
  const [hud, setHud] = useState(false);
  // Settings → Endless feed → Inference: feed-only GPU precision + batch size (+ memory budget they are checked against)
  const perf = useSyncExternalStore(subscribeFeedPerf, getFeedPerf);
  const bench = useSyncExternalStore(subscribeBench, getBenchState);
  const [gpu, setGpu] = useState<{ ok: boolean; f16: boolean; adapter: string } | null>(null);
  useEffect(() => { let off = false; webgpuUsable().then((g) => { if (!off) setGpu({ ok: g.ok, f16: !!g.f16, adapter: g.adapter ?? "" }); }); return () => { off = true; }; }, []);
  const adapter = gpu?.adapter ?? "";
  const effPrecision: "fp16" | "fp32" = perf.precision === "auto" ? (precision === "fp16" && !perf.fp16Bad.includes(adapter) ? "fp16" : "fp32") : perf.precision;
  const backendHint = choice === "wasm" || !gpu?.ok ? "wasm" : "webgpu";
  const bc = chooseBatch(perf, manifest, flavor, effPrecision, hqKind, adapter, backendHint);
  const engineCfg = useRef({ batch: 1, precision: effPrecision });
  const [menuId, setMenuId] = useState<number | null>(null);
  const [tasteOpen, setTasteOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const toastTimer = useRef<ReturnType<typeof setTimeout>>(undefined);
  useSyncExternalStore(taste.subscribe, taste.snapshot);
  const tasteStats = taste.stats, tasteActive = taste.active;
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
    // the benchmark needs the GPU for itself (one model at a time, nothing else resident) → the feed lets go while it runs
    if (!active || !gpu || bench.running) return;
    if (anime && !animeVocab) return; // wait for the anime vocabulary (the cards are made from it)
    // the Studio's models are not needed while browsing – free the GPU memory
    pipe.dispose();
    pipe.precision = effPrecision;
    let eng = engineRef.current;
    let hq = hqKind;
    if ((eng && (eng.flavor !== flavor || eng.model !== model)) || storeRef.current.flavor !== flavor || isAnimeVocab(storeRef.current.vocab) !== anime || (storeRef.current.items[0] && storeRef.current.items[0].variant !== model)) {
      // the mask setting or the model changed: other weights / guidance, other kind of cards → fresh engine and batch
      eng?.dispose(); eng = null; engineRef.current = null; setEngine(null);
      const s = new FeedStore(feedVocab, newSeed(), "mix", flavor);
      storeRef.current.revoke(); storeRef.current = s;
      setOpenId(null); setTheme("mix"); setStore(s);
      savedScroll.current = 0; window.scrollTo({ top: 0 });
      if (!manifest.files[hqFile(flavor, "cfg8", model)] && hqKind === "cfg8") { hq = "cfg4"; setHqKind("cfg4"); }
    }
    if (eng && (engineCfg.current.batch !== bc.batch || engineCfg.current.precision !== effPrecision)) {
      // another batch size / precision: the compiled models change, the cards stay (unfinished ones simply restart)
      eng.dispose(); eng = null; engineRef.current = null; setEngine(null);
    }
    if (!eng) {
      engineCfg.current = { batch: bc.batch, precision: effPrecision };
      eng = new FeedEngine(pipe, manifest, feedVocab, storeRef.current, choice, hq, flavor, { batch: bc.batch, model });
      eng.log = log;
      eng.onFp16Fail = () => markFp16Bad(adapter);
      eng.setSmooth(getFeedSettings().smooth);
      engineRef.current = eng;
      setEngine(eng);
    }
    eng.pause(false);
    eng.init().catch((e) => log(`feed init failed: ${e instanceof Error ? e.message : e}`));
    return () => { eng?.pause(true); eng?.release(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, flavor, model, gpu, bench.running, bc.batch, effPrecision, animeVocab]);

  useEffect(() => () => { engineRef.current?.dispose(); engineRef.current = null; }, []);

  // mask-guided: silhouettes of the poses that are about to join the live window are rendered in idle slices (a handful of
  // common build / shoe combinations each), so the cards that use them find the CPU rasteriser's work already done
  const poseTick = Math.floor(store.items.length / POSE_EVERY);
  useEffect(() => {
    if (!active || flavor !== "mask") return;
    let stop = false;
    const todo = upcomingEntries(store.feedSeed, store.items.length, POSE_EVERY * 4).flatMap((e) =>
      (["athletic", "slim", "curvy"] as const).flatMap((build) => (["sneaker", "flat", "heel", "boot"] as const).map((shoe) => ({ pose: e.pose, yaw: e.yaw, pitch: e.pitch, ...(e.jitter ? { jitter: e.jitter } : {}), build, shoe }))));
    (async () => {
      for (const spec of todo) {
        if (stop) return;
        await new Promise<void>((r) => ((window as any).requestIdleCallback ? (window as any).requestIdleCallback(() => r(), { timeout: 400 }) : setTimeout(r, 30)));
        if (stop) return;
        try { legMask(spec); } catch (e) { if (!(e instanceof RigError)) throw e; }
      }
    })();
    return () => { stop = true; };
  }, [active, flavor, store, poseTick]);
  useEffect(() => { engine?.setHqKind(hqKind); }, [engine, hqKind]);
  // low-power smooth-scroll mode: the engine only works while the page stands still
  useEffect(() => { engine?.setSmooth(smooth); }, [engine, smooth]);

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

  // how far below the viewer cards are generated ahead: N whole screens (1 on the slow Wasm backend; smooth-scroll mode looks much further ahead)
  const prefetch = prefetchScreens(status.backend === "wasm", smooth);

  // endless: keep placeholders laid out far enough below the viewer (one *screen* of cards at a time)
  useEffect(() => {
    if (!active) return;
    if (layout.height < relScroll() + size.vh * (prefetch + 2)) store.appendSpread(g.perScreen);
  }, [active, layout.height, bucket, size.vh, g.perScreen, store, relScroll, version, prefetch]);

  // what to generate: the current screen first, then up to N whole screens below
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

  const say = useCallback((m: string) => {
    setToast(m); clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToast(null), 2200);
  }, []);
  useEffect(() => () => clearTimeout(toastTimer.current), []);

  /** like / dislike a card (menu, viewer, keyboard); the same verdict again takes it back */
  const rate = useCallback((id: number, y: 1 | -1) => {
    const st = storeRef.current, it = st.items[id];
    if (!it) return;
    const was = it.rating;
    st.rate(id, y);
    setMenuId(null);
    const after = st.items[id]?.rating;
    const forYou = st.theme === "mix" && st.taste.enabled;
    say(!after ? "Rating removed" : (after === 1 ? "Liked 👍" : "Not for me 👎") + (forYou && was !== after ? " · For you is adapting" : ""));
  }, [say]);

  useEffect(() => {
    if (menuId == null) return;
    const k = (e: KeyboardEvent) => { if (e.key === "Escape") setMenuId(null); };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [menuId]);
  useEffect(() => { setMenuId(null); }, [store, active]);

  useEffect(() => { (window as any).__feed = { store, engine, status, geometry: g, layout, taste, poseHead: poseHead(n) }; });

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
            <DomainSwitch manifest={manifest} />
            {themesOf(anime).map((t) => (
              <button key={String(t.id)} className={`chip shrink-0 whitespace-nowrap py-1.5 text-sm ${theme === t.id ? "chip-on" : ""}`} onClick={() => restart(t.id)}
                title={t.id === "mix" ? (tasteActive ? "Personalised by your 👍 / 👎 – long-press a card to rate it" : "Random mix – long-press a card (or open it) and tap 👍 / 👎 to teach it your taste") : undefined}>
                {t.id === "mix" && tasteActive ? "✨ " : ""}{t.name}
              </button>
            ))}
            <button className="chip shrink-0 whitespace-nowrap py-1.5 text-sm" onClick={() => restart(theme)} title="new random batch">🎲 Shuffle</button>
            <button className={`chip shrink-0 whitespace-nowrap py-1.5 text-sm ${tasteOpen ? "chip-on" : ""}`} aria-pressed={tasteOpen} onClick={() => setTasteOpen((v) => !v)} title="What the For-you feed has learned about you">
              🎯 Taste{tasteStats.n > 0 ? <span className="ml-1 text-[11px] text-zinc-400">👍{tasteStats.likes} 👎{tasteStats.dislikes}</span> : null}
            </button>
            {!anime && (
              <button
                className={`chip shrink-0 whitespace-nowrap py-1.5 text-sm ${flavor === "mask" ? "chip-on" : ""}`}
                aria-pressed={flavor === "mask"}
                onClick={() => setFeedSettings({ mask: flavor !== "mask" })}
                title="Silhouette-guided feed (default): a leg-pose silhouette per card. Off = attributes only (also in Settings)"
              >🦵 Mask guide</button>
            )}
            {!anime && <ModelPicker manifest={manifest} compact />}
            {anime && <span className="chip !cursor-default shrink-0 whitespace-nowrap py-1.5 text-[11px] text-zinc-400" title={`${MODEL_LABEL.anime}: ${feedSteps(model)}-step previews, ${hqSteps(model)}-step refine, original TAEF2 decoder`}>🎀 {MODEL_LABEL.anime} · {feedSteps(model)}/{hqSteps(model)} steps</span>}
          </div>
          {/* low-power smooth-scroll toggle: outside the sideways chip strip so it is always on screen (also in Settings → Endless feed → Scrolling) */}
          <button
            className={`chip shrink-0 whitespace-nowrap py-1.5 text-sm ${smooth ? "chip-on" : ""}`}
            aria-pressed={smooth}
            aria-label="Low-power smooth scroll"
            onClick={() => { setFeedSettings({ smooth: !smooth }); say(smooth ? "Smooth scroll off" : `Smooth scroll on · generates only while you are not scrolling, ${prefetchScreens(status.backend === "wasm", true)} screens ahead`); }}
            title="Low-power smooth-scroll mode: the feed only generates while you are not scrolling (at full speed, with a deeper look-ahead)"
          >
            <span className={smooth && status.holding ? "opacity-60" : ""}>🐢</span><span className="ml-1 hidden sm:inline">Smooth scroll{smooth ? " · on" : ""}</span>{smooth && <span className="ml-1 text-[11px] sm:hidden">on</span>}
          </button>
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
      {status.phase === "loading" && <LoadBanner s={status} />}

      <div ref={wrapRef} className="relative mx-auto w-full max-w-[1800px]" style={{ height: layout.height }}>
        {visible.map((i) => {
          const it = store.items[i], p = layout.pos[i];
          return <Card key={`${store.feedSeed}:${it.id}`} it={it} p={p} menu={menuId === it.id}
            onMenu={(m) => setMenuId(m ? it.id : null)} onRate={(y) => rate(it.id, y)}
            onOpen={() => { if (menuId != null) setMenuId(null); else if (it.state === "ready") setOpenId(it.id); }} />;
        })}
      </div>

      {hud && <Hud prefetch={prefetch} s={status} g={g} hqKind={hqKind} setHqKind={setHqKind} manifest={manifest} flavor={flavor} n={n} head={poseHead(Math.max(0, visible.length ? visible[visible.length - 1] : 0))} onClose={() => setHud(false)} />}

      {tasteOpen && (
        <div className="fixed inset-x-0 bottom-0 z-40 max-h-[70vh] overflow-y-auto rounded-t-2xl border border-white/10 bg-zinc-950/95 p-4 pb-[max(1rem,env(safe-area-inset-bottom))] shadow-2xl backdrop-blur animate-[sheet_.2s_ease-out_both] sm:inset-x-auto sm:bottom-auto sm:right-4 sm:top-[3.6rem] sm:w-[340px] sm:rounded-2xl">
          <TastePanel onClose={() => setTasteOpen(false)} />
        </div>
      )}

      {toast && (
        <div className="pointer-events-none fixed inset-x-0 bottom-[calc(5.5rem+env(safe-area-inset-bottom))] z-[60] sm:bottom-6 flex justify-center px-4" role="status">
          <div className="rounded-full border border-white/10 bg-zinc-900/95 px-4 py-2 text-xs text-white shadow-xl backdrop-blur animate-[pop_.2s_ease-out_both]">{toast}</div>
        </div>
      )}

      {open && engine && (
        <Viewer item={open} engine={engine} onClose={() => setOpenId(null)} onPrev={readyIds(-1)} onNext={readyIds(1)} onStudio={(it) => { setOpenId(null); onStudio(it); }}
          onRate={(y) => rate(open.id, y)} onSeen={() => storeRef.current.opened(open.id)} />
      )}
    </div>
  );
}

const noopSub = () => () => {};
const NO_STATUS = { phase: "idle" } as EngineStatus;
const noStatus = () => NO_STATUS;

// ---------------------------------------------------------------- card
const LONG_PRESS_MS = 420;

function Card({ it, p, menu, onMenu, onRate, onOpen }: {
  it: FeedItem; p: { x: number; y: number; w: number; h: number }; menu: boolean;
  onMenu: (open: boolean) => void; onRate: (y: 1 | -1) => void; onOpen: () => void;
}) {
  const url = bestUrl(it);
  const q = quality(it);
  const fresh = it.readyAt != null && performance.now() - it.readyAt < 900;
  const ready = it.state === "ready";

  // long-press (touch / pen / held mouse button) or right-click / the long-press context menu of Android opens the rate menu
  const press = useRef<{ x: number; y: number; t: ReturnType<typeof setTimeout> } | null>(null);
  const fired = useRef(false);
  const cancel = () => { if (press.current) { clearTimeout(press.current.t); press.current = null; } };
  useEffect(() => cancel, []);
  const onDown = (e: React.PointerEvent) => {
    if (!ready || (e.pointerType === "mouse" && e.button !== 0)) return;
    cancel(); fired.current = false;
    press.current = {
      x: e.clientX, y: e.clientY,
      t: setTimeout(() => { press.current = null; fired.current = true; try { navigator.vibrate?.(12); } catch { /* not supported */ } onMenu(true); }, LONG_PRESS_MS),
    };
  };
  const onMove = (e: React.PointerEvent) => { const s = press.current; if (s && Math.hypot(e.clientX - s.x, e.clientY - s.y) > 10) cancel(); };
  const verdict = (y: 1 | -1) => (e: React.SyntheticEvent) => { e.stopPropagation(); onRate(y); };

  return (
    <div
      role="button"
      tabIndex={ready ? 0 : -1}
      aria-disabled={!ready}
      aria-label={`${it.title}${it.rating === 1 ? " (liked)" : it.rating === -1 ? " (not for me)" : ""}`}
      onPointerDown={onDown} onPointerMove={onMove} onPointerUp={cancel} onPointerCancel={cancel} onPointerLeave={cancel}
      onContextMenu={(e) => { e.preventDefault(); if (!ready) return; if (press.current) fired.current = true; /* touch: the finger-up that follows must not open the card */ cancel(); onMenu(true); }}
      onClick={() => { if (fired.current) { fired.current = false; return; } onOpen(); }}
      onKeyDown={(e) => {
        if (!ready) return;
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onOpen(); }
        else if (e.key === "l" || e.key === "L") onRate(1);
        else if (e.key === "d" || e.key === "D") onRate(-1);
      }}
      className={`group absolute left-0 top-0 select-none overflow-hidden rounded-2xl bg-zinc-900 text-left outline-none ring-1 transition-[scale,opacity,filter] duration-200 ${ready ? "cursor-zoom-in hover:scale-[1.015] active:scale-[0.97]" : ""} focus-visible:ring-2 focus-visible:ring-fuchsia-400 [-webkit-touch-callout:none] [-webkit-user-select:none] ${it.rating === 1 ? "ring-fuchsia-400/60" : "ring-white/5"} ${it.rating === -1 ? "opacity-45 saturate-50" : ""}`}
      // position via the individual `translate` property (applied *before* `scale`), not `transform`: with `transform`, the hover/active `scale`
      // would also multiply the x/y offset, so cards far from the top-left drifted right/down much more than the ones near it
      style={{ translate: `${p.x}px ${p.y}px`, width: p.w, height: p.h }}
    >
      {url ? (
        // `Crossfade` decodes the new picture (8-step) off-screen and fades it in over the old one – no flash on upgrade
        <div className={`absolute inset-0 ${fresh ? "animate-[xfade_.45s_ease-out_both]" : ""}`}><Crossfade src={url} /></div>
      ) : (
        <div className="relative h-full w-full overflow-hidden" style={{ background: `linear-gradient(160deg, ${it.tint}, #14141c 75%)` }}>
          {(it.state === "sampling" || it.state === "decoding") && <div className="absolute inset-0 animate-[shimmer_1.8s_linear_infinite] bg-[linear-gradient(110deg,transparent_30%,rgba(255,255,255,0.07)_50%,transparent_70%)] bg-[length:200%_100%]" />}
          <div className="absolute inset-x-0 bottom-0 p-2.5 text-[10px] text-white/50">
            {it.state === "error" ? <span className="text-red-300/80" title={it.err}>failed</span> : it.state === "queued" ? "queued" : it.state === "decoding" ? "decoding" : `sampling ${it.step}/${feedSteps(it.variant)}`}
            <div className="mt-1 h-0.5 overflow-hidden rounded bg-white/10"><div className="h-full bg-white/40 transition-all" style={{ width: `${it.state === "decoding" ? 100 : (it.step / feedSteps(it.variant)) * 85}%` }} /></div>
          </div>
        </div>
      )}
      {url && (
        <>
          <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/70 to-transparent p-2.5 pt-8 text-[11px] capitalize text-white opacity-0 transition-opacity group-hover:opacity-100">{it.title}</div>
          {q >= 2 && <span className="pointer-events-none absolute right-2 top-2 rounded-full bg-black/55 px-1.5 py-0.5 text-[9px] font-medium text-white/80 backdrop-blur">{hqSteps(it.variant)}-step</span>}
          {it.rating !== undefined && (
            <span className={`pointer-events-none absolute left-2 top-2 flex h-6 w-6 items-center justify-center rounded-full text-[12px] backdrop-blur ${it.rating === 1 ? "bg-fuchsia-500/80" : "bg-black/65"}`}>{it.rating === 1 ? "♥" : "👎"}</span>
          )}
          {/* desktop: quick buttons on hover (touch: long-press) */}
          {!menu && (
            <div className="absolute left-2 top-2 hidden gap-1.5 opacity-0 transition-opacity group-hover:opacity-100 [@media(hover:hover)]:flex">
              {it.rating === undefined && (
                <>
                  <button tabIndex={-1} aria-label="like" title="Like (L)" className="flex h-7 w-7 items-center justify-center rounded-full bg-black/60 text-sm backdrop-blur hover:bg-fuchsia-500/80" onPointerDown={(e) => e.stopPropagation()} onClick={verdict(1)}>♥</button>
                  <button tabIndex={-1} aria-label="not for me" title="Not for me (D)" className="flex h-7 w-7 items-center justify-center rounded-full bg-black/60 text-sm backdrop-blur hover:bg-zinc-700" onPointerDown={(e) => e.stopPropagation()} onClick={verdict(-1)}>👎</button>
                </>
              )}
            </div>
          )}
        </>
      )}
      {menu && (
        <div className="absolute inset-0 z-10 flex animate-[xfade_.15s_ease-out_both] flex-col items-center justify-center gap-3 bg-black/65 backdrop-blur-[2px]" onPointerDown={(e) => e.stopPropagation()}>
          <div className="text-[11px] font-medium text-white/80">Teach For you</div>
          <div className="flex items-center gap-3">
            <button aria-label="like" aria-pressed={it.rating === 1} className={`flex h-14 w-14 items-center justify-center rounded-full text-2xl shadow-lg transition active:scale-90 ${it.rating === 1 ? "bg-fuchsia-500" : "bg-white/15 hover:bg-white/25"}`} onClick={verdict(1)}>👍</button>
            <button aria-label="not for me" aria-pressed={it.rating === -1} className={`flex h-14 w-14 items-center justify-center rounded-full text-2xl shadow-lg transition active:scale-90 ${it.rating === -1 ? "bg-zinc-600" : "bg-white/15 hover:bg-white/25"}`} onClick={verdict(-1)}>👎</button>
          </div>
          <div className="text-[10px] text-white/50">tap outside to cancel</div>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- banners / HUD
function LoadBanner({ s }: { s: EngineStatus }) {
  const parts = (["fast", "dec"] as Key[]).map((k) => ({ k, m: s.models[k] }));
  return (
    <div className="mx-auto mt-4 max-w-xl px-4">
      <div className="card text-sm text-zinc-300">
        <div className="mb-2 font-medium text-white">Loading the feed models…</div>
        {parts.map(({ k, m }) => (
          <div key={k} className="mb-1.5 text-[11px] text-zinc-400">
            <div className="flex justify-between"><span>{k === "fast" ? `${feedSteps(currentModel())}-step DiT (${MODEL_LABEL[currentModel()]} ${isAnime(currentModel()) ? "cfg6" : "cfg4"})` : "TAEF2 decoder"}</span>
              <span>{m.state === "downloading" ? `${mb(m.loaded)}/${mb(m.total)} MB` : m.state === "compiling" ? "compiling…" : m.state === "ready" ? "ready" : m.state === "downloaded" ? "downloaded" : m.state === "error" ? "error" : "…"}</span></div>
            <div className="h-1 overflow-hidden rounded bg-white/10"><div className="h-full bg-violet-400 transition-all" style={{ width: `${m.state === "ready" || m.state === "compiling" ? 100 : (m.loaded / Math.max(m.total, 1)) * 100}%` }} /></div>
          </div>
        ))}
        <p className="mt-2 text-[11px] text-zinc-500">Weights come from the GitHub pre-release and are cached in your browser after the first visit.</p>
      </div>
    </div>
  );
}

function Hud({ prefetch, s, g, hqKind, setHqKind, manifest, flavor, n, head, onClose }: {
  prefetch: number; s: EngineStatus; g: ReturnType<typeof geometry>; hqKind: HqKind; setHqKind: (k: HqKind) => void; manifest: Manifest; flavor: FeedFlavor; n: number; head: number; onClose: () => void;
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
            st.state === "downloading" ? <span title={st.note}>{`${mb(st.loaded)}/${mb(st.total)} MB`}{st.note ? <span className="text-amber-300"> · retrying</span> : null}</span> :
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
        {row("fast", `${feedSteps(currentModel())}-step DiT · ${MODEL_LABEL[currentModel()]} ${isAnime(currentModel()) ? "cfg6" : "cfg4"}`)}
        {row("dec", isAnime(currentModel()) ? "TAEF2 decoder (original)" : "TAEF2 decoder")}
        {row("hq", `${hqSteps(currentModel())}-step DiT · ${MODEL_LABEL[currentModel()]} ${s.hqKind === "cfg8" ? (isAnime(currentModel()) ? "cfg12" : "cfg8") : isAnime(currentModel()) ? "cfg6×12" : "cfg4×8"}`)}
      </div>
      <div className="mt-2 border-t border-white/5 pt-2 text-[11px] text-zinc-500">
        {s.backend ?? "…"} · {s.precision}{s.batch > 1 ? ` · batch ${s.batch}` : ""} · {n} cards laid out · {g.cols}×{Math.round(g.perScreen / g.cols)} per screen
        <div className="mt-0.5 truncate">{s.busy ? `working: ${s.busy}` : "idle"}</div>
        {flavor === "mask" && <div className="mt-0.5">pose stream: {head + 1} poses introduced · live window #{Math.max(0, head - POSE_WINDOW + 1) + 1}–#{head + 1}</div>}
      </div>
      {s.smooth && <div className="mt-2 text-[11px] text-emerald-300/80">🐢 smooth scroll · {s.holding ? "on hold while scrolling" : "generating at full speed"} · {prefetch} screens ahead</div>}
      <div className="mt-2 flex items-center gap-2 text-[11px] text-zinc-400">
        {hqSteps(currentModel())}-step model
        {(["cfg8", "cfg4"] as HqKind[]).map((k) => (
          <button key={k} disabled={k === "cfg8" && !manifest.files[hqFile(flavor, "cfg8", currentModel())]} onClick={() => setHqKind(k)} className={`chip !py-0.5 text-[11px] ${hqKind === k ? "chip-on" : ""}`}>{isAnime(currentModel()) ? (k === "cfg8" ? "cfg12" : "cfg6×12 (less memory)") : k === "cfg8" ? "cfg8" : "cfg4×8 (less memory)"}</button>
        ))}
      </div>
    </div>
  );
}
