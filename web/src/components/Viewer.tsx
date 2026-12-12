import { useCallback, useEffect, useRef, useState } from "react";
import { pretty } from "../lib/attributes";
import { feedSteps, hqSteps, isAnime } from "../lib/config";
import type { FeedEngine } from "../lib/engine";
import { bestUrl, quality, type FeedItem } from "../lib/feed";

/**
 * Shows `src`; when `src` changes the new image is decoded first and then faded in *on top of* the old one
 * (identical geometry), so replacing the 4-step preview by the 8-step image has no flash, no jump and no loading state.  Used by the viewer and by the feed cards.
 */
export function Crossfade({ src, className = "" }: { src: string; className?: string }) {
  const [layers, setLayers] = useState<{ src: string; key: number }[]>([{ src, key: 0 }]);
  const counter = useRef(0);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const top = layers[layers.length - 1].src;

  useEffect(() => {
    if (src === top) return;
    let alive = true;
    const img = new Image();
    img.src = src;
    img.decode().catch(() => {}).then(() => {
      if (!alive) return;
      setLayers((l) => [...l, { src, key: ++counter.current }]);
      // prune the covered layers once the fade is over.  The timer lives in a ref: the effect's own cleanup
      // runs as soon as `top` changes and must not cancel it (that used to leave every old layer stacked up).
      clearTimeout(timer.current);
      timer.current = setTimeout(() => setLayers((l) => l.slice(-1)), 750);
    });
    return () => { alive = false; };
  }, [src, top]);
  useEffect(() => () => clearTimeout(timer.current), []);

  return (
    <>
      {layers.map((l, i) => (
        <img key={l.key} src={l.src} alt="" draggable={false}
          className={`absolute inset-0 h-full w-full select-none object-cover ${className} ${i > 0 ? "animate-[xfade_.6s_ease-out_both]" : ""}`} />
      ))}
    </>
  );
}

const Dot = ({ on, busy }: { on: boolean; busy?: boolean }) => (
  <span className={`inline-block h-2 w-2 shrink-0 rounded-full ${on ? "bg-emerald-400" : busy ? "animate-pulse bg-fuchsia-400" : "bg-zinc-600"}`} />
);

const SWIPE_X = 64, SWIPE_Y = 96;

export function Viewer({ item, engine, onClose, onPrev, onNext, onStudio, onRate, onSeen }: {
  item: FeedItem; engine: FeedEngine; onClose: () => void; onPrev?: () => void; onNext?: () => void; onStudio: (it: FeedItem) => void;
  /** like / dislike this card (the same verdict again takes it back) */
  onRate: (y: 1 | -1) => void;
  /** the card has been looked at for a while – a weak positive signal for the For-you model */
  onSeen: () => void;
}) {
  // dwell: a card that stays open for 2 s counts as (weakly) liked unless the user rated it
  const seenRef = useRef(onSeen);
  seenRef.current = onSeen;
  useEffect(() => { const t = setTimeout(() => seenRef.current(), 2000); return () => clearTimeout(t); }, [item.id]);
  // kick off the 8-step re-generation immediately; cancelled when the viewer closes / moves on.  `tries` re-runs it after a failure.
  const [tries, setTries] = useState(0);
  useEffect(() => engine.refine(item.id), [engine, item.id, tries]);

  // direction the next image enters from (set only when navigating, so the entrance animation never replays)
  const [slide, setSlide] = useState<1 | -1 | 0>(0);
  // true for the render right after a swipe: the dragged card is replaced by the next one, so the drag offset must reset *instantly*
  const [snap, setSnap] = useState(false);
  const go = (dir: 1 | -1, swiped = false) => {
    const f = dir > 0 ? onNext : onPrev;
    if (!f) return;
    setSlide(dir);
    if (swiped) setSnap(true);
    f();
  };
  useEffect(() => {
    if (!snap) return;
    const id = requestAnimationFrame(() => requestAnimationFrame(() => setSnap(false)));
    return () => cancelAnimationFrame(id);
  }, [snap, item.id]);

  // the latest callbacks, so the listeners below are registered once
  const cb = useRef({ onClose, go, onRate });
  cb.current = { onClose, go, onRate };

  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.key === "Escape") cb.current.onClose();
      else if (e.key === "ArrowLeft") cb.current.go(-1);
      else if (e.key === "ArrowRight") cb.current.go(1);
      else if (e.key === "l" || e.key === "L") cb.current.onRate(1);
      else if (e.key === "d" || e.key === "D") cb.current.onRate(-1);
    };
    window.addEventListener("keydown", k);
    // Lock the page behind the viewer.  `scrollbar-gutter: stable` (index.css) keeps the layout width constant, so the
    // masonry underneath does not reflow when the scrollbar disappears.
    const root = document.documentElement;
    const prev = root.style.overflow;
    root.style.overflow = "hidden";
    return () => { window.removeEventListener("keydown", k); root.style.overflow = prev; };
  }, []);

  // The system back button / back gesture closes the viewer instead of leaving the app (matters in the installed PWA).
  // The entry is pushed one tick late so React StrictMode's throw-away first mount never touches the history.
  useEffect(() => {
    let pushed = false;
    const t = setTimeout(() => { history.pushState({ legitViewer: true }, "", location.href); pushed = true; }, 0);
    const pop = () => { pushed = false; cb.current.onClose(); };
    window.addEventListener("popstate", pop);
    return () => {
      clearTimeout(t);
      window.removeEventListener("popstate", pop);
      if (pushed && history.state?.legitViewer) history.back();
    };
  }, []);

  // ------------------------------------------------------------ swipe: ←/→ switch image, ↓ closes
  const [drag, setDrag] = useState<{ dx: number; dy: number } | null>(null);
  const start = useRef<{ x: number; y: number; id: number; axis: "x" | "y" | null } | null>(null);

  const onDown = (e: React.PointerEvent) => {
    if (e.pointerType === "mouse") return; // desktop uses buttons / keys
    if (start.current) return;             // a second finger must not hijack the gesture
    start.current = { x: e.clientX, y: e.clientY, id: e.pointerId, axis: null };
    try { (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId); } catch { /* synthetic / already-ended pointer */ }
  };
  const onMove = (e: React.PointerEvent) => {
    const s = start.current;
    if (!s || s.id !== e.pointerId) return;
    const dx = e.clientX - s.x, dy = e.clientY - s.y;
    if (!s.axis && Math.hypot(dx, dy) > 8) s.axis = Math.abs(dx) > Math.abs(dy) ? "x" : "y";
    if (s.axis === "x") setDrag({ dx: (dx > 0 ? onPrev : onNext) ? dx : dx * 0.25, dy: 0 });
    else if (s.axis === "y") setDrag({ dx: 0, dy: Math.max(dy, dy * 0.2) });
  };
  const onUp = (e: React.PointerEvent) => {
    const s = start.current;
    if (!s || s.id !== e.pointerId) return;
    start.current = null;
    const dx = e.clientX - s.x, dy = e.clientY - s.y;
    setDrag(null);
    if (s.axis === "x" && dx < -SWIPE_X && onNext) go(1, true);
    else if (s.axis === "x" && dx > SWIPE_X && onPrev) go(-1, true);
    else if (s.axis === "y" && dy > SWIPE_Y) onClose();
  };
  const cancelDrag = () => { start.current = null; setDrag(null); };

  const q = quality(item);
  const url = bestUrl(item);
  const r = item.rstage;
  const failed = r === "error";
  const working = !failed && q < 2;
  const HQ_STEPS = hqSteps(item.variant), PREVIEW_STEPS = feedSteps(item.variant), anime = isAnime(item.variant);
  const stepsText = r === "wait-model" ? (item.rmsg ?? `waiting for the ${HQ_STEPS}-step model…`) : r === "decoding" ? "decoding…" : `${item.rstep}/${HQ_STEPS}`;
  const mobileStatus = q === 2 ? `${HQ_STEPS}-step ✓ · ${item.rw ?? 192}×${item.rh ?? 288}` : failed ? `${HQ_STEPS}-step failed` : r === "wait-model" ? (item.rmsg ?? `loading ${HQ_STEPS}-step…`) : r === "decoding" ? `${HQ_STEPS}-step · decoding…` : `${HQ_STEPS}-step ${item.rstep}/${HQ_STEPS}`;

  const download = useCallback(() => {
    if (!url) return;
    const a = document.createElement("a");
    a.href = url;
    a.download = `legit-${item.seed}-${q === 2 ? "8step.png" : "4step.jpg"}`;
    document.body.appendChild(a); a.click(); a.remove();
  }, [url, item.seed, q]);

  const dragStyle = drag
    ? { transform: `translate(${drag.dx}px, ${drag.dy}px) rotate(${drag.dx / 40}deg) scale(${1 - Math.min(Math.abs(drag.dy), 300) / 1500})`, transition: "none" }
    : snap ? { transition: "none" } : { transition: "transform .22s ease-out" };
  const backdropOpacity = drag ? Math.max(0.35, 1 - Math.max(drag.dy, 0) / 450) : 1;

  return (
    <div className="fixed inset-0 z-50 flex touch-none items-center justify-center overscroll-contain p-3 animate-[xfade_.18s_ease-out_both] md:p-4" onClick={onClose} role="dialog" aria-modal="true" aria-label={item.title}>
      <div className="absolute inset-0 bg-black/90 backdrop-blur-md transition-opacity" style={{ opacity: backdropOpacity }} />

      <div className="relative flex max-h-full items-center justify-center gap-5 pb-[calc(72px+env(safe-area-inset-bottom))] pt-[env(safe-area-inset-top)] md:pb-0 md:pt-0" onClick={(e) => e.stopPropagation()}>
        {/* image */}
        <div style={dragStyle} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={cancelDrag}>
          <div
            key={item.id}
            className={`viewer-img relative overflow-hidden rounded-2xl bg-zinc-900 shadow-2xl shadow-black/60 ring-1 ring-white/10 ${slide === 0 ? "animate-[pop_.22s_ease-out_both]" : slide === 1 ? "animate-[slideL_.25s_ease-out_both]" : "animate-[slideR_.25s_ease-out_both]"}`}
            style={{ aspectRatio: "2 / 3" }}
          >
            {url && <Crossfade key={item.id} src={url} />}
            {/* like / not for me – teaches the For-you feed (keys L / D) */}
            <div className="absolute bottom-3 right-3 z-10 flex flex-col gap-2" onPointerDown={(e) => e.stopPropagation()}>
              <button aria-label="like" aria-pressed={item.rating === 1} title="Like (L)" onClick={() => onRate(1)}
                className={`flex h-11 w-11 items-center justify-center rounded-full text-xl shadow-lg backdrop-blur transition active:scale-90 ${item.rating === 1 ? "bg-fuchsia-500" : "bg-black/55 hover:bg-black/75"}`}>👍</button>
              <button aria-label="not for me" aria-pressed={item.rating === -1} title="Not for me (D)" onClick={() => onRate(-1)}
                className={`flex h-11 w-11 items-center justify-center rounded-full text-xl shadow-lg backdrop-blur transition active:scale-90 ${item.rating === -1 ? "bg-zinc-600" : "bg-black/55 hover:bg-black/75"}`}>👎</button>
            </div>
            {/* quiet progress hairline along the bottom edge – the only trace of the background refinement */}
            {working && (
              <div className="absolute inset-x-0 bottom-0 h-0.5 bg-white/10">
                <div className="h-full bg-fuchsia-400/80 transition-all duration-300" style={{ width: `${r === "decoding" ? 96 : (item.rstep / HQ_STEPS) * 90}%` }} />
              </div>
            )}
          </div>
        </div>

        {/* panel (desktop) */}
        <div className="hidden w-[330px] shrink-0 space-y-3 md:block">
          <div className="card">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="text-sm font-semibold capitalize text-white">{item.title}</div>
                <div className="text-xs text-zinc-500">seed {item.seed} · #{item.id + 1}</div>
              </div>
              <button className="chip" onClick={onClose} aria-label="close">✕</button>
            </div>
            <ul className="mt-3 space-y-2 text-xs">
              <li className="flex items-center gap-2 text-zinc-300"><Dot on />{PREVIEW_STEPS}-step preview <span className="text-zinc-500">{anime ? "cfg6 · TAEF2 (original)" : "cfg4 · TAEF2"}</span></li>
              <li className="flex items-center gap-2 text-zinc-300"><Dot on={!!item.hq} busy={!item.hq && !failed} />{HQ_STEPS}-step image
                <span className="text-zinc-500">{item.hq ? `${anime ? (engine.hqKind === "cfg8" ? "cfg12" : "cfg6×12") : engine.hqKind === "cfg8" ? "cfg8" : "cfg4×8"} · TAEF2` : failed ? "failed" : stepsText}</span></li>
            </ul>
            {failed && (
              <div className="mt-2 rounded-lg bg-red-500/10 p-2 text-[11px] text-red-300">
                <p className="break-words">{item.rmsg ?? `${HQ_STEPS}-step generation failed`}</p>
                <button className="chip mt-1.5 !py-0.5" onClick={() => setTries((n) => n + 1)}>Retry</button>
              </div>
            )}
            <div className="mt-3 text-[11px] text-zinc-500">showing {item.rw ?? 192}×{item.rh ?? 288}{q === 2 ? " · final" : " · preview"}</div>
          </div>

          <div className="card">
            <div className="flex flex-wrap gap-1.5 text-[11px]">
              {Object.entries(item.labels.global).map(([k, v]) => <span key={k} className="chip" title={pretty(k)}>{pretty(v)}</span>)}
              {Object.entries(item.labels.local).map(([k, v]) => <span key={k} className="chip !bg-transparent" title={pretty(k)}>{pretty(k).replace(/^(garment|hosiery|shoe|leg|anime) /, "")}: {pretty(v)}</span>)}
            </div>
          </div>

          <div className="flex gap-2">
            <button className={`chip flex-1 py-2 text-sm ${item.rating === 1 ? "chip-on" : ""}`} onClick={() => onRate(1)} aria-pressed={item.rating === 1}>👍 Like</button>
            <button className={`chip flex-1 py-2 text-sm ${item.rating === -1 ? "chip-on" : ""}`} onClick={() => onRate(-1)} aria-pressed={item.rating === -1}>👎 Not for me</button>
          </div>
          <div className="flex gap-2">
            <button className="chip flex-1 py-2 text-sm" onClick={() => go(-1)} disabled={!onPrev}>←</button>
            <button className="chip flex-[2] py-2 text-sm" onClick={download}>Save {q === 2 ? "PNG" : "preview"}</button>
            {!anime && <button className="chip flex-[2] py-2 text-sm" onClick={() => onStudio(item)}>Edit in Studio</button>}
            <button className="chip flex-1 py-2 text-sm" onClick={() => go(1)} disabled={!onNext}>→</button>
          </div>
        </div>
      </div>

      {/* mobile: close button + bottom bar (never covers the picture – the image box leaves room for it) */}
      <button className="absolute right-3 top-[max(0.75rem,env(safe-area-inset-top))] flex h-10 w-10 items-center justify-center rounded-full bg-black/55 text-lg text-white backdrop-blur md:hidden" onClick={(e) => { e.stopPropagation(); onClose(); }} aria-label="close">✕</button>
      <div className="absolute inset-x-0 bottom-0 flex items-center gap-2 border-t border-white/10 bg-zinc-950/85 px-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] pt-2.5 backdrop-blur md:hidden" onClick={(e) => e.stopPropagation()}>
        <button className="chip !px-3.5 !py-2.5 text-base leading-none" onClick={() => go(-1)} disabled={!onPrev} aria-label="previous">‹</button>
        <div className="min-w-0 flex-1 px-1">
          <div className="truncate text-xs font-medium capitalize text-white">{item.title}</div>
          <div className={`truncate text-[11px] ${failed ? "text-red-300" : "text-zinc-400"}`}>{mobileStatus}</div>
        </div>
        {failed && <button className="chip !py-2.5 text-sm" onClick={() => setTries((n) => n + 1)}>Retry</button>}
        <button className="chip !px-3.5 !py-2.5 text-base leading-none" onClick={() => go(1)} disabled={!onNext} aria-label="next">›</button>
        <button className="chip !py-2.5 text-sm" onClick={download}>Save</button>
        {!anime && <button className="chip !py-2.5 text-sm" onClick={() => onStudio(item)}>Studio</button>}
      </div>
    </div>
  );
}
