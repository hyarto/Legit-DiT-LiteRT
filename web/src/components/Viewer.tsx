import { useEffect, useRef, useState } from "react";
import { pretty } from "../lib/attributes";
import { HQ_STEPS, SR_SCALE } from "../lib/config";
import type { FeedEngine } from "../lib/engine";
import { bestUrl, quality, type FeedItem } from "../lib/feed";

/**
 * Shows `src`; when `src` changes the new image is decoded first and then faded in *on top of* the old one
 * (identical geometry), so replacing the 4-step preview by the 8-step image and then by the ×4 super-resolved one
 * has no flash, no jump and no loading state.
 */
function Crossfade({ src }: { src: string }) {
  const [layers, setLayers] = useState<{ src: string; key: number }[]>([{ src, key: 0 }]);
  const counter = useRef(0);
  const top = layers[layers.length - 1].src;
  useEffect(() => {
    if (src === top) return;
    let alive = true;
    const img = new Image();
    img.src = src;
    img.decode().catch(() => {}).then(() => {
      if (!alive) return;
      setLayers((l) => [...l, { src, key: ++counter.current }]);
      setTimeout(() => alive && setLayers((l) => l.slice(-1)), 700);
    });
    return () => { alive = false; };
  }, [src, top]);
  return (
    <>
      {layers.map((l, i) => (
        <img key={l.key} src={l.src} alt="" draggable={false}
          className={`absolute inset-0 h-full w-full select-none object-cover ${i > 0 ? "animate-[xfade_.6s_ease-out_both]" : ""}`} />
      ))}
    </>
  );
}

const Dot = ({ on, busy }: { on: boolean; busy?: boolean }) => (
  <span className={`inline-block h-2 w-2 shrink-0 rounded-full ${on ? "bg-emerald-400" : busy ? "animate-pulse bg-fuchsia-400" : "bg-zinc-600"}`} />
);

export function Viewer({ item, engine, onClose, onPrev, onNext, onStudio }: {
  item: FeedItem; engine: FeedEngine; onClose: () => void; onPrev?: () => void; onNext?: () => void; onStudio: (it: FeedItem) => void;
}) {
  // kick off the 8-step re-generation immediately; cancelled when the viewer closes / moves on
  useEffect(() => engine.refine(item.id), [engine, item.id]);

  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft") onPrev?.();
      else if (e.key === "ArrowRight") onNext?.();
    };
    window.addEventListener("keydown", k);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => { window.removeEventListener("keydown", k); document.body.style.overflow = prev; };
  }, [onClose, onPrev, onNext]);

  const q = quality(item);
  const url = bestUrl(item);
  const w = item.rw ?? 192, h = item.rh ?? 288;
  const res = q === 3 ? `${w * SR_SCALE}×${h * SR_SCALE}` : `${w}×${h}`;
  const r = item.rstage;
  const stepsText = r === "wait-model" ? (item.rmsg ?? "waiting for the 8-step model…") : `${item.rstep}/${HQ_STEPS}`;

  const download = () => {
    if (!url) return;
    const a = document.createElement("a");
    a.href = url;
    a.download = `legit-${item.seed}-${q === 3 ? "x4.png" : q === 2 ? "8step.jpg" : "4step.jpg"}`;
    a.click();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-md animate-[xfade_.18s_ease-out_both]" onClick={onClose} role="dialog" aria-modal="true">
      <div className="flex max-h-full items-center justify-center gap-5" onClick={(e) => e.stopPropagation()}>
        {/* image */}
        <div
          className="relative h-[min(calc(100dvh-32px),calc((100vw-32px)*1.5))] overflow-hidden rounded-2xl bg-zinc-900 shadow-2xl shadow-black/60 ring-1 ring-white/10 md:h-[min(calc(100dvh-32px),calc((100vw-400px)*1.5))]"
          style={{ aspectRatio: "2 / 3" }}
        >
          {url && <Crossfade key={item.id} src={url} />}
          {/* quiet progress hairline along the bottom edge – the only trace of the background refinement */}
          {r !== "done" && r !== "idle" && r !== "unavailable" && r !== "error" && (
            <div className="absolute inset-x-0 bottom-0 h-0.5 bg-white/10">
              <div className="h-full bg-fuchsia-400/80 transition-all duration-300"
                style={{ width: `${r === "sr" ? 50 + (item.rtiles ? (item.rtile / item.rtiles) * 50 : 0) : r === "decoding" ? 48 : (item.rstep / HQ_STEPS) * 45}%` }} />
            </div>
          )}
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
              <li className="flex items-center gap-2 text-zinc-300"><Dot on />4-step preview <span className="text-zinc-500">cfg4 · TAEF2</span></li>
              <li className="flex items-center gap-2 text-zinc-300"><Dot on={!!item.hq} busy={!item.hq && r !== "error"} />8-step image
                <span className="text-zinc-500">{item.hq ? `${engine.hqKind === "cfg8" ? "cfg8" : "cfg4×8"} · TAEF2` : r === "error" ? "failed" : stepsText}</span></li>
              <li className="flex items-center gap-2 text-zinc-300"><Dot on={!!item.sr} busy={!!item.hq && !item.sr && r !== "unavailable"} />Real-ESRGAN ×4
                <span className="text-zinc-500">{item.sr ? "done" : r === "unavailable" ? "unavailable" : item.hq ? (item.rtiles ? `tile ${item.rtile}/${item.rtiles}` : item.rmsg ?? "…") : "after the 8-step image"}</span></li>
            </ul>
            {(r === "error" || r === "unavailable") && item.rmsg && <p className="mt-2 break-words rounded-lg bg-red-500/10 p-2 text-[11px] text-red-300">{item.rmsg}</p>}
            <div className="mt-3 text-[11px] text-zinc-500">showing {res}</div>
          </div>

          <div className="card">
            <div className="flex flex-wrap gap-1.5 text-[11px]">
              {Object.entries(item.labels.global).map(([k, v]) => <span key={k} className="chip" title={pretty(k)}>{pretty(v)}</span>)}
              {Object.entries(item.labels.local).map(([k, v]) => <span key={k} className="chip !bg-transparent" title={pretty(k)}>{pretty(k).replace(/^(garment|hosiery|shoe|leg) /, "")}: {pretty(v)}</span>)}
            </div>
          </div>

          <div className="flex gap-2">
            <button className="chip flex-1 py-2 text-sm" onClick={onPrev} disabled={!onPrev}>←</button>
            <button className="chip flex-[2] py-2 text-sm" onClick={download}>Save {q === 3 ? "PNG ×4" : q === 2 ? "8-step" : "preview"}</button>
            <button className="chip flex-[2] py-2 text-sm" onClick={() => onStudio(item)}>Edit in Studio</button>
            <button className="chip flex-1 py-2 text-sm" onClick={onNext} disabled={!onNext}>→</button>
          </div>
        </div>
      </div>

      {/* compact controls (mobile) */}
      <div className="fixed inset-x-3 bottom-3 flex items-center justify-between gap-2 md:hidden" onClick={(e) => e.stopPropagation()}>
        <span className="chip bg-black/60 !py-1.5 text-[11px] backdrop-blur">
          {q === 3 ? "×4 ✓" : q === 2 ? (r === "sr" ? `×4 ${item.rtile}/${item.rtiles || "…"}` : "8-step ✓") : r === "wait-model" ? "loading 8-step…" : `8-step ${item.rstep}/${HQ_STEPS}`}
        </span>
        <div className="flex gap-2">
          <button className="chip bg-black/60 backdrop-blur" onClick={download}>Save</button>
          <button className="chip bg-black/60 backdrop-blur" onClick={() => onStudio(item)}>Studio</button>
          <button className="chip bg-black/60 backdrop-blur" onClick={onClose}>✕</button>
        </div>
      </div>
    </div>
  );
}
