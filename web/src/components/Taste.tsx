import { useSyncExternalStore } from "react";
import { tasteOf } from "../lib/foryou";
import { getDomain, subscribeModel } from "../lib/model";

/** "Your taste" – what the on-device For-you model has learned (feed popover and Settings). Nothing here leaves the browser. */
export function TastePanel({ compact = false, onClose }: { compact?: boolean; onClose?: () => void }) {
  const domain = useSyncExternalStore(subscribeModel, getDomain);
  const taste = tasteOf(domain);
  useSyncExternalStore(taste.subscribe, taste.snapshot);
  const st = taste.stats;
  const likes = taste.top("like", compact ? 4 : 6), dislikes = taste.top("dislike", compact ? 3 : 5);
  const learning = st.n < 6;
  return (
    <div className="space-y-2.5 text-[12px] text-zinc-300">
      <div className="flex items-center justify-between gap-2">
        <div className="text-sm font-semibold text-white">Your {domain === "anime" ? "anime " : ""}taste <span className="ml-1 text-[11px] font-normal text-zinc-500">on this device only</span></div>
        {onClose && <button className="chip !py-0" onClick={onClose} aria-label="close">✕</button>}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <span className="chip !cursor-default">👍 {st.likes}</span>
        <span className="chip !cursor-default">👎 {st.dislikes}</span>
        <label className="ml-auto flex cursor-pointer items-center gap-1.5 text-[11px] text-zinc-400">
          <input type="checkbox" className="accent-fuchsia-500" checked={taste.enabled} onChange={(e) => taste.setEnabled(e.target.checked)} />
          personalise For you
        </label>
      </div>

      {st.n === 0 ? (
        <p className="text-zinc-400">Nothing rated yet. <b className="text-zinc-200">Long-press</b> a card (right-click on desktop) or open it and tap 👍 / 👎 – the <b className="text-zinc-200">For you</b> feed learns which attributes <i>and combinations</i> you like and shows more of them (with some surprises).</p>
      ) : (
        <>
          {learning && <p className="text-[11px] text-amber-300/90">Still learning – a few more ratings sharpen the picture.</p>}
          <Section title="Likes" tone="text-emerald-300" items={likes} empty="no clear favourites yet" />
          <Section title="Not for me" tone="text-rose-300" items={dislikes} empty="nothing disliked yet" />
        </>
      )}

      {st.n > 0 && (
        <button className="chip !py-1 text-[11px] text-zinc-400" onClick={() => { if (confirm("Forget everything the For-you feed has learned about you?")) taste.reset(); }}>Forget my taste</button>
      )}
    </div>
  );
}

function Section({ title, tone, items, empty }: { title: string; tone: string; items: ReturnType<ReturnType<typeof tasteOf>["top"]>; empty: string }) {
  return (
    <div>
      <div className={`mb-1 text-[11px] font-medium uppercase tracking-wide ${tone}`}>{title}</div>
      {items.length === 0 ? <div className="text-[11px] text-zinc-500">{empty}</div> : (
        <div className="flex flex-wrap gap-1.5">
          {items.map((t) => (
            <span key={t.label} className={`chip !cursor-default capitalize ${t.pair ? "!border-fuchsia-400/30" : ""}`} title={`${t.pair ? "combination" : "attribute"} · seen ${Math.round(t.n)}×`}>
              {t.pair ? "✦ " : ""}{t.label}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
