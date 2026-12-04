import { useEffect, useState, useSyncExternalStore, type ReactNode } from "react";
import { GH_REPO, GH_TAG, HAS_EXPLICIT_BASE } from "../lib/config";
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
