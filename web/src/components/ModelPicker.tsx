import { useSyncExternalStore } from "react";
import type { Manifest } from "../lib/assets";
import { DIT_FILE, FEED_DIT_FILE, MODEL_LABEL, MODEL_NOTE, VARIANTS, modelAvailable } from "../lib/config";
import { getModel, setModel, subscribeModel } from "../lib/model";

const mb = (n: number) => (n / 1e6).toFixed(0);

/** Aspen / Vinca switch (Studio, Settings and the feed bar all drive the same stored choice). */
export function ModelPicker({ manifest, compact = false, disabled = false }: { manifest: Manifest | null; compact?: boolean; disabled?: boolean }) {
  const model = useSyncExternalStore(subscribeModel, getModel);
  return (
    <div className={compact ? "flex items-center gap-1.5" : "grid grid-cols-2 gap-2"} role="radiogroup" aria-label="Generation model">
      {VARIANTS.map((v) => {
        const ok = modelAvailable(manifest, v);
        const on = model === v;
        const size = manifest?.files[DIT_FILE[v]]?.bytes;
        const feedSize = manifest?.files[FEED_DIT_FILE[v]]?.bytes;
        return (
          <button
            key={v} role="radio" aria-checked={on} disabled={!ok || disabled} onClick={() => setModel(v)}
            title={ok ? MODEL_NOTE[v] : `${MODEL_LABEL[v]} is not in this release yet`}
            className={compact
              ? `chip !py-0.5 text-[11px] ${on ? "chip-on" : ""} ${ok ? "" : "opacity-40"}`
              : `chip flex flex-col items-start gap-0.5 px-3 py-2 text-left ${on ? "chip-on" : ""} ${ok ? "" : "opacity-40"}`}
          >
            <span className={compact ? "" : "text-sm font-medium"}>{compact ? `🌿 ${MODEL_LABEL[v]}` : MODEL_LABEL[v]}</span>
            {!compact && <span className="text-[11px] font-normal leading-tight opacity-70">{ok ? MODEL_NOTE[v] : "not in this release"}</span>}
            {!compact && ok && size ? <span className="text-[10px] font-normal opacity-50">cfg8 {mb(size)} MB{feedSize ? ` · cfg4 ${mb(feedSize)} MB` : ""}</span> : null}
          </button>
        );
      })}
    </div>
  );
}
