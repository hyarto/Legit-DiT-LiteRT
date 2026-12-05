import { useEffect, useImperativeHandle, useRef, useState, forwardRef } from "react";
import { BODY_SCALE, POSE_NAMES, RigError, SHOE_FAMILIES, legMask, type Build, type PoseName, type ShoeFamily } from "../lib/legrig";

export interface MaskHandle {
  /** grayscale [0,1] mask, row-major (h*w), lightly feathered like the training masks */
  read(): Float32Array | null;
  /** show a ready-made (already feathered) mask, e.g. a leg-rig pose from the feed; `read()` returns it unchanged until the next edit */
  load(mask: Float32Array): void;
}

const PW = 96, PH = 144;

function drawLegs(ctx: CanvasRenderingContext2D) {
  ctx.fillStyle = "#fff";
  const leg = (x0: number, x1: number, sx: number) => {
    ctx.beginPath();
    ctx.moveTo(x0, 4);
    ctx.bezierCurveTo(x0 - 4, 40, x0 + sx - 6, 80, x0 + sx - 2, 118);
    ctx.lineTo(x0 + sx + 4, 136);
    ctx.lineTo(x0 + sx + 22, 136);
    ctx.lineTo(x0 + sx + 16, 116);
    ctx.bezierCurveTo(x0 + sx + 18, 80, x1 + 2, 40, x1, 4);
    ctx.closePath();
    ctx.fill();
  };
  leg(20, 46, 2);
  leg(50, 76, 6);
}

export const MaskEditor = forwardRef<MaskHandle, { disabled?: boolean; onChange?: (hasMask: boolean) => void }>(
  function MaskEditor({ disabled, onChange }, ref) {
    const cv = useRef<HTMLCanvasElement>(null);
    const drawing = useRef(false);
    const [brush, setBrush] = useState(9);
    const [erase, setErase] = useState(false);
    // ready-made mask (leg rig / feed) – returned as is by read() until the user edits the canvas
    const exact = useRef<Float32Array | null>(null);
    const [rig, setRig] = useState<{ pose: PoseName; build: Build; shoe: ShoeFamily; yaw: number }>({ pose: "stagger", build: "athletic", shoe: "sneaker", yaw: 0 });
    const [rigErr, setRigErr] = useState<string | null>(null);

    const ctx = () => cv.current!.getContext("2d", { willReadFrequently: true })!;
    const notify = () => {
      const d = ctx().getImageData(0, 0, PW, PH).data;
      let any = false;
      for (let i = 0; i < d.length; i += 4) if (d[i] > 8) { any = true; break; }
      onChange?.(any);
    };
    const clear = () => { exact.current = null; const c = ctx(); c.fillStyle = "#000"; c.fillRect(0, 0, PW, PH); notify(); };
    const show = (m: Float32Array) => {
      const img = new ImageData(PW, PH);
      for (let i = 0; i < PW * PH; i++) { const v = Math.round(m[i] * 255); img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = 255; }
      ctx().putImageData(img, 0, 0);
      exact.current = m;
      notify();
    };
    const renderRig = (r = rig) => {
      try { show(legMask({ pose: r.pose, build: r.build, shoe: r.shoe, yaw: r.yaw, pitch: 0 })); setRigErr(null); }
      catch (e) { if (e instanceof RigError) setRigErr(e.message); else throw e; }
    };
    const setRigAnd = (p: Partial<typeof rig>) => { const n = { ...rig, ...p }; setRig(n); renderRig(n); };

    useEffect(() => { clear(); /* eslint-disable-next-line */ }, []);

    useImperativeHandle(ref, () => ({
      load(m) { show(m); },
      read() {
        if (exact.current) return exact.current.some((v) => v > 0.02) ? exact.current : null;
        const src = cv.current!;
        const tmp = document.createElement("canvas");
        tmp.width = PW; tmp.height = PH;
        const t = tmp.getContext("2d")!;
        t.filter = "blur(1.2px)";
        t.drawImage(src, 0, 0);
        const d = t.getImageData(0, 0, PW, PH).data;
        const out = new Float32Array(PW * PH);
        let any = false;
        for (let i = 0; i < out.length; i++) { out[i] = d[i * 4] / 255; if (out[i] > 0.02) any = true; }
        return any ? out : null;
      },
    }));

    const pos = (e: React.PointerEvent) => {
      const r = cv.current!.getBoundingClientRect();
      return [((e.clientX - r.left) / r.width) * PW, ((e.clientY - r.top) / r.height) * PH] as const;
    };
    const dot = (e: React.PointerEvent, from?: readonly [number, number]) => {
      const c = ctx(); const [x, y] = pos(e);
      c.strokeStyle = c.fillStyle = erase ? "#000" : "#fff";
      c.lineCap = "round"; c.lineWidth = brush;
      c.beginPath();
      if (from) { c.moveTo(from[0], from[1]); c.lineTo(x, y); c.stroke(); }
      else { c.arc(x, y, brush / 2, 0, Math.PI * 2); c.fill(); }
      return [x, y] as const;
    };
    const last = useRef<readonly [number, number] | undefined>(undefined);

    const upload = (f: File) => {
      const img = new Image();
      img.onload = () => {
        exact.current = null;
        const c = ctx();
        c.fillStyle = "#000"; c.fillRect(0, 0, PW, PH);
        // cover-fit to 2:3
        const s = Math.max(PW / img.width, PH / img.height);
        c.drawImage(img, (PW - img.width * s) / 2, (PH - img.height * s) / 2, img.width * s, img.height * s);
        notify(); URL.revokeObjectURL(img.src);
      };
      img.src = URL.createObjectURL(f);
    };

    return (
      <div className={disabled ? "opacity-50" : ""}>
        <canvas
          ref={cv}
          width={PW}
          height={PH}
          className="w-full max-w-[192px] aspect-[2/3] rounded-lg border border-white/10 bg-black touch-none cursor-crosshair [image-rendering:pixelated]"
          onPointerDown={(e) => { if (disabled) return; exact.current = null; (e.target as HTMLElement).setPointerCapture(e.pointerId); drawing.current = true; last.current = dot(e); }}
          onPointerMove={(e) => { if (drawing.current) last.current = dot(e, last.current); }}
          onPointerUp={() => { drawing.current = false; last.current = undefined; notify(); }}
        />
        <div className="mt-2 flex flex-wrap items-center gap-1.5 text-xs">
          <button type="button" className="chip" onClick={() => { clear(); drawLegs(ctx()); notify(); }}>Legs preset</button>
          <button type="button" className="chip" onClick={clear}>Clear</button>
          <button type="button" className={`chip ${erase ? "chip-on" : ""}`} onClick={() => setErase((v) => !v)}>Eraser</button>
          <label className="chip cursor-pointer">
            Upload
            <input type="file" accept="image/*" hidden onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
          </label>
        </div>
        <div className="mt-3 rounded-lg border border-white/10 bg-white/[0.03] p-2 text-xs text-zinc-400">
          <div className="mb-1.5 font-medium text-zinc-300">Leg rig (same masks the mask-guided feed uses)</div>
          <div className="flex flex-wrap gap-1">
            {POSE_NAMES.map((p) => <button key={p} type="button" disabled={disabled} className={`chip !px-2 !py-0.5 ${rig.pose === p ? "chip-on" : ""}`} onClick={() => setRigAnd({ pose: p })}>{p.replace("_", " ")}</button>)}
          </div>
          <div className="mt-1.5 grid grid-cols-2 gap-1.5">
            <select className="field !py-1 text-xs" value={rig.build} onChange={(e) => setRigAnd({ build: e.target.value as Build })} aria-label="leg build">
              {(Object.keys(BODY_SCALE) as Build[]).map((b) => <option key={b} value={b}>build: {b}</option>)}
            </select>
            <select className="field !py-1 text-xs" value={rig.shoe} onChange={(e) => setRigAnd({ shoe: e.target.value as ShoeFamily })} aria-label="shoe family">
              {SHOE_FAMILIES.map((f) => <option key={f} value={f}>shoe: {f}</option>)}
            </select>
          </div>
          <label className="mt-1.5 flex items-center gap-2">
            View
            <input type="range" min={-35} max={35} step={1} value={rig.yaw} onChange={(e) => setRigAnd({ yaw: +e.target.value })} className="flex-1 accent-fuchsia-400" />
            <span className="w-8 text-right tabular-nums">{rig.yaw}°</span>
          </label>
          {rigErr && <p className="mt-1 text-[11px] text-amber-300/90">{rigErr}</p>}
        </div>
        <label className="mt-2 flex items-center gap-2 text-xs text-zinc-400">
          Brush
          <input type="range" min={3} max={24} value={brush} onChange={(e) => setBrush(+e.target.value)} className="flex-1 accent-fuchsia-400" />
        </label>
      </div>
    );
  },
);
