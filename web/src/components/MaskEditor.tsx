import { useEffect, useImperativeHandle, useRef, useState, forwardRef } from "react";

export interface MaskHandle {
  /** grayscale [0,1] mask, row-major (h*w), lightly feathered like the training masks */
  read(): Float32Array | null;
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

    const ctx = () => cv.current!.getContext("2d", { willReadFrequently: true })!;
    const notify = () => {
      const d = ctx().getImageData(0, 0, PW, PH).data;
      let any = false;
      for (let i = 0; i < d.length; i += 4) if (d[i] > 8) { any = true; break; }
      onChange?.(any);
    };
    const clear = () => { const c = ctx(); c.fillStyle = "#000"; c.fillRect(0, 0, PW, PH); notify(); };

    useEffect(() => { clear(); /* eslint-disable-next-line */ }, []);

    useImperativeHandle(ref, () => ({
      read() {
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
          onPointerDown={(e) => { if (disabled) return; (e.target as HTMLElement).setPointerCapture(e.pointerId); drawing.current = true; last.current = dot(e); }}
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
        <label className="mt-2 flex items-center gap-2 text-xs text-zinc-400">
          Brush
          <input type="range" min={3} max={24} value={brush} onChange={(e) => setBrush(+e.target.value)} className="flex-1 accent-fuchsia-400" />
        </label>
      </div>
    );
  },
);
