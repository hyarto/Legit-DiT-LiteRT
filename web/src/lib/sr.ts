import { SR_SCALE, SR_TILE } from "./config";

export interface Tile { x: number; y: number }

/** Tile start offsets along one axis: stride `stride`, the last tile is pushed back so it ends exactly at `len`. */
function starts(len: number, T: number, stride: number): number[] {
  if (len <= T) return [0];
  const out: number[] = [];
  for (let s = 0; s + T < len; s += stride) out.push(s);
  out.push(len - T);
  return [...new Set(out)];
}

/**
 * Tiled Real-ESRGAN: the model takes a fixed T×T tile (T = 128) and returns 4T×4T.
 * Tiles overlap and are blended with a ramp that fades out the borders that are *inside* the image
 * (conv zero-padding makes a tile's own borders the least reliable pixels), then normalised by the weight sum.
 */
export class SrCompositor {
  readonly outW: number;
  readonly outH: number;
  readonly tiles: Tile[];
  private acc: Float32Array;
  private wt: Float32Array;
  private ramp: number;

  /** @param src float RGB in [0,1], row-major h*w*3 */
  constructor(readonly src: Float32Array, readonly w: number, readonly h: number, readonly T = SR_TILE, readonly scale = SR_SCALE, overlap = 32) {
    this.outW = w * scale; this.outH = h * scale;
    this.acc = new Float32Array(this.outW * this.outH * 3);
    this.wt = new Float32Array(this.outW * this.outH);
    this.ramp = Math.max(1, (overlap - 8)) * scale;
    const stride = T - overlap;
    const xs = starts(w, T, stride), ys = starts(h, T, stride);
    this.tiles = [];
    for (const y of ys) for (const x of xs) this.tiles.push({ x, y });
  }

  /** Input tile (edge-replicated when the image is smaller than a tile). */
  extract(t: Tile): Float32Array {
    const { T, w, h, src } = this;
    const out = new Float32Array(T * T * 3);
    for (let y = 0; y < T; y++) {
      const sy = Math.min(h - 1, t.y + y);
      for (let x = 0; x < T; x++) {
        const sx = Math.min(w - 1, t.x + x);
        const si = (sy * w + sx) * 3, di = (y * T + x) * 3;
        out[di] = src[si]; out[di + 1] = src[si + 1]; out[di + 2] = src[si + 2];
      }
    }
    return out;
  }

  private edge(i: number, n: number, lo: boolean, hi: boolean): number {
    let v = 1;
    if (lo) v = Math.min(v, (i + 0.5) / this.ramp);
    if (hi) v = Math.min(v, (n - i - 0.5) / this.ramp);
    return Math.max(v, 1e-3);
  }

  /** Add the model output (4T×4T×3, NHWC) of tile `t`. */
  add(out: Float32Array, t: Tile) {
    const { T, scale, outW, outH, w, h } = this;
    const N = T * scale;
    const ox0 = t.x * scale, oy0 = t.y * scale;
    const left = t.x > 0, right = t.x + T < w, top = t.y > 0, bottom = t.y + T < h;
    const wxs = new Float32Array(N);
    for (let i = 0; i < N; i++) wxs[i] = this.edge(i, N, left, right);
    for (let y = 0; y < N; y++) {
      const oy = oy0 + y;
      if (oy >= outH) break;
      const wy = this.edge(y, N, top, bottom);
      for (let x = 0; x < N; x++) {
        const ox = ox0 + x;
        if (ox >= outW) break;
        const wgt = wy * wxs[x];
        const si = (y * N + x) * 3, di = oy * outW + ox;
        this.wt[di] += wgt;
        this.acc[di * 3] += out[si] * wgt;
        this.acc[di * 3 + 1] += out[si + 1] * wgt;
        this.acc[di * 3 + 2] += out[si + 2] * wgt;
      }
    }
  }

  toImageData(): ImageData {
    const { outW, outH, acc, wt } = this;
    const px = new Uint8ClampedArray(outW * outH * 4);
    for (let i = 0; i < outW * outH; i++) {
      const k = 255 / Math.max(wt[i], 1e-6);
      px[i * 4] = Math.round(Math.min(255, Math.max(0, acc[i * 3] * k)));
      px[i * 4 + 1] = Math.round(Math.min(255, Math.max(0, acc[i * 3 + 1] * k)));
      px[i * 4 + 2] = Math.round(Math.min(255, Math.max(0, acc[i * 3 + 2] * k)));
      px[i * 4 + 3] = 255;
    }
    return new ImageData(px, outW, outH);
  }
}

/** TAEF2 / VAE output (NHWC, [-1,1]) → float RGB [0,1]. */
export function toUnit(img: Float32Array): Float32Array {
  const out = new Float32Array(img.length);
  for (let i = 0; i < img.length; i++) out[i] = Math.min(1, Math.max(0, (img[i] + 1) * 0.5));
  return out;
}

/** float RGB [0,1] (h*w*3) → ImageData */
export function unitToImageData(a: Float32Array, w: number, h: number): ImageData {
  const px = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    px[i * 4] = Math.round(a[i * 3] * 255); px[i * 4 + 1] = Math.round(a[i * 3 + 1] * 255); px[i * 4 + 2] = Math.round(a[i * 3 + 2] * 255); px[i * 4 + 3] = 255;
  }
  return new ImageData(px, w, h);
}

/** ImageData → Blob (PNG / JPEG) without touching the DOM when OffscreenCanvas exists. */
export async function imageDataToBlob(img: ImageData, type = "image/png", quality = 0.92): Promise<Blob> {
  if (typeof OffscreenCanvas !== "undefined") {
    const c = new OffscreenCanvas(img.width, img.height);
    c.getContext("2d")!.putImageData(img, 0, 0);
    return c.convertToBlob({ type, quality });
  }
  const c = document.createElement("canvas");
  c.width = img.width; c.height = img.height;
  c.getContext("2d")!.putImageData(img, 0, 0);
  return new Promise((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error("toBlob failed"))), type, quality));
}
