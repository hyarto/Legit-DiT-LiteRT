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
