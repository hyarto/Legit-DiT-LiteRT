// Vercel Edge Function: same-origin, CORS-friendly proxy for the model files in the GitHub pre-release.
//
// github.com/<repo>/releases/download/... redirects to a storage host that sends no CORS headers,
// so a browser page cannot fetch the weights directly.  This function follows the redirect on the
// server and streams the bytes back (no size limit while streaming; nothing is buffered).
//
//   GET /api/asset?name=legit-dit-original-cfg8.tflite
//
// Environment variables (all optional):
//   GH_REPO         default "hyarto/Legit-DiT-LiteRT"
//   GH_RELEASE_TAG  default "v0.1.0-pre"
export const config = { runtime: "edge" };

const REPO = (typeof process !== "undefined" && process.env && process.env.GH_REPO) || "hyarto/Legit-DiT-LiteRT";
const TAG = (typeof process !== "undefined" && process.env && process.env.GH_RELEASE_TAG) || "v0.1.0-pre";

const ALLOWED = new Set([
  "manifest.json",
  "attributes.json",
  "verify_report.json",
  "verify_report_taef2.json",
  "legit-dit-original-cfg8.tflite",
  "legit-dit-maskrefine-cfg8.tflite",
  "legit-dit-maskrefine-cfg4.tflite", // Feather Mix V2 4-step student (endless feed, mask-guided mode)
  "legit-dit-vinca-cfg8.tflite", // Vinca (Oleander's dense student, middle-resolution DiT blocks) 8-step
  "legit-dit-vinca-cfg4.tflite", // Vinca 4-step (endless feed)
  "verify_report_vinca.json",
  "attributes-vinca.json", // only if Vinca's vocabulary ever diverges from the mask-refine one
  "attributes-maskrefine.json", // the mask-refine students' own (expanded) attribute vocabulary
  "verify_report_maskrefine.json",
  "verify_report_maskrefine-cfg4.json",
  "verify_report_batch_maskrefine.json",
  "legit-dit-original-cfg4.tflite", // 4-step distilled student (endless feed)
  "realesr-general-x4v3-t128-fp16.tflite", // Real-ESRGAN x4v3 super-resolution (viewer)
  "verify_report_original-cfg4.json",
  "legit-vae-decoder.tflite",
  "legit-vae-encoder.tflite",
  "legit-taef2-decoder.tflite",
  "legit-taef2-encoder.tflite",
  // static-batch builds of the feed models (same weights, N cards per GPU call) + their reports
  "legit-dit-original-cfg4-b2.tflite",
  "legit-dit-original-cfg4-b4.tflite",
  "legit-dit-maskrefine-cfg4-b2.tflite",
  "legit-dit-maskrefine-cfg4-b4.tflite",
  "legit-dit-vinca-cfg4-b2.tflite", // Vinca feed model, static batch 2 / 4 (same weights as the b1 file)
  "legit-dit-vinca-cfg4-b4.tflite",
  "verify_report_batch_vinca.json",
  "fp16_sim_aspen.json", // fp16 proxy check of the Aspen DiT (same method as the Vinca one)
  "fp16_sim_vinca.json", // fp16 proxy check of the Vinca DiT (float16 vs float32 on CPU)
  // Anime Aspen Refine (HF bucket heyanzhuo/samples): 6-step feed student, 12-step student, own vocabulary, ORIGINAL TAEF2
  "legit-dit-anime-cfg6.tflite",
  "legit-dit-anime-cfg12.tflite",
  "attributes-anime.json",
  "legit-taef2-base-decoder.tflite",
  "legit-taef2-base-encoder.tflite",
  "verify_report_anime-cfg6_anime-cfg12.json",
  "fp16_sim_anime.json", // fp16 proxy check of the anime DiTs: full 6 / 12-step trajectories, float16 vs float32 on CPU
  "verify_report_taef2_base.json",
  // static-batch builds of the anime feed model (cfg6) and of the ORIGINAL TAEF2 decoder it is decoded with (same weights as the b1 files)
  "legit-dit-anime-cfg6-b2.tflite",
  "legit-dit-anime-cfg6-b4.tflite",
  "legit-taef2-base-decoder-b2.tflite",
  "legit-taef2-base-decoder-b4.tflite",
  "verify_report_batch_anime.json",
  "verify_report_batch_taef2_base.json",
  "legit-taef2-decoder-b2.tflite",
  "legit-taef2-decoder-b4.tflite",
  "verify_report_batch_dit.json",
  "verify_report_batch_taef2.json",
]);

const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-methods": "GET, HEAD, OPTIONS",
  "access-control-allow-headers": "range",
  "access-control-expose-headers": "content-length, content-range, accept-ranges, etag",
};

export default async function handler(req) {
  if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
  if (req.method !== "GET" && req.method !== "HEAD") return new Response("method not allowed", { status: 405, headers: CORS });

  const url = new URL(req.url);
  const name = url.searchParams.get("name") || "";
  if (!ALLOWED.has(name)) return new Response(`unknown asset "${name}"`, { status: 404, headers: CORS });

  const tag = url.searchParams.get("tag") || TAG;
  if (!/^[\w.\-]+$/.test(tag)) return new Response("bad tag", { status: 400, headers: CORS });

  const upstreamUrl = `https://github.com/${REPO}/releases/download/${tag}/${name}`;
  const headers = { "user-agent": "legit-dit-litert-web-demo" };
  const range = req.headers.get("range");
  if (range) headers.range = range;

  let upstream;
  try {
    upstream = await fetch(upstreamUrl, { method: req.method, headers, redirect: "follow" });
  } catch (e) {
    return new Response(`upstream fetch failed: ${e}`, { status: 502, headers: CORS });
  }
  if (!upstream.ok && upstream.status !== 206) {
    return new Response(`upstream HTTP ${upstream.status} for ${upstreamUrl}`, { status: upstream.status === 404 ? 404 : 502, headers: CORS });
  }

  const out = new Headers(CORS);
  out.set("content-type", name.endsWith(".json") ? "application/json" : "application/octet-stream");
  for (const h of ["content-length", "content-range", "accept-ranges", "etag"]) {
    const v = upstream.headers.get(h);
    if (v) out.set(h, v);
  }
  // Manifest/vocab may be re-published (weights replaced) → short cache.  The big files are addressed
  // by `&v=<sha256>` from the manifest, so they can be cached for a long time.
  const versioned = url.searchParams.has("v");
  out.set("cache-control", versioned ? "public, max-age=31536000, immutable" : "public, max-age=0, s-maxage=60, must-revalidate");
  return new Response(req.method === "HEAD" ? null : upstream.body, { status: upstream.status, headers: out });
}
