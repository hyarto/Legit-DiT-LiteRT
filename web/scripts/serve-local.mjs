// Local stand-in for the Vercel deployment: serves web/dist and emulates the `/api/asset` edge function
// from a local directory (default: ./.assets, override with ASSET_DIR) – including Range requests.
//
//   ASSET_DIR=/path/to/release-files PORT=4173 node scripts/serve-local.mjs
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const dist = join(root, "dist");
const assets = resolve(process.env.ASSET_DIR || join(root, ".assets"));
const port = +(process.env.PORT || 4173);
const MIME = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".webmanifest": "application/manifest+json" };

function send(res, file, req, extraHeaders = {}) {
  const st = statSync(file);
  const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || "");
  const headers = { "access-control-allow-origin": "*", "accept-ranges": "bytes", ...extraHeaders };
  let start = 0, end = st.size - 1, status = 200;
  if (range && (range[1] || range[2])) {
    if (range[1]) { start = +range[1]; end = range[2] ? Math.min(+range[2], end) : end; }
    else { start = Math.max(0, st.size - +range[2]); }
    status = 206;
    headers["content-range"] = `bytes ${start}-${end}/${st.size}`;
  }
  headers["content-length"] = end - start + 1;
  res.writeHead(status, headers);
  if (req.method === "HEAD") return res.end();
  createReadStream(file, { start, end }).pipe(res);
}

createServer((req, res) => {
  const url = new URL(req.url, "http://x");
  if (url.pathname === "/api/asset") {
    const name = url.searchParams.get("name") || "";
    const f = join(assets, name);
    if (!/^[\w.\-]+$/.test(name) || !existsSync(f)) { res.writeHead(404, { "access-control-allow-origin": "*" }); return res.end(`unknown asset ${name}`); }
    return send(res, f, req, { "content-type": name.endsWith(".json") ? "application/json" : "application/octet-stream" });
  }
  const p = normalize(decodeURIComponent(url.pathname)).replace(/^(\.\.[/\\])+/, "");
  let f = join(dist, p);
  if (!existsSync(f) || statSync(f).isDirectory()) f = join(dist, "index.html");
  send(res, f, req, { "content-type": MIME[extname(f)] || "application/octet-stream" });
}).listen(port, () => console.log(`serving ${dist} + /api/asset from ${assets} on http://localhost:${port}`));
