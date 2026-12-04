// Copy the LiteRT.js Wasm runtime next to the app so it is served from the same origin.
import { cpSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "node_modules", "@litertjs", "core", "wasm");
const dst = join(root, "public", "wasm");
if (!existsSync(src)) {
  console.warn("[copy-wasm] @litertjs/core not installed yet – skipping (the app falls back to the jsDelivr CDN)");
} else {
  mkdirSync(dst, { recursive: true });
  cpSync(src, dst, { recursive: true });
  console.log("[copy-wasm] LiteRT.js wasm →", dst);
}
