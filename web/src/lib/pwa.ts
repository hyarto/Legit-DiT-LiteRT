/**
 * PWA glue: service-worker registration, "Install app" (beforeinstallprompt + the iOS hint), "a new version is ready",
 * online/offline state and persistent-storage requests.  Everything is exposed as a tiny external store
 * (`useSyncExternalStore` friendly).  The service worker itself is public/sw.js.
 */
interface BeforeInstallPromptEvent extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

export interface PwaState {
  /** the browser offered an install prompt we can trigger */
  canInstall: boolean;
  /** running as an installed app (standalone / minimal-ui / iOS home-screen) */
  installed: boolean;
  /** iOS Safari (no install prompt – the user has to use Share → Add to Home Screen) */
  iosHint: boolean;
  /** the service worker controls this page and the app shell is cached → starts offline */
  offlineReady: boolean;
  /** a newer build has been deployed and its files are already on the device; reload to use it */
  updateReady: boolean;
  /** an update check is running */
  checking: boolean;
  /** when the last check finished (ms since epoch) and what it said: "current" | "update" | "error" | "offline" */
  lastChecked: number | null;
  lastResult: "current" | "update" | "error" | "offline" | null;
  updateError: string | null;
  /** repairing the cached app code */
  repairing: boolean;
  /** this page was just reloaded into a new build (from which version label) – shown once as a toast */
  justUpdated: string | null;
  online: boolean;
  persisted: boolean | null;
  /** navigator.storage.estimate() */
  usage: number | null;
  quota: number | null;
  swSupported: boolean;
}

const ua = typeof navigator !== "undefined" ? navigator.userAgent : "";
const isIos = /iPad|iPhone|iPod/.test(ua) || (typeof navigator !== "undefined" && navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
const standalone = () =>
  typeof window !== "undefined" &&
  (window.matchMedia?.("(display-mode: standalone)").matches || window.matchMedia?.("(display-mode: minimal-ui)").matches || (navigator as { standalone?: boolean }).standalone === true);

let state: PwaState = {
  canInstall: false,
  installed: standalone(),
  iosHint: isIos && !standalone(),
  offlineReady: false,
  updateReady: false,
  checking: false,
  lastChecked: null,
  lastResult: null,
  updateError: null,
  repairing: false,
  justUpdated: null,
  online: typeof navigator === "undefined" ? true : navigator.onLine,
  persisted: null,
  usage: null,
  quota: null,
  swSupported: typeof navigator !== "undefined" && "serviceWorker" in navigator,
};
const subs = new Set<() => void>();
const set = (p: Partial<PwaState>) => {
  let changed = false;
  for (const k of Object.keys(p) as (keyof PwaState)[]) if (state[k] !== p[k]) { changed = true; break; }
  if (!changed) return;
  state = { ...state, ...p };
  subs.forEach((f) => f());
};
export const subscribePwa = (cb: () => void) => { subs.add(cb); return () => { subs.delete(cb); }; };
export const getPwa = () => state;

let deferred: BeforeInstallPromptEvent | null = null;

/** Show the browser's install dialog.  Resolves to whether the user accepted. */
export async function promptInstall(): Promise<boolean> {
  if (!deferred) return false;
  const d = deferred;
  deferred = null;
  set({ canInstall: false });
  await d.prompt();
  const { outcome } = await d.userChoice;
  return outcome === "accepted";
}

/** Ask the browser not to evict the saved models under storage pressure (granted automatically to installed apps on most browsers). */
export async function requestPersist(): Promise<boolean> {
  try {
    const ok = (await navigator.storage?.persist?.()) ?? false;
    set({ persisted: ok });
    return ok;
  } catch { return false; }
}

export async function refreshStorage() {
  try {
    const [est, persisted] = await Promise.all([navigator.storage?.estimate?.(), navigator.storage?.persisted?.()]);
    set({ usage: est?.usage ?? null, quota: est?.quota ?? null, persisted: persisted ?? null });
  } catch { /* unsupported */ }
}

async function shellCached(): Promise<boolean> {
  try {
    if (typeof caches === "undefined") return false;
    const c = await caches.open("legit-shell-v1");
    return !!(await c.match(new URL("./", location.href).href));
  } catch { return false; }
}

/** What this page is running (Settings → App & offline). */
export const BUILD = {
  version: typeof __APP_VERSION__ !== "undefined" ? __APP_VERSION__ : "dev",
  sha: typeof __BUILD_SHA__ !== "undefined" ? __BUILD_SHA__ : "dev",
  time: typeof __BUILD_TIME__ !== "undefined" ? __BUILD_TIME__ : "",
};
export const buildLabel = (b: { version: string; sha: string }) => `v${b.version} · ${b.sha}`;
const BUILD_KEY = "legit.build";

/**
 * Upgrades replace the *app code* only.  The model weights live in their own Cache Storage entries
 * ("legit-dit-litert-v1" / "legit-dit-meta-v1", keyed by the sha256 of each file in the release manifest); neither the
 * service worker nor anything below ever opens or deletes them, so a new app version never downloads a model again.
 */
let reg: ServiceWorkerRegistration | null = null;
const waiters = new Map<number, (m: ShellReply) => void>();
let msgId = 0;
interface ShellReply { type: "shell-checked"; ok: boolean; changed?: boolean; complete?: boolean; assets?: string[]; error?: string; id?: number }

/** the script this page is running, e.g. /assets/index-abc123.js */
const mainScript = () => {
  const s = document.querySelector<HTMLScriptElement>('script[type="module"][src]');
  return s ? new URL(s.src).pathname : null;
};

/** Ask the service worker to (re)fetch index.html + assets and tell us what it found. */
function askWorker(kind: "check-shell" | "repair", timeoutMs = 45000): Promise<ShellReply> {
  return new Promise((resolve, reject) => {
    const w = navigator.serviceWorker.controller ?? reg?.active;
    if (!w) return reject(new Error("no active service worker"));
    const id = ++msgId;
    const t = setTimeout(() => { waiters.delete(id); reject(new Error("the service worker did not answer")); }, timeoutMs);
    waiters.set(id, (m) => { clearTimeout(t); waiters.delete(id); resolve(m); });
    w.postMessage({ type: kind, id });
  });
}

/** Without a controlling worker (very first visit, private mode …): compare the deployed index.html with this page directly. */
async function checkDirect(): Promise<boolean> {
  const res = await fetch(`${import.meta.env.BASE_URL}?_=${Date.now()}`, { cache: "no-store", headers: { accept: "text/html" } });
  if (!res.ok) throw new Error(`index.html answered ${res.status}`);
  const html = await res.text();
  const m = html.match(/<script[^>]+type=["']module["'][^>]+src=["']([^"']+)["']/);
  const remote = m ? new URL(m[1], location.href).pathname : null;
  const mine = mainScript();
  return !!remote && !!mine && remote !== mine;
}

/**
 * Look for a new deployment.  With the service worker this also *downloads* the new build's files into the shell cache, so
 * "Update" is an instant reload.  Resolves to what was found.
 */
export async function checkForUpdate(): Promise<"current" | "update" | "error" | "offline"> {
  if (state.checking) return state.lastResult ?? "current";
  if (typeof navigator !== "undefined" && navigator.onLine === false) { set({ lastResult: "offline", lastChecked: Date.now() }); return "offline"; }
  set({ checking: true, updateError: null });
  let result: "current" | "update" | "error" = "current";
  let error: string | null = null;
  try {
    if (!import.meta.env.PROD) { /* dev server: nothing is cached or versioned */ }
    else if (reg && state.swSupported) {
      await reg.update().catch(() => {}); // a changed sw.js installs (and activates) by itself
      let r: ShellReply | null = null;
      try { r = await askWorker("check-shell"); } catch (e) { error = e instanceof Error ? e.message : String(e); }
      if (r && !r.ok) error = r.error ?? "update check failed";
      else if (r) {
        const mine = mainScript();
        if (mine && r.assets?.length && !r.assets.includes(mine)) {
          if (r.complete === false) error = "the new version could not be fully downloaded – try again";
          else result = "update";
        }
      } else if (await checkDirect().catch(() => false)) result = "update";
    } else if (await checkDirect()) result = "update";
  } catch (e) {
    error = e instanceof Error ? e.message : String(e);
  }
  if (error && result !== "update") result = "error";
  set({ checking: false, lastChecked: Date.now(), lastResult: result, updateError: error, ...(result === "update" ? { updateReady: true } : {}) });
  return result;
}

/** Reload into the new build (the service worker already has its files; the saved models are untouched). */
export function applyUpdate() {
  try { reg?.waiting?.postMessage({ type: "skip-waiting" }); } catch { /* ignore */ }
  location.reload();
}

/** Throw away the cached *app code* (shell cache, never the models), fetch it again and reload.  For a stuck / half-updated install. */
export async function repairApp(): Promise<void> {
  if (state.repairing) return;
  set({ repairing: true, updateError: null });
  try {
    if (reg && navigator.serviceWorker.controller) {
      const r = await askWorker("repair");
      if (!r.ok) throw new Error(r.error ?? "repair failed");
    }
    location.reload();
  } catch (e) {
    set({ repairing: false, updateError: e instanceof Error ? e.message : String(e), lastResult: "error" });
  }
}

export const dismissJustUpdated = () => set({ justUpdated: null });

let started = false;
export function initPwa() {
  if (started || typeof window === "undefined") return;
  started = true;

  window.addEventListener("online", () => set({ online: true }));
  window.addEventListener("offline", () => set({ online: false }));
  window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); deferred = e as BeforeInstallPromptEvent; set({ canInstall: true }); });
  window.addEventListener("appinstalled", () => { deferred = null; set({ canInstall: false, installed: true, iosHint: false }); void requestPersist(); });
  window.matchMedia?.("(display-mode: standalone)").addEventListener?.("change", () => set({ installed: standalone() }));
  void refreshStorage();

  // was this page just reloaded into a newer build?  (shown once; the label of the old build comes from localStorage)
  try {
    const prev = localStorage.getItem(BUILD_KEY);
    const now = `${BUILD.version}|${BUILD.sha}|${BUILD.time}`;
    if (prev && prev !== now && import.meta.env.PROD) { const [v, sh] = prev.split("|"); set({ justUpdated: buildLabel({ version: v, sha: sh }) }); }
    localStorage.setItem(BUILD_KEY, now);
  } catch { /* private mode */ }

  // the service worker only runs in production builds (in `vite dev` it would cache stale modules)
  if (!state.swSupported || !import.meta.env.PROD) return;

  navigator.serviceWorker.addEventListener("message", (e) => {
    const d = e.data as (ShellReply & { type?: string; assets?: string[]; complete?: boolean }) | undefined;
    if (!d) return;
    if (d.type === "shell-checked") { if (d.id != null) waiters.get(d.id)?.(d); return; }
    if (d.type !== "shell") return;
    void shellCached().then((ok) => set({ offlineReady: ok }));
    const mine = mainScript();
    // the deployed index.html no longer references the script this page is running and the new files are cached → a new build is ready
    if (mine && d.assets?.length && !d.assets.includes(mine) && d.complete !== false) set({ updateReady: true, lastResult: "update" });
  });

  navigator.serviceWorker.register(`${import.meta.env.BASE_URL}sw.js`, { scope: import.meta.env.BASE_URL }).then((r) => {
    reg = r;
    const quiet = () => { void checkForUpdate(); };
    // a long-lived (installed) app notices new deploys when it comes back to the foreground …
    let last = Date.now();
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && navigator.onLine && Date.now() - last > 60_000) { last = Date.now(); quiet(); }
    });
    // … and while it stays open
    setInterval(() => { if (!document.hidden && navigator.onLine) { last = Date.now(); quiet(); } }, 20 * 60_000);
    window.addEventListener("online", () => { if (Date.now() - last > 60_000) { last = Date.now(); quiet(); } });
    void navigator.serviceWorker.ready.then(async () => {
      set({ offlineReady: await shellCached() });
      if (!(await shellCached())) setTimeout(async () => set({ offlineReady: await shellCached() }), 4000);
    });
  }).catch((e) => console.warn("[legit] service worker registration failed", e));
}
