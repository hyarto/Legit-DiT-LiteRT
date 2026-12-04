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
  /** a newer build has been deployed; reload to use it */
  updateReady: boolean;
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

/** Reload into the new build (the service worker already has its files). */
export function applyUpdate() { location.reload(); }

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

  // the service worker only runs in production builds (in `vite dev` it would cache stale modules)
  if (!state.swSupported || !import.meta.env.PROD) return;

  const mainScript = () => {
    const s = document.querySelector<HTMLScriptElement>('script[type="module"][src]');
    return s ? new URL(s.src).pathname : null;
  };
  navigator.serviceWorker.addEventListener("message", (e) => {
    const d = e.data as { type?: string; assets?: string[] } | undefined;
    if (d?.type !== "shell") return;
    void shellCached().then((ok) => set({ offlineReady: ok }));
    const mine = mainScript();
    // the deployed index.html no longer references the script this page is running → a new build is out
    if (mine && d.assets?.length && !d.assets.includes(mine)) set({ updateReady: true });
  });

  navigator.serviceWorker.register(`${import.meta.env.BASE_URL}sw.js`, { scope: import.meta.env.BASE_URL }).then((reg) => {
    const check = () => { reg.update().catch(() => {}); reg.active?.postMessage("check-shell"); };
    // a long-lived (installed) app notices new deploys when it comes back to the foreground
    document.addEventListener("visibilitychange", () => { if (!document.hidden && navigator.onLine) check(); });
    void navigator.serviceWorker.ready.then(async () => {
      set({ offlineReady: await shellCached() });
      if (!(await shellCached())) setTimeout(async () => set({ offlineReady: await shellCached() }), 4000);
    });
  }).catch((e) => console.warn("[legit] service worker registration failed", e));
}
