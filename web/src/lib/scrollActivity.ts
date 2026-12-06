/**
 * Page scroll activity – "is the user moving the feed right now?"
 *
 * Used by the low-power smooth-scroll mode (FeedEngine.setSmooth): while this says "scrolling", the engine starts no new
 * GPU / Wasm work, so the compositor has the device to itself; once the page has stood still for IDLE_MS the engine is woken.
 *
 * What counts as scrolling
 *  - any `scroll` event of the *page* (this also covers inertial / momentum scrolling after the finger has left the
 *    screen, scrollbar drags, keyboard scrolling and programmatic scrollTo),
 *  - `wheel` events (the page may not have moved yet when the first notch arrives),
 *  - a finger that is down *and has moved* (a drag that pauses mid-way keeps the hold; a plain tap or a long-press for the
 *    like/dislike menu does not),
 *  - paging keys.
 * Scroll events of inner elements (the feed bar's sideways chip strip, text areas…) are ignored.
 *
 * "Idle" = nothing of the above for IDLE_MS (160 ms – longer than a frame, shorter than a perceptible delay).
 */

export const IDLE_MS = 160;
/** a finger has to travel this far before a touch counts as a drag (taps / long-presses jitter a little) */
const DRAG_SLOP_PX = 6;

const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

let last = -Infinity;
let dragging = false;
let touchX = 0;
let touchY = 0;
let timer: ReturnType<typeof setTimeout> | null = null;
let installed = false;
const idleSubs = new Set<() => void>();

/** true while the page is being scrolled (or dragged) and for IDLE_MS afterwards */
export function isScrolling(): boolean {
  install();
  return dragging || now() - last < IDLE_MS;
}

function arm() {
  if (timer !== null) return;
  const wait = Math.max(0, IDLE_MS - (now() - last)) + 4;
  timer = setTimeout(() => {
    timer = null;
    if (isScrolling()) { arm(); return; }
    for (const f of [...idleSubs]) { try { f(); } catch { /* a listener must not break the others */ } }
  }, wait);
}

function bump() {
  last = now();
  arm();
}

const PAGING_KEYS = new Set(["PageUp", "PageDown", "Home", "End", "ArrowUp", "ArrowDown", " ", "Spacebar"]);

function install() {
  if (installed || typeof window === "undefined") return;
  installed = true;
  const o = { passive: true, capture: true } as const;
  // page scroll: the event target is the document (or window); inner scrollers are ignored
  window.addEventListener("scroll", (e) => {
    const t = e.target;
    if (t === document || t === window || t === document.documentElement || t === document.body || t === null) bump();
  }, o);
  window.addEventListener("wheel", bump, o);
  window.addEventListener("keydown", (e) => {
    const el = e.target as HTMLElement | null;
    if (el && /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName)) return;
    if (PAGING_KEYS.has(e.key)) bump();
  }, o);
  window.addEventListener("touchstart", (e) => {
    const t = e.touches[0];
    if (t) { touchX = t.clientX; touchY = t.clientY; }
    dragging = false;
  }, o);
  window.addEventListener("touchmove", (e) => {
    const t = e.touches[0];
    if (!dragging && t && (Math.abs(t.clientX - touchX) > DRAG_SLOP_PX || Math.abs(t.clientY - touchY) > DRAG_SLOP_PX)) dragging = true;
    if (dragging) bump();
  }, o);
  const end = () => { if (dragging) { dragging = false; bump(); } };
  window.addEventListener("touchend", end, o);
  window.addEventListener("touchcancel", end, o);
  // the page went to the background mid-drag: do not stay on hold forever
  document.addEventListener("visibilitychange", () => { if (document.hidden && dragging) { dragging = false; bump(); } });
}

/** call `cb` every time the page has just become idle after scrolling; returns the unsubscribe function */
export function onScrollIdle(cb: () => void): () => void {
  install();
  idleSubs.add(cb);
  return () => { idleSubs.delete(cb); };
}
