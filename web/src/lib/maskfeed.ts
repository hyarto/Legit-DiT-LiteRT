/**
 * Mask-guided feed: pick a pre-rendered leg-pose silhouette and random attributes that agree with it.
 *
 * The Feather Mix V2 (mask-refine) students are conditioned on attributes + a silhouette.  For a believable result the
 * attributes must not contradict the mask, so the mask drives the three attributes that describe it
 *   leg_build  <- the rig body (slim / athletic / curvy),
 *   shoe_type  <- the rig shoe family (flat / sneaker / heel / boot),
 *   leg_pose   <- the rig pose (feet_together / feet_apart / staggered_feet / ankles_crossed / weight_shift)
 * and everything else is random, derived from a randomly chosen `garment_description` so that outfit / colour /
 * material / gloss / pattern / style match the words of the description.
 */
import type { Labels, Vocab } from "./attributes";
import { POSE_LEG_POSE, RigError, legMask, pickMask, type Build, type MaskSpec, type ShoeFamily } from "./legrig";
import { drawEntry, type PoseEntry, type WindowEntry } from "./posestream";

type Rnd = () => number;
const pick = <T,>(a: readonly T[], rnd: Rnd): T => a[Math.floor(rnd() * a.length)];
const has = (v: Vocab, g: "global" | "local", f: string, val: string) => !!v[g][f]?.includes(val);

/** `leg_build` value -> rig body */
export const BUILD_OF_LEG: Record<string, Build> = { slim: "slim", medium: "athletic", thick: "curvy" };

/** `shoe_type` value -> rig shoe family (anything not listed is drawn as a flat shoe) */
const SHOE_FAMILY: Record<string, ShoeFamily> = {
  sneaker: "sneaker",
  ankle_boot: "boot", boot: "boot", chelsea: "boot", knee_high_boot: "boot",
  pump: "heel", slingback: "heel", wedge: "heel", platform: "heel",
};
export const shoeFamilyOf = (shoeType: string | undefined): ShoeFamily => (shoeType && SHOE_FAMILY[shoeType]) || "flat";
/** shoes the rig cannot show properly (a knee-high boot would need the silhouette to continue up the leg) */
const NOT_IN_RIG = new Set(["knee_high_boot", "specialty"]);
const rigShoes = (v: Vocab) => v.local.shoe_type.filter((t) => !NOT_IN_RIG.has(t));

// ------------------------------------------------------------------ reading a garment description
const COLOR_SYNONYM: Record<string, string> = {
  camel: "beige", taupe: "beige", khaki: "beige", tan: "beige", sand: "beige", oatmeal: "beige", ivory: "cream", charcoal: "gray", slate: "gray", ash: "gray", grey: "gray",
  silver: "gray", cocoa: "brown", chocolate: "brown", coffee: "brown", mocha: "brown", ochre: "orange", rust: "orange", mustard: "orange", teal: "green", olive: "green",
  forest: "green", mint: "green", sage: "green", maroon: "burgundy", wine: "burgundy", cherry: "red", scarlet: "red", lavender: "purple", lilac: "purple",
  indigo: "navy", rose: "pink", blush: "pink", fuchsia: "pink",
  oat: "beige", graphite: "gray", powder: "blue", dusty: "pink", mauve: "purple", plum: "purple", peach: "orange", coral: "orange", lemon: "yellow", gold: "yellow",
};

function colorOf(desc: string, v: Vocab): string | undefined {
  for (const w of desc.toLowerCase().split(/[\s-]+/)) {
    if (has(v, "local", "garment_color", w)) return w;
    const s = COLOR_SYNONYM[w];
    if (s && has(v, "local", "garment_color", s)) return s;
  }
}

/** The outfit class a description belongs to (the vocabulary's `outfit` values: skirts of three lengths, shorts, capri, ...). */
export function outfitOf(desc: string, v: Vocab): string {
  const d = desc.toLowerCase();
  const o = (x: string, fallback: string) => (has(v, "global", "outfit", x) ? x : fallback);
  if (/culotte/.test(d)) return o("culottes", "shorts");
  if (/capri/.test(d)) return o("capri", "shorts");
  if (/leggings/.test(d)) return o("cropped_leggings", "shorts");
  if (/jeans/.test(d)) return o("cropped_jeans", "shorts");
  if (/trousers|pants/.test(d)) return o("cropped_trousers", "shorts");
  if (/bermuda/.test(d)) return o("bermuda", "shorts");
  if (/skort/.test(d)) return o("miniskirt", "shorts");
  if (/shorts/.test(d)) return o("shorts", "miniskirt");
  if (/mid-calf|midi|calf-length/.test(d)) return o("midi_skirt", "knee_length_skirt");
  if (/knee-length|knee length/.test(d)) return o("knee_length_skirt", "miniskirt");
  return o("miniskirt", v.global.outfit?.[0] ?? "miniskirt");
}

function styleOf(desc: string, v: Vocab, rnd: Rnd): string {
  const d = desc.toLowerCase();
  const table: [RegExp, string][] = [
    // Willow/Aspen vocabulary: three "sweet" styles (scalloped / gathered hems, lolita, ...)
    [/scallop.*pleat|pleat.*scallop/, "sweet_preppy"], [/scallop|gathered|eyelet|bell/, "sweet"], [/lolita/, "lolita"], [/preppy|tennis|pleated/, "preppy"], [/evening|velvet|satin/, "evening"], [/hiking|trail|cargo/, "trail"],
    [/running|track|parachute|athletic/, "sport"], [/moto|biker|leather/, "moto"], [/ballet|tulle/, "balletcore"], [/office|tailored|pencil|pinstripe/, "office"],
    [/mod|vintage|retro|corduroy|tweed/, "retro"], [/denim|jean|street/, "street"], [/cottage|gingham|floral|prairie/, "cottage"],
  ];
  const hit = table.find(([re, s]) => re.test(d) && has(v, "global", "style", s));
  // mostly follow the garment, now and then any style (the vocabulary is broad on purpose)
  return hit && rnd() < 0.8 ? hit[1] : pick(v.global.style, rnd);
}

const SHEERABLE = new Set(["tights", "pantyhose", "thigh_high", "over_knee", "knee_high", "footless_tights", "fishnet"]);
const HOSIERY_MATERIAL: Record<string, string> = {
  tights: "nylon", pantyhose: "nylon", thigh_high: "nylon", over_knee: "nylon", knee_high: "nylon", fishnet: "mesh", footless_tights: "nylon",
  crew: "cotton", ankle: "cotton", quarter: "cotton", no_show: "cotton", slouch: "cotton", toe_socks: "cotton", hiking: "wool", leg_warmers: "wool", compression: "nylon",
};
const HOSIERY_TYPES = ["crew", "crew", "ankle", "quarter", "knee_high", "knee_high", "over_knee", "thigh_high", "tights", "tights", "pantyhose", "slouch", "fishnet", "no_show", "leg_warmers"];
const SHOE_MATERIAL: Record<string, string[]> = {
  sneaker: ["fabric", "mesh", "leather", "rubber"], boot: ["leather", "suede"], ankle_boot: ["leather", "suede"], chelsea: ["leather", "suede"],
  pump: ["leather", "patent", "satin", "suede"], slingback: ["leather", "patent", "satin"], wedge: ["suede", "leather", "wood_cork"], platform: ["leather", "patent"],
  flat: ["leather", "satin", "fabric"], loafer: ["leather", "suede", "patent"], mary_jane: ["leather", "patent"], sandal: ["leather"], dress_shoe: ["leather", "patent"],
};

// ------------------------------------------------------------------ random labels
/** Random attributes that agree with each other (no mask yet - see `attachMask`). */
export function randomMaskLabels(v: Vocab, rnd: Rnd): Labels {
  const L: Labels = { global: {}, local: {} };
  const set = (f: string, val: string | undefined) => { if (val && has(v, "local", f, val)) L.local[f] = val; };
  const desc = pick(v.local.garment_description, rnd);
  L.local.garment_description = desc;
  L.global.outfit = outfitOf(desc, v);
  L.global.style = styleOf(desc, v, rnd);
  set("garment_color", colorOf(desc, v) ?? pick(v.local.garment_color, rnd));
  const words = desc.toLowerCase().split(/[\s-]+/);
  set("garment_material", words.find((w) => has(v, "local", "garment_material", w)));
  if (/semigloss|semi-gloss/.test(desc)) set("garment_gloss", "semi_gloss"); else if (/matte/.test(desc)) set("garment_gloss", "matte");
  else if (/soft-sheen/.test(desc)) set("garment_gloss", "satin"); else if (/glossy|patent/.test(desc)) set("garment_gloss", "glossy");
  if (/floral/.test(desc)) set("garment_pattern", "floral"); else if (/plaid|tartan|gingham|check|houndstooth/.test(desc)) set("garment_pattern", "plaid");
  else if (/stripe/.test(desc)) set("garment_pattern", "stripe");

  // hosiery
  if (rnd() < 0.7) {
    const type = pick(HOSIERY_TYPES.filter((t) => has(v, "local", "hosiery_type", t)), rnd);
    set("hosiery_presence", "present");
    set("hosiery_type", type);
    set("hosiery_color", rnd() < 0.55 ? pick(["black", "white", "skin_matched", "gray", "navy", "beige"].filter((c) => has(v, "local", "hosiery_color", c)), rnd) : pick(v.local.hosiery_color, rnd));
    if (SHEERABLE.has(type)) set("hosiery_opacity", pick(["sheer", "semi_sheer", "opaque"], rnd));
    set("hosiery_material", HOSIERY_MATERIAL[type]);
    if (type !== "pantyhose" && type !== "fishnet" && rnd() < 0.15) set("hosiery_pattern", pick(v.local.hosiery_pattern, rnd));
  } else set("hosiery_presence", "absent");

  // body (leg_build is turned into the rig body by attachMask; leg_pose is set from the chosen pose)
  set("skin_tone", pick(v.local.skin_tone, rnd));
  set("leg_build", pick(v.local.leg_build, rnd));

  // shoes
  const shoe = pick(rigShoes(v), rnd);
  set("shoe_presence", "present");
  set("shoe_type", shoe);
  set("shoe_color", pick(v.local.shoe_color, rnd));
  const mats = SHOE_MATERIAL[shoe];
  if (mats && rnd() < 0.6) set("shoe_material", pick(mats, rnd));
  return L;
}

/**
 * Pick a pose silhouette for `labels` (which keep what they say about the legs and shoes) and make the leg attributes
 * agree with it.  Missing leg_build / shoe_type are chosen at random and written into the labels.
 */
export function attachMask(v: Vocab, labels: Labels, rnd: Rnd, pose?: { window: WindowEntry[]; entry?: PoseEntry }): { labels: Labels; mask: Float32Array; spec: MaskSpec } {
  const L: Labels = { global: { ...labels.global }, local: { ...labels.local } };
  let legBuild = L.local.leg_build;
  if (!legBuild || !BUILD_OF_LEG[legBuild]) {
    legBuild = pick(Object.keys(BUILD_OF_LEG).filter((b) => has(v, "local", "leg_build", b)), rnd);
    L.local.leg_build = legBuild;
  }
  let shoeType = L.local.shoe_type;
  if (!shoeType) {
    shoeType = pick(rigShoes(v), rnd);
    L.local.shoe_type = shoeType;
    if (has(v, "local", "shoe_presence", "present")) L.local.shoe_presence = "present";
  }
  const build = BUILD_OF_LEG[legBuild] ?? "athletic", shoe = shoeFamilyOf(shoeType);
  const { spec, mask } = pose ? maskFromWindow(rnd, build, shoe, pose.window, pose.entry) : pickMask(rnd, build, shoe);
  const lp = POSE_LEG_POSE[spec.pose];
  if (has(v, "local", "leg_pose", lp)) L.local.leg_pose = lp;
  return { labels: L, mask, spec };
}

/**
 * A silhouette from the live pose window (see posestream.ts): `first` if given and valid for this build / shoe, otherwise
 * weighted draws from the rest of the window; the legacy fixed pool is the last resort.
 */
export function maskFromWindow(rnd: Rnd, build: Build, shoe: ShoeFamily, window: WindowEntry[], first?: PoseEntry): { spec: MaskSpec; mask: Float32Array } {
  const tried = new Set<number>();
  const tryEntry = (e: PoseEntry) => {
    if (tried.has(e.k)) return null;
    tried.add(e.k);
    const spec: MaskSpec = { pose: e.pose, yaw: e.yaw, pitch: e.pitch, ...(e.jitter ? { jitter: e.jitter } : {}), build, shoe };
    try { return { spec, mask: legMask(spec) }; } catch (err) { if (!(err instanceof RigError)) throw err; return null; }
  };
  const r = (first && tryEntry(first)) || null;
  if (r) return r;
  for (let i = 0; i < window.length; i++) { const x = tryEntry(drawEntry(window, rnd)); if (x) return x; }
  for (const w of window) { const x = tryEntry(w.entry); if (x) return x; }
  return pickMask(rnd, build, shoe);
}
