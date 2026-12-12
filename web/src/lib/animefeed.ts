/**
 * Anime feed: random attribute sets for the Anime Aspen Refine students (vocabulary `attributes-anime.json`).
 *
 * The anime students are portrait models (an upper-body shot of one character) conditioned on 3 global + 15 local attribute
 * fields; any field may be left unset (the model was trained with dropped fields).  They take no silhouette here – the feed runs them
 * with `pose_present = 0`.  A card always names the character's *outfit* (global) + the main colours; the remaining fields (face,
 * hair details, accessories, gesture …) are filled in at random with different probabilities so that cards are varied but not
 * over-specified.
 */
import type { Labels, Vocab } from "./attributes";

type Rnd = () => number;
const pick = <T,>(a: readonly T[], rnd: Rnd): T => a[Math.floor(rnd() * a.length)];

/** is this the anime vocabulary (as opposed to the leg one)? */
export const isAnimeVocab = (v: Vocab) => !!v.global.anime_outfit;

/** fields that are always set, and how likely each of the others is */
const ALWAYS = ["anime_hair_color", "anime_hair_style", "anime_eye_color", "anime_outfit_color", "anime_skin_tone", "anime_expression", "anime_view"];
const CHANCE: Record<string, number> = {
  anime_eye_shape: 0.6, anime_body_type: 0.5, anime_accessory: 0.5, anime_neckwear: 0.35, anime_gesture: 0.35,
  anime_face_detail: 0.25, anime_trait: 0.3, anime_eyewear: 0.12,
};
/** "none" / "human" are real values but a card that spells them out is rarely what the user is after */
const RARE = new Set(["none", "human"]);

export function randomAnimeLabels(v: Vocab, rnd: Rnd): Labels {
  const L: Labels = { global: {}, local: {} };
  if (v.global.domain?.length) L.global.domain = v.global.domain[0];
  L.global.anime_outfit = pick(v.global.anime_outfit, rnd);
  if (rnd() < 0.8) L.global.anime_style = pick(v.global.anime_style, rnd);
  for (const f of Object.keys(v.local)) {
    const vals = v.local[f];
    if (!vals.length) continue;
    if (!ALWAYS.includes(f) && rnd() >= (CHANCE[f] ?? 0.3)) continue;
    const pool = vals.filter((x) => !RARE.has(x));
    L.local[f] = f === "anime_trait" && rnd() < 0.3 ? "human" : pick(pool.length ? pool : vals, rnd);
  }
  return L;
}

/** themes of the anime feed (the chips next to "For you") */
export const ANIME_PRESETS: { name: string; labels: Labels }[] = [
  { name: "School", labels: { global: { anime_outfit: "sailor_blouse", anime_style: "modern_moe" }, local: { anime_outfit_color: "navy", anime_expression: "sweet_smile" } } },
  { name: "Maid & lolita", labels: { global: { anime_outfit: "maid", anime_style: "key_visual" }, local: { anime_outfit_color: "black", anime_accessory: "bow_headband" } } },
  { name: "Fantasy", labels: { global: { anime_outfit: "mage_robe", anime_style: "painterly" }, local: { anime_outfit_color: "indigo", anime_trait: "elf_ears", anime_hair_color: "silver" } } },
  { name: "Kimono", labels: { global: { anime_outfit: "kimono", anime_style: "soft_watercolor" }, local: { anime_outfit_color: "crimson", anime_hair_style: "bun" } } },
  { name: "Cozy", labels: { global: { anime_outfit: "hoodie", anime_style: "pastel_soft" }, local: { anime_outfit_color: "pastel_lavender", anime_expression: "sleepy" } } },
  { name: "Retro 90s", labels: { global: { anime_outfit: "varsity_jacket", anime_style: "retro_90s" }, local: { anime_outfit_color: "red" } } },
];

/** the anime vocabulary's hair-colour / eye-colour words → a rough placeholder tint for a card that is still generating */
export const ANIME_TINTS: Record<string, string> = {
  black: "#2a2a33", white: "#d8d8e0", silver: "#8d8fa0", pink: "#b0607f", rose_pink: "#b0607f", sakura_pink: "#b8789a", blue: "#2f4f8a",
  navy: "#1f2f55", green: "#2f6a52", brown: "#6a4a38", purple: "#5b3a8a", yellow: "#b09a3a", orange: "#b0642f", red: "#8a2b3a", crimson: "#8a2b3a",
  lavender: "#7a68a8", teal: "#2f7a7a", mint: "#5fa58f", cream: "#cbbd9e", beige: "#a58f73",
};
