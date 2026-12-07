export interface Vocab {
  global: Record<string, string[]>;
  local: Record<string, string[]>;
}
export type Labels = { global: Record<string, string>; local: Record<string, string> };

/** Fields are sorted alphabetically, values numbered from 1, 0 = unset (same as legit_litert/attributes.py). */
export const sortedFields = (v: Vocab, g: "global" | "local") => Object.keys(v[g]).sort();

export function onehot(v: Vocab, g: "global" | "local", labels: Record<string, string>, pad: number): Float32Array {
  const fields = sortedFields(v, g);
  const out = new Float32Array(fields.length * pad);
  fields.forEach((f, i) => {
    const val = labels[f];
    const id = val ? v[g][f].indexOf(val) + 1 : 0;
    if (val && id === 0) throw new Error(`Unknown value ${g}.${f}=${val}`);
    // the vocabulary and the model must come from the same release: a vocabulary that is larger than the model's table
    // would silently light the wrong slot (or none) - fail loudly instead
    if (id >= pad) throw new Error(`Vocabulary does not match the model: ${g}.${f} has ${v[g][f].length} values but the model's table holds ${pad - 1}. Reload the page to fetch the matching vocabulary.`);
    out[i * pad + id] = 1;
  });
  return out;
}

export const GROUPS: { title: string; match: (f: string) => boolean }[] = [
  { title: "Garment", match: (f) => f.startsWith("garment_") },
  { title: "Hosiery", match: (f) => f.startsWith("hosiery_") },
  { title: "Shoes", match: (f) => f.startsWith("shoe_") },
  { title: "Body", match: (f) => f.startsWith("leg_") || f === "skin_tone" },
];

export const pretty = (s: string) => s.replace(/_/g, " ");

export const PRESETS: { name: string; labels: Labels }[] = [
  {
    name: "Gothic lolita",
    labels: {
      global: { outfit: "miniskirt", style: "lolita" },
      local: {
        garment_color: "black", garment_material: "cotton", hosiery_presence: "present", hosiery_color: "black",
        hosiery_opacity: "sheer", hosiery_type: "crew", leg_build: "slim", shoe_presence: "present",
        shoe_type: "boot", shoe_color: "black", skin_tone: "light",
      },
    },
  },
  {
    name: "Street denim",
    labels: {
      global: { outfit: "shorts", style: "street" },
      local: {
        garment_color: "blue", garment_material: "denim", shoe_presence: "present", shoe_color: "white",
        leg_build: "medium", skin_tone: "medium",
      },
    },
  },
  {
    name: "Office",
    labels: {
      global: { outfit: "miniskirt", style: "office" },
      local: {
        garment_color: "gray", hosiery_presence: "present", hosiery_color: "black", hosiery_opacity: "sheer",
        shoe_presence: "present", shoe_color: "black", leg_build: "slim", skin_tone: "light",
      },
    },
  },
  { name: "Empty", labels: { global: {}, local: {} } },
];

/** Keep only choices that exist in the vocabulary (releases may change it). */
export function sanitize(v: Vocab, l: Labels): Labels {
  const pick = (g: "global" | "local") =>
    Object.fromEntries(Object.entries(l[g]).filter(([f, val]) => v[g][f]?.includes(val)));
  return { global: pick("global"), local: pick("local") };
}

export function randomLabels(v: Vocab, rnd: () => number = Math.random): Labels {
  const out: Labels = { global: {}, local: {} };
  for (const g of ["global", "local"] as const)
    for (const f of sortedFields(v, g)) {
      const vals = v[g][f];
      const always = g === "global" || f === "garment_color" || f === "skin_tone" || f === "leg_build";
      if (always || rnd() < 0.45) out[g][f] = vals[Math.floor(rnd() * vals.length)];
    }
  return out;
}
