/**
 * Leg-and-foot pose masks for the mask-refine (Feather Mix V2) students.
 *
 * A TypeScript port of `leg-mask/leg_rig.py` + `leg-mask/generate_mask.py` from the model repo (heyanzhuo/Legit-DiT,
 * `mask-refine/leg-mask`): a procedural lower body (pelvis, two bounded two-bone IK legs, four shoe families) is
 * projected with the same long-lens camera and rasterised on the CPU; the silhouette is area-sampled to the model's
 * 96 × 144 mask size and feathered with a 2 px Gaussian – what the Python tools do for the "rig" source.
 *
 * Only the silhouette is needed here, so the clay shading / depth buffer / dashed reference renders of the Python
 * version are left out.  The silhouette is rendered at 2× supersampling (like the original), reduced to 192 × 288,
 * cleaned of specks (connected components < 1.2 % of the largest), box-resampled to 96 × 144 and feathered.
 */

export const MASK_W = 96;
export const MASK_H = 144;
/** Gaussian radius (sigma) at 96 × 144 – the default of `generate_mask.py` */
export const FEATHER_RADIUS = 2;

type V3 = [number, number, number];
type M3 = [V3, V3, V3];

const FEMUR = 0.447, SHIN = 0.415;
export const BODY_SCALE = { slim: 0.86, athletic: 1.0, curvy: 1.16 } as const;
export type Build = keyof typeof BODY_SCALE;
export type ShoeFamily = "flat" | "sneaker" | "heel" | "boot";
export const SHOE_FAMILIES: ShoeFamily[] = ["flat", "sneaker", "heel", "boot"];

interface Foot { x: number; y: number; lift: number; yaw: number; pitch: number; kneeYaw: number }
interface Pose { name: string; left: Foot; right: Foot; pelvisX: number; pelvisY: number; pelvisZ: number; pelvisYaw: number }

const foot = (x: number, y: number, o: Partial<Foot> = {}): Foot => ({ x, y, lift: 0, yaw: 0, pitch: 0, kneeYaw: 0, ...o });
const pose = (name: string, left: Foot, right: Foot, o: Partial<Pose> = {}): Pose =>
  ({ name, left, right, pelvisX: 0, pelvisY: 0, pelvisZ: 0.962, pelvisYaw: 0, ...o });

export const POSES = {
  parallel: pose("parallel", foot(-0.125, 0.014, { yaw: -8 }), foot(0.126, 0.0, { yaw: 9 })),
  wide: pose("wide", foot(-0.201, 0.036, { yaw: -15 }), foot(0.199, -0.030, { yaw: 15 }), { pelvisZ: 0.954 }),
  stagger: pose("stagger", foot(-0.141, 0.184, { yaw: -9 }), foot(0.135, -0.105, { yaw: 14 }),
    { pelvisX: 0.026, pelvisY: -0.015, pelvisZ: 0.930, pelvisYaw: 9 }),
  cross: pose("cross", foot(0.073, 0.171, { yaw: -13, kneeYaw: -17 }), foot(0.141, -0.078, { yaw: 15 }),
    { pelvisX: 0.025, pelvisZ: 0.927, pelvisYaw: -8 }),
  heel_up: pose("heel_up", foot(-0.154, 0.070, { yaw: -11 }), foot(0.184, -0.097, { yaw: 14, pitch: -27, kneeYaw: 12 }),
    { pelvisX: -0.032, pelvisZ: 0.948, pelvisYaw: -9 }),
  bent: pose("bent", foot(-0.138, 0.088, { yaw: -11 }), foot(0.146, -0.250, { lift: 0.15, yaw: 8, pitch: -23, kneeYaw: 10 }),
    { pelvisX: -0.042, pelvisZ: 0.957, pelvisYaw: -7 }),
} satisfies Record<string, Pose>;
export type PoseName = keyof typeof POSES;
export const POSE_NAMES = Object.keys(POSES) as PoseName[];

/** The `leg_pose` attribute value of the mask-refine vocabulary that best describes each rig pose. */
export const POSE_LEG_POSE: Record<PoseName, string> = {
  parallel: "feet_together", wide: "feet_apart", stagger: "staggered_feet", cross: "ankles_crossed", heel_up: "weight_shift", bent: "weight_shift",
};

// ------------------------------------------------------------------ small vector helpers
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V3): V3 => mul(a, 1 / norm(a));
const apply = (m: M3, v: V3): V3 => [dot(m[0], v), dot(m[1], v), dot(m[2], v)];
const matmul = (a: M3, b: M3): M3 => {
  const col = (j: number): V3 => [b[0][j], b[1][j], b[2][j]];
  return [0, 1, 2].map((i) => [0, 1, 2].map((j) => dot(a[i], col(j)))) as M3;
};
const rad = (d: number) => (d * Math.PI) / 180;
const rotZ = (deg: number): M3 => { const c = Math.cos(rad(deg)), s = Math.sin(rad(deg)); return [[c, -s, 0], [s, c, 0], [0, 0, 1]]; };
const rotX = (deg: number): M3 => { const c = Math.cos(rad(deg)), s = Math.sin(rad(deg)); return [[1, 0, 0], [0, c, -s], [0, s, c]]; };
const column = (m: M3, j: number): V3 => [m[0][j], m[1][j], m[2][j]];
const clip = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));

export class RigError extends Error {}

function solveKnee(hip: V3, ankle: V3, kneeYaw: number) {
  const diff = sub(ankle, hip), length = norm(diff);
  if (!(Math.abs(FEMUR - SHIN) < length && length < FEMUR + SHIN)) throw new RigError(`Ankle is outside the leg's reachable range: ${length.toFixed(3)}`);
  const down = mul(diff, 1 / length);
  const pole = apply(rotZ(kneeYaw), [0, 1, 0]);
  const bend = unit(sub(pole, mul(down, dot(pole, down))));
  const along = (FEMUR ** 2 - SHIN ** 2 + length ** 2) / (2 * length);
  const knee = add(add(hip, mul(down, along)), mul(bend, Math.sqrt(Math.max(0, FEMUR ** 2 - along ** 2))));
  const thigh = unit(sub(knee, hip));
  const flex = (Math.acos(clip(dot(thigh, unit(sub(ankle, knee))), -1, 1)) * 180) / Math.PI;
  const hipForward = (Math.atan2(thigh[1], -thigh[2]) * 180) / Math.PI;
  const hipLateral = (Math.asin(clip(thigh[0], -1, 1)) * 180) / Math.PI;
  if (!(flex >= 0 && flex <= 115 && hipForward >= -28 && hipForward <= 75 && Math.abs(hipLateral) <= 37))
    throw new RigError(`Joint limit exceeded: knee=${flex.toFixed(1)}, hip=${hipForward.toFixed(1)}/${hipLateral.toFixed(1)}`);
  return knee;
}

// ------------------------------------------------------------------ meshes
interface Mesh { v: V3[]; f: [number, number, number][] }
const N_RING = 20;
const ANG = Array.from({ length: N_RING }, (_, i) => (i * 2 * Math.PI) / N_RING);

function ringMesh(rings: V3[][]): Mesh {
  const v = rings.flat();
  const n = rings[0].length;
  const f: Mesh["f"] = [];
  for (let r = 0; r < rings.length - 1; r++)
    for (let k = 0; k < n; k++) {
      const a = r * n + k, b = r * n + ((k + 1) % n);
      f.push([a, b, b + n], [a, b + n, a + n]);
    }
  const top = (rings.length - 1) * n;
  for (let k = 1; k < n - 1; k++) f.push([0, k + 1, k]);
  for (let k = 1; k < n - 1; k++) f.push([top, top + k, top + k + 1]);
  return { v, f };
}

const ring = (c: V3, right: V3, front: V3, w: number, d: number): V3[] =>
  ANG.map((a) => add(add(c, mul(right, Math.cos(a) * w)), mul(front, Math.sin(a) * d)));

function limb(hip: V3, knee: V3, ankle: V3, instep: V3, scale: number, yaw: number): Mesh {
  const upper = [[0.0, .092, .099], [.15, .087, .096], [.39, .076, .083], [.70, .059, .066], [.93, .046, .052]];
  const lower = [[.07, .046, .052], [.23, .052, .060], [.43, .049, .056], [.68, .038, .044], [.89, .030, .035], [1.0, .029, .033]];
  const centers: [V3, number, number][] = upper.map(([t, w, d]) => [add(hip, mul(sub(knee, hip), t)), w, d]);
  centers.push([knee, .045, .051]);
  for (const [t, w, d] of lower) centers.push([add(knee, mul(sub(ankle, knee), t)), w, d]);
  centers.push([instep, .025, .025]);
  const across = apply(rotZ(yaw), [1, 0, 0]);
  const rings = centers.map(([c, w, d], i) => {
    const down = unit(sub(centers[Math.min(i + 1, centers.length - 1)][0], centers[Math.max(0, i - 1)][0]));
    const right = unit(sub(across, mul(down, dot(across, down))));
    const front = cross(right, down);
    return ring(c, right, front, w * scale, d * scale);
  });
  return ringMesh(rings);
}

function soleSections(kind: ShoeFamily): number[][] {
  if (kind === "heel") return [[-.063, .022, .005, .067], [-.045, .030, .045, .082], [.010, .035, .047, .091], [.069, .046, .012, .062], [.132, .043, .005, .044], [.188, .009, .009, .026]];
  if (kind === "boot") return [[-.072, .034, .006, .103], [-.042, .048, .004, .125], [.035, .051, .004, .108], [.108, .057, .004, .071], [.174, .040, .009, .054], [.196, .012, .015, .038]];
  if (kind === "sneaker") return [[-.068, .034, .012, .077], [-.043, .049, .004, .094], [.036, .050, .004, .086], [.111, .056, .005, .066], [.174, .040, .010, .053], [.196, .013, .016, .037]];
  return [[-.061, .029, .008, .057], [-.037, .041, .004, .070], [.030, .043, .004, .062], [.100, .050, .005, .050], [.151, .043, .008, .045], [.170, .014, .014, .035]];
}

function footwear(f: Foot, kind: ShoeFamily) {
  if (!(f.yaw >= -35 && f.yaw <= 35 && f.pitch >= -30 && f.pitch <= 23 && f.lift >= 0 && f.lift <= .24 && Math.abs(f.kneeYaw) <= 35))
    throw new RigError("Foot yaw, pitch, lift or knee orientation exceeds the rig limits");
  const R = matmul(rotZ(f.yaw), rotX(f.pitch));
  const rings = soleSections(kind).map(([y, width, sole, vamp]): V3[] =>
    ANG.map((a) => [width * Math.cos(a), y, sole + (vamp - sole) * Math.max(0, Math.sin(a))]));
  const shoe = ringMesh(rings);
  const rotated = shoe.v.map((p) => apply(R, p));
  const minZ = Math.min(...rotated.map((p) => p[2]));
  const position: V3 = [f.x, f.y, f.lift - minZ];
  const meshes: Mesh[] = [{ v: rotated.map((p) => add(p, position)), f: shoe.f }];
  if (kind === "boot") {
    const cuff = ([[.04, .047, .056], [.135, .041, .044], [.205, .047, .046]] as number[][])
      .map(([z, w, d]) => ring([0, -.016, z], [1, 0, 0], [0, 1, 0], w, d));
    const m = ringMesh(cuff);
    meshes.push({ v: m.v.map((p) => add(apply(R, p), position)), f: m.f });
  }
  const ankleZ = kind === "heel" ? .140 : kind === "flat" ? .104 : .113;
  const insZ = { heel: .071, flat: .050, sneaker: .067, boot: .083 }[kind];
  return {
    ankle: add(position, apply(R, [0, -.006, ankleZ])),
    instep: add(position, apply(R, [0, .014, insZ])),
    meshes,
  };
}

function makeRig(p: Pose, build: Build, shoe: ShoeFamily) {
  const scale = BODY_SCALE[build];
  const raise = shoe === "flat" ? -.009 : shoe === "heel" ? .027 : 0;
  const pelvis: V3 = [p.pelvisX, p.pelvisY, p.pelvisZ + raise];
  const R = rotZ(p.pelvisYaw);
  const rings = ([[-.056, .146, .099], [.010, .197, .110], [.092, .205, .115], [.157, .174, .095], [.30, .159, .087], [.41, .155, .088]])
    .map(([z, w, d]) => ring(add(pelvis, [0, 0, z]), column(R, 0), column(R, 1), w * scale, d * scale));
  const meshes: Mesh[] = [ringMesh(rings)];
  const joints = {} as Record<"left" | "right", { knee: V3; ankle: V3 }>;
  for (const [side, f] of [[-1, p.left], [1, p.right]] as const) {
    const hip = add(pelvis, apply(R, [side * (.105 + .019 * scale), 0, 0]));
    const { ankle, instep, meshes: shoes } = footwear(f, shoe);
    const knee = solveKnee(hip, ankle, f.kneeYaw);
    meshes.push(limb(hip, knee, ankle, instep, scale, p.pelvisYaw), ...shoes);
    joints[side < 0 ? "left" : "right"] = { knee, ankle };
  }
  return { meshes, joints };
}

// ------------------------------------------------------------------ camera + rasteriser (silhouette only)
function camera(yawDeg: number, pitchDeg: number): M3 {
  if (Math.abs(yawDeg) > 60 || Math.abs(pitchDeg) > 10) throw new RigError("Camera yaw must be within ±60° and pitch within ±10°");
  const yaw = rad(yawDeg), pitch = rad(pitchDeg);
  const eye: V3 = [Math.sin(yaw) * Math.cos(pitch), Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch)];
  const right: V3 = [Math.cos(yaw), -Math.sin(yaw), 0];
  return [right, cross(right, eye), eye];
}

function rasterize(meshes: Mesh[], T: M3, width: number, height: number): Uint8Array {
  const cov = new Uint8Array(width * height);
  for (const m of meshes) {
    const P = m.v.map((v) => {
      const p = apply(T, sub(v, [0, 0, .54]));
      const k = (height * .75) / (1 - .22 * p[2]);
      return [p[0] * k + width / 2, -p[1] * k + height / 2] as [number, number];
    });
    for (const [ia, ib, ic] of m.f) {
      const a = P[ia], b = P[ib], c = P[ic];
      const x0 = Math.max(Math.floor(Math.min(a[0], b[0], c[0])), 0), y0 = Math.max(Math.floor(Math.min(a[1], b[1], c[1])), 0);
      const x1 = Math.min(Math.ceil(Math.max(a[0], b[0], c[0])) + 1, width), y1 = Math.min(Math.ceil(Math.max(a[1], b[1], c[1])) + 1, height);
      if (x1 <= x0 || y1 <= y0) continue;
      const abx = b[0] - a[0], aby = b[1] - a[1], acx = c[0] - a[0], acy = c[1] - a[1];
      const area = abx * acy - aby * acx;
      if (Math.abs(area) < 1e-6) continue;
      for (let y = y0; y < y1; y++) {
        const py = y + .5 - a[1];
        for (let x = x0; x < x1; x++) {
          const px = x + .5 - a[0];
          const bu = (px * acy - py * acx) / area, cu = (abx * py - aby * px) / area;
          if (bu >= -1e-6 && cu >= -1e-6 && bu + cu <= 1 + 1e-6) cov[y * width + x] = 1;
        }
      }
    }
  }
  return cov;
}

// ------------------------------------------------------------------ silhouette → model mask
/** 4-connected components; keep those >= max(18, 1.2 % of the largest).  Returns null if there is no foreground. */
function dropSpecks(sil: Uint8Array, w: number, h: number): Uint8Array | null {
  const label = new Int32Array(w * h);
  const sizes: number[] = [0];
  const stack: number[] = [];
  for (let s = 0; s < sil.length; s++) {
    if (!sil[s] || label[s]) continue;
    const id = sizes.length; let n = 0;
    label[s] = id; stack.push(s);
    while (stack.length) {
      const i = stack.pop()!; n++;
      const x = i % w, y = (i / w) | 0;
      if (x > 0 && sil[i - 1] && !label[i - 1]) { label[i - 1] = id; stack.push(i - 1); }
      if (x < w - 1 && sil[i + 1] && !label[i + 1]) { label[i + 1] = id; stack.push(i + 1); }
      if (y > 0 && sil[i - w] && !label[i - w]) { label[i - w] = id; stack.push(i - w); }
      if (y < h - 1 && sil[i + w] && !label[i + w]) { label[i + w] = id; stack.push(i + w); }
    }
    sizes.push(n);
  }
  if (sizes.length === 1) return null;
  const keep = Math.max(18, Math.trunc(Math.max(...sizes) * 0.012));
  const out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) if (label[i] && sizes[label[i]] >= keep) out[i] = 1;
  return out;
}

/** Separable Gaussian blur (sigma = `radius`, edge pixels replicated) – the `feather()` of generate_mask.py.  In/out are uint8-range values. */
export function feather(src: ArrayLike<number>, w: number, h: number, radius = FEATHER_RADIUS): Float32Array {
  const out = Float32Array.from(src as ArrayLike<number>);
  if (radius <= 0) return out;
  const r = Math.ceil(radius * 3);
  const k = new Float32Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * radius * radius)); sum += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  const tmp = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let a = 0;
      for (let i = -r; i <= r; i++) a += out[y * w + clip(x + i, 0, w - 1)] * k[i + r];
      tmp[y * w + x] = a;
    }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let a = 0;
      for (let i = -r; i <= r; i++) a += tmp[clip(y + i, 0, h - 1) * w + x] * k[i + r];
      out[y * w + x] = a;
    }
  return out;
}

export interface MaskSpec { pose: PoseName; build: Build; shoe: ShoeFamily; yaw: number; pitch: number; /** small seeded variation around the preset (like `sample_pose`) */ jitter?: number }

export const maskKey = (s: MaskSpec) => `${s.pose}|${s.build}|${s.shoe}|${s.yaw}|${s.pitch}|${s.jitter ?? 0}`;

function mulberry(a: number) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Port of `sample_pose`: small changes around a readable pose, keeping both legs clear of each other. */
function samplePose(seed: number, base: PoseName, build: Build, shoe: ShoeFamily): Pose {
  const rnd = mulberry(seed >>> 0), u = (a: number, b: number) => a + (b - a) * rnd();
  const preset = POSES[base];
  const vary = (f: Foot): Foot => ({
    ...f, x: f.x + u(-.012, .012), y: f.y + u(-.024, .024), yaw: f.yaw + u(-5, 5),
    pitch: f.pitch ? f.pitch + u(-3, 3) : 0, lift: f.lift ? f.lift + u(-.025, .025) : 0, kneeYaw: f.kneeYaw + u(-5, 5),
  });
  for (let n = 0; n < 40; n++) {
    const p: Pose = {
      ...preset, left: vary(preset.left), right: vary(preset.right), pelvisX: preset.pelvisX + u(-.012, .012),
      pelvisZ: preset.pelvisZ + u(-.014, .004), pelvisYaw: preset.pelvisYaw + u(-4, 4),
    };
    try {
      const { joints } = makeRig(p, build, shoe);
      const seg = (j: { knee: V3; ankle: V3 }) => Array.from({ length: 10 }, (_, i) => add(j.knee, mul(sub(j.ankle, j.knee), i / 9)));
      const L = seg(joints.left), R = seg(joints.right);
      let min = Infinity;
      for (const a of L) for (const b of R) min = Math.min(min, norm(sub(a, b)));
      if (min >= .066 * BODY_SCALE[build]) return p;
    } catch (e) { if (!(e instanceof RigError)) throw e; }
  }
  return preset;
}

/**
 * Render one feathered 96 × 144 mask (values 0..1, row-major, white = leg).  Throws `RigError` for an unreachable pose or a
 * camera that crops the silhouette wrongly (hip must meet the top edge, feet must fit) – the same validity checks as the Python rig.
 */
export function renderLegMask(spec: MaskSpec, radius = FEATHER_RADIUS): Float32Array {
  const p = spec.jitter ? samplePose(spec.jitter, spec.pose, spec.build, spec.shoe) : POSES[spec.pose];
  const { meshes } = makeRig(p, spec.build, spec.shoe);
  const SS = 2, W = 192, H = 288, SW = W * SS;
  const cov = rasterize(meshes, camera(spec.yaw, spec.pitch), SW, H * SS);
  const row = (y: number) => { for (let x = 0; x < SW; x++) if (cov[y * SW + x]) return true; return false; };
  let sides = false;
  for (let y = 0; y < H * SS && !sides; y++) sides = !!cov[y * SW] || !!cov[y * SW + SW - 1];
  if (!row(0) || row(H * SS - 1) || sides) throw new RigError("The hip should meet the top crop and the remaining silhouette must fit");
  // The Python tool thresholds the clay render (blur 0.85 px at 2x, Lanczos down to 192x288) at backdrop-5 = 188, where a
  // surface is 86..180 grey on a 193 backdrop: i.e. a pixel counts once ~10 % of it is covered.  Same thing on the coverage:
  const soft = feather(cov, SW, H * SS, 0.85);
  const sil = new Uint8Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = 2 * y * SW + 2 * x;
      if ((soft[i] + soft[i + 1] + soft[i + SW] + soft[i + SW + 1]) / 4 > 0.1) sil[y * W + x] = 1;
    }
  const clean = dropSpecks(sil, W, H);
  if (!clean) throw new RigError("The pose reference has no foreground");
  let area = 0;
  for (let i = 0; i < clean.length; i++) area += clean[i];
  const frac = area / clean.length;
  if (!(frac >= 0.045 && frac <= 0.84)) throw new RigError("The reference foreground has an invalid area");
  // BOX resize 192x288 -> 96x144 (uint8 like PIL), then feather
  const small = new Uint8Array(MASK_W * MASK_H);
  for (let y = 0; y < MASK_H; y++)
    for (let x = 0; x < MASK_W; x++) {
      const i = 2 * y * W + 2 * x;
      small[y * MASK_W + x] = Math.round(((clean[i] + clean[i + 1] + clean[i + W] + clean[i + W + 1]) * 255) / 4);
    }
  const f = feather(small, MASK_W, MASK_H, radius);
  for (let i = 0; i < f.length; i++) f[i] = Math.round(f[i]) / 255;
  return f;
}

// ------------------------------------------------------------------ cache / library
const cache = new Map<string, Float32Array>();

/** Memoised `renderLegMask` (shared array – do not mutate). */
export function legMask(spec: MaskSpec): Float32Array {
  const k = maskKey(spec);
  let m = cache.get(k);
  if (!m) { m = renderLegMask(spec); cache.set(k, m); }
  return m;
}

/** Camera angles that stay readable (the Python tool samples ±60° / ±10°; the feed uses a calmer subset). */
const VIEWS: [number, number][] = [[0, 0], [-18, 0], [18, 0], [-32, 3], [32, -3], [10, 6]];

/**
 * The curated pool for the feed: every preset pose × a few camera views (× seeded variations of the pose).  Each entry is
 * rendered for the build / shoe family the feed asks for; combinations that break the rig limits are skipped.
 */
export const POSE_VIEWS: { pose: PoseName; yaw: number; pitch: number; jitter?: number }[] = POSE_NAMES.flatMap((pose) => [
  ...VIEWS.map(([yaw, pitch]) => ({ pose, yaw, pitch })),
  ...VIEWS.slice(0, 3).map(([yaw, pitch], i) => ({ pose, yaw, pitch, jitter: 101 + i * 17 + POSE_NAMES.indexOf(pose) * 1000 })),
]);

/** A random pool entry rendered for `build` / `shoe`; walks on to the next entry if a combination is invalid. */
export function pickMask(rnd: () => number, build: Build, shoe: ShoeFamily): { spec: MaskSpec; mask: Float32Array } {
  const start = Math.floor(rnd() * POSE_VIEWS.length);
  for (let n = 0; n < POSE_VIEWS.length; n++) {
    const pv = POSE_VIEWS[(start + n) % POSE_VIEWS.length];
    const spec: MaskSpec = { ...pv, build, shoe };
    try { return { spec, mask: legMask(spec) }; } catch (e) { if (!(e instanceof RigError)) throw e; }
  }
  throw new RigError("no valid pose in the pool");
}

/**
 * Pre-render the pool for the most common builds / shoes in idle slices (so the first feed images do not wait for the CPU
 * rasteriser).  Everything is memoised; `cancel()` stops it.
 */
export function prewarmMasks(builds: Build[] = ["athletic"], shoes: ShoeFamily[] = ["sneaker", "flat"]): { done: Promise<void>; cancel: () => void } {
  let stop = false;
  const todo: MaskSpec[] = [];
  for (const b of builds) for (const s of shoes) for (const pv of POSE_VIEWS) todo.push({ ...pv, build: b, shoe: s });
  const done = (async () => {
    for (const spec of todo) {
      if (stop) return;
      try { legMask(spec); } catch (e) { if (!(e instanceof RigError)) throw e; }
      await new Promise<void>((r) => setTimeout(r, 0));
    }
  })();
  return { done, cancel: () => { stop = true; } };
}

/** Mask (0..1) → grey ImageData for previews. */
export function maskToImageData(mask: Float32Array, w = MASK_W, h = MASK_H): ImageData {
  const px = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) { const v = Math.round(mask[i] * 255); px[i * 4] = px[i * 4 + 1] = px[i * 4 + 2] = v; px[i * 4 + 3] = 255; }
  return new ImageData(px, w, h);
}
