import type { Frame, Hand } from "./api";

// MediaPipe hand topology (same bone list as src/data/features_v2.py) + palm edges for drawing.
export const BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20], [5, 9], [9, 13], [13, 17],
];
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const PALM = [0, 1, 5, 9, 13, 17];

export const HAND_COLOR = { left: "#2a78d6", right: "#eb6834" } as const;

// Avatar palette (neutral, high contrast against the light stage)
const SKIN = "#e8b893", SKIN_DARK = "#c98f68", SHIRT = "#2f3a4a", SHIRT_LIGHT = "#3d4b5f", HAIR = "#2b211c";

type P = [number, number];
type Box = [number, number, number, number];

/**
 * MediaPipe normalises x by the image width and y by the image height. The INCLUDE recordings
 * (exemplar / dictionary clips) are 1920 x 1080, so drawing x and y with one scale squeezes the body
 * sideways by 16:9 (narrow shoulders, long neck). withAspect() converts a frame to true proportions
 * (x in units of the image height) before the avatar is drawn.
 */
export const SOURCE_ASPECT = 16 / 9;

export function withAspect(f: Frame, aspect: number): Frame {
  if (aspect === 1) return f;
  const fx = (p: [number, number]): [number, number] => (p[0] > 0 ? [p[0] * aspect, p[1]] : p);
  return {
    hands: f.hands.map((h) => ({ ...h, points: h.points.map(fx) })),
    pose: f.pose ? f.pose.map(fx) : null,
  };
}

type DrawOpts = {
  mirror?: boolean;          // selfie view: mirror x for display only (inference uses unmirrored frames)
  fit?: boolean;             // scale to fill the canvas (per frame)
  box?: Box;                 // fixed [x0, x1, y0, y1] in image units, e.g. a whole clip's bounds
  jointHeat?: number[][];    // optional per-joint importance (2 x 21) from the explainer
  handScale?: number;        // enlarge each hand around its own wrist (keeps true wrist position)
  clear?: boolean;
  pose?: P[] | null;         // 33 body points: draws faint shoulders/arms in the live overlay
};

function transform(W: number, H: number, pts: P[], opts: DrawOpts) {
  let tx = (x: number) => (opts.mirror ? 1 - x : x) * W;
  let ty = (y: number) => y * H;
  if (opts.fit || opts.box) {
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const [x0, x1, y0, y1] = opts.box ?? [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const s = 0.92 * Math.min(W / Math.max(x1 - x0, 0.15), H / Math.max(y1 - y0, 0.15));
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    tx = (x: number) => W / 2 + (x - cx) * s * (opts.mirror ? -1 : 1);
    ty = (y: number) => H / 2 + (y - cy) * s;
  }
  return { tx, ty };
}

function scaleHands(hands: Hand[], k: number): Hand[] {
  if (k === 1) return hands;
  return hands.map((h) => {
    const [wx, wy] = h.points[0];
    return { ...h, points: h.points.map(([x, y]) => [wx + (x - wx) * k, wy + (y - wy) * k] as P) };
  });
}

/** Hand skeleton (live overlay, compact previews), optionally with faint shoulders/arms. */
export function drawHands(ctx: CanvasRenderingContext2D, hands: Hand[], opts: DrawOpts = {}) {
  const { width: W, height: H } = ctx.canvas;
  if (opts.clear !== false) ctx.clearRect(0, 0, W, H);
  const u = Math.max(1, W / 480);
  if (opts.pose) {
    const { tx, ty } = transform(W, H, [], { mirror: opts.mirror });
    ctx.strokeStyle = "rgba(255,255,255,0.6)";
    ctx.lineWidth = 3 * u;
    ctx.lineCap = "round";
    for (const [a, b] of [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16]] as [number, number][]) {
      const pa = opts.pose[a], pb = opts.pose[b];
      if (!pa || !pb || pa[0] <= 0 || pb[0] <= 0) continue;
      ctx.beginPath(); ctx.moveTo(tx(pa[0]), ty(pa[1])); ctx.lineTo(tx(pb[0]), ty(pb[1])); ctx.stroke();
    }
  }
  if (!hands.length) return;
  const scaled = scaleHands(hands, opts.handScale ?? 1);
  const { tx, ty } = transform(W, H, scaled.flatMap((h) => h.points), opts);
  for (const hand of scaled) {
    const col = HAND_COLOR[hand.side];
    ctx.lineWidth = 2.5 * u;
    ctx.strokeStyle = col;
    ctx.lineCap = "round";
    for (const [a, b] of BONES) {
      const pa = hand.points[a], pb = hand.points[b];
      if (!pa || !pb) continue;
      ctx.beginPath(); ctx.moveTo(tx(pa[0]), ty(pa[1])); ctx.lineTo(tx(pb[0]), ty(pb[1])); ctx.stroke();
    }
    const heat = opts.jointHeat?.[hand.side === "left" ? 0 : 1];
    hand.points.forEach((p, j) => {
      ctx.beginPath();
      ctx.arc(tx(p[0]), ty(p[1]), (heat ? 3 + 7 * (heat[j] ?? 0) : 3.5) * u, 0, Math.PI * 2);
      ctx.fillStyle = heat ? `rgba(227,73,72,${0.35 + 0.65 * (heat[j] ?? 0)})` : "#ffffff";
      ctx.fill();
      ctx.lineWidth = 1.8 * u;
      ctx.strokeStyle = col;
      ctx.stroke();
    });
  }
}

/** Points that define the avatar's extent (upper body + hands), for a stable per-clip box. */
function framePoints(f: Frame, handScale: number): P[] {
  const pts: P[] = scaleHands(f.hands, handScale).flatMap((h) => h.points);
  if (f.pose) {
    for (const i of [0, 7, 8, 11, 12, 13, 14, 15, 16]) if (f.pose[i] && f.pose[i][0] > 0) pts.push(f.pose[i]);
    const ls = f.pose[11], rs = f.pose[12];
    if (ls[0] > 0 && rs[0] > 0) {
      const sw = Math.hypot(ls[0] - rs[0], ls[1] - rs[1]);
      pts.push([f.pose[0][0], f.pose[0][1] - 0.42 * sw]);                    // top of the head
      pts.push([(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2 + 0.65 * sw]);      // lower chest
    }
  }
  return pts;
}

export function clipBox(frames: Frame[], pad = 0.03, handScale = 1): Box | undefined {
  const pts = frames.flatMap((f) => framePoints(f, handScale));
  if (!pts.length) return undefined;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  let y1 = Math.max(...ys) + pad;
  // Crop to the signing space: hands resting at the start/end of a clip sit far below the chest and
  // would make the avatar tiny. Keep everything down to ~0.95 shoulder-widths below the shoulders.
  const withPose = frames.find((f) => f.pose && f.pose[11][0] > 0 && f.pose[12][0] > 0);
  if (withPose?.pose) {
    const ls = withPose.pose[11], rs = withPose.pose[12];
    const sw = Math.hypot(ls[0] - rs[0], ls[1] - rs[1]);
    y1 = Math.min(y1, (ls[1] + rs[1]) / 2 + 0.95 * sw);
  }
  return [Math.min(...xs) - pad, Math.max(...xs) + pad, Math.min(...ys) - pad, y1];
}

function limb(ctx: CanvasRenderingContext2D, a: P, b: P, width: number, color: string) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
}

/**
 * Human avatar: head (face), neck, torso, arms and detailed hands, driven by the 33 MediaPipe pose
 * points and the 2 x 21 hand landmarks of a real recording. Falls back to hands only without pose.
 */
export function drawAvatar(ctx: CanvasRenderingContext2D, f: Frame, opts: DrawOpts = {}) {
  const { width: W, height: H } = ctx.canvas;
  ctx.clearRect(0, 0, W, H);
  const k = opts.handScale ?? 1.6;
  if (!f.pose) { drawHands(ctx, f.hands, { ...opts, handScale: k, clear: false, fit: !opts.box }); return; }
  const { tx, ty } = transform(W, H, framePoints(f, k), opts);
  const T = (p: P): P => [tx(p[0]), ty(p[1])];
  const pose = f.pose;
  const ls = T(pose[11]), rs = T(pose[12]);
  const sw = Math.hypot(ls[0] - rs[0], ls[1] - rs[1]);
  const mid: P = [(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2];
  const nose = T(pose[0]);

  // neck + head (head size from shoulder width, position from the nose)
  // real proportions: the head is about half a shoulder-width wide; the nose sits near its centre
  const headR = sw * 0.26;                       // vertical half-height of the head
  const headC: P = [nose[0], nose[1] - headR * 0.12];
  // the pose "shoulders" are the joints; the base of the neck sits ~0.2 shoulder-widths above the
  // line joining them (trapezius), so the collar rises towards the neck instead of sagging
  const neckW = sw * 0.26;
  const neckBase: P = [mid[0], mid[1] - sw * 0.11];
  limb(ctx, [neckBase[0], neckBase[1] + sw * 0.06], [headC[0], headC[1] + headR * 0.9], neckW, SKIN_DARK);

  // torso (shirt): shoulders down to a synthesised waist (hips are usually out of frame)
  const drop = sw * 0.9;
  const out = (p: P, s: number): P => [p[0] + (p[0] - mid[0]) * s, p[1]];
  ctx.fillStyle = SHIRT;
  ctx.beginPath();
  ctx.moveTo(...out(ls, 0.06));
  ctx.quadraticCurveTo(ls[0] + (mid[0] - ls[0]) * 0.45, neckBase[1] - sw * 0.01, neckBase[0] + (ls[0] > rs[0] ? 1 : -1) * neckW * 0.55, neckBase[1]);
  ctx.quadraticCurveTo(neckBase[0], neckBase[1] + sw * 0.07, neckBase[0] - (ls[0] > rs[0] ? 1 : -1) * neckW * 0.55, neckBase[1]);
  ctx.quadraticCurveTo(rs[0] + (mid[0] - rs[0]) * 0.45, neckBase[1] - sw * 0.01, ...out(rs, 0.06));
  ctx.lineTo(rs[0] + (rs[0] - mid[0]) * 0.05, rs[1] + drop);
  ctx.lineTo(ls[0] + (ls[0] - mid[0]) * 0.05, ls[1] + drop);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = SKIN;
  ctx.beginPath(); ctx.ellipse(headC[0], headC[1], headR * 0.78, headR * 1.05, 0, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = HAIR;
  ctx.beginPath(); ctx.ellipse(headC[0], headC[1] - headR * 0.45, headR * 0.82, headR * 0.62, 0, Math.PI, Math.PI * 2); ctx.fill();
  // face: eyes + mouth from the pose, so the head turns with the signer
  ctx.fillStyle = "#3a2a20";
  for (const i of [2, 5]) {
    if (pose[i] && pose[i][0] > 0) { const e = T(pose[i]); ctx.beginPath(); ctx.arc(e[0], e[1], Math.max(1.5, sw * 0.016), 0, Math.PI * 2); ctx.fill(); }
  }
  if (pose[9][0] > 0 && pose[10][0] > 0) {
    const m1 = T(pose[9]), m2 = T(pose[10]);
    ctx.strokeStyle = "#9b4a3c"; ctx.lineWidth = Math.max(1.5, sw * 0.012);
    ctx.beginPath(); ctx.moveTo(m1[0], m1[1]); ctx.quadraticCurveTo((m1[0] + m2[0]) / 2, (m1[1] + m2[1]) / 2 + sw * 0.018, m2[0], m2[1]); ctx.stroke();
  }

  // arms: sleeve (shoulder->elbow), forearm (elbow->wrist). The hand's own wrist landmark is used
  // when available (more precise than the pose wrist). Pose 11/13/15 and hand slot "left" are both
  // MediaPipe's "left" (the signer's own left side).
  const handBySide: Record<string, Hand | undefined> = Object.fromEntries(f.hands.map((h) => [h.side, h]));
  const arms: [number, number, number, "left" | "right"][] = [[11, 13, 15, "left"], [12, 14, 16, "right"]];
  for (const [s, e, w, side] of arms) {
    if (pose[e][0] <= 0) continue;
    const S = T(pose[s]), E = T(pose[e]);
    const hw = handBySide[side]?.points[0];
    const Wr = hw ? T(hw) : T(pose[w]);
    limb(ctx, S, E, sw * 0.13, SHIRT_LIGHT);
    limb(ctx, E, Wr, sw * 0.095, SKIN_DARK);
  }

  // hands: filled palm + fingers, coloured outline per hand slot
  for (const hand of scaleHands(f.hands, k)) {
    const pts = hand.points.map(T);
    const col = HAND_COLOR[hand.side];
    ctx.fillStyle = SKIN;
    ctx.beginPath();
    PALM.forEach((j, i) => (i ? ctx.lineTo(pts[j][0], pts[j][1]) : ctx.moveTo(pts[j][0], pts[j][1])));
    ctx.closePath(); ctx.fill();
    for (const fing of FINGERS) {
      const chain = [pts[0], ...fing.map((j) => pts[j])];
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.strokeStyle = SKIN; ctx.lineWidth = Math.max(3, sw * 0.042);
      ctx.beginPath(); chain.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.stroke();
      ctx.strokeStyle = col; ctx.lineWidth = Math.max(1, sw * 0.011);
      ctx.beginPath(); chain.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.stroke();
    }
    for (const j of [4, 8, 12, 16, 20]) {
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(pts[j][0], pts[j][1], Math.max(1.5, sw * 0.013), 0, Math.PI * 2); ctx.fill();
    }
  }
}
