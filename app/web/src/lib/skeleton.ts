import type { Frame, Hand } from "./api";

// MediaPipe hand topology (same bone list as src/data/features_v2.py) + palm edges for drawing.
export const BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20], [5, 9], [9, 13], [13, 17],
];
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const PALM = [0, 1, 5, 9, 13, 17];

export const HAND_COLOR = { left: "#2a78d6", right: "#eb6834" } as const;

// Avatar palette (natural warm skin tones, modern athletic apparel, high contrast)
const SKIN = "#edd2be", SKIN_SHADOW = "#cca183", SKIN_PALM = "#e4bfa3";
const SHIRT = "#1e293b", SHIRT_TRIM = "#334155", SHIRT_ACCENT = "#293548";
const HAIR = "#261a15", EYE_COLOR = "#2a1a14", LIP_COLOR = "#b5594b";

type P = [number, number];
type Box = [number, number, number, number];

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

export function clipBox(frames: Frame[], pad = 0.03, handScale = 1.15): Box | undefined {
  const pts = frames.flatMap((f) => framePoints(f, handScale));
  if (!pts.length) return undefined;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  let y1 = Math.max(...ys) + pad;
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
 * Modern natural human avatar: realistic proportions, contoured athletic apparel,
 * articulated anatomical hands with palm shading and finger joints, and facial expression.
 */
export function drawAvatar(ctx: CanvasRenderingContext2D, f: Frame, opts: DrawOpts = {}) {
  const { width: W, height: H } = ctx.canvas;
  ctx.clearRect(0, 0, W, H);
  const k = opts.handScale ?? 1.15; // Natural proportion
  if (!f.pose) { drawHands(ctx, f.hands, { ...opts, handScale: k, clear: false, fit: !opts.box }); return; }
  const { tx, ty } = transform(W, H, framePoints(f, k), opts);
  const T = (p: P): P => [tx(p[0]), ty(p[1])];
  const pose = f.pose;
  const ls = T(pose[11]), rs = T(pose[12]);
  const sw = Math.max(Math.hypot(ls[0] - rs[0], ls[1] - rs[1]), W * 0.22);
  const mid: P = [(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2];
  const nose = T(pose[0]);

  // --- 1. Neck and Trapezius ---
  const headR = sw * 0.26;
  const headC: P = [nose[0], nose[1] - headR * 0.12];
  const neckW = sw * 0.24;
  const neckBase: P = [mid[0], mid[1] - sw * 0.08];

  // Neck shadow & base
  ctx.fillStyle = SKIN_SHADOW;
  ctx.beginPath();
  ctx.moveTo(headC[0] - neckW * 0.42, headC[1] + headR * 0.6);
  ctx.lineTo(headC[0] + neckW * 0.42, headC[1] + headR * 0.6);
  ctx.lineTo(neckBase[0] + neckW * 0.52, neckBase[1] + sw * 0.06);
  ctx.lineTo(neckBase[0] - neckW * 0.52, neckBase[1] + sw * 0.06);
  ctx.closePath();
  ctx.fill();

  // Neck front highlight
  ctx.fillStyle = SKIN;
  ctx.beginPath();
  ctx.ellipse(headC[0], headC[1] + headR * 0.85, neckW * 0.38, sw * 0.08, 0, 0, Math.PI * 2);
  ctx.fill();

  // --- 2. Modern Torso & Shirt ---
  const drop = sw * 0.95;
  const out = (p: P, s: number): P => [p[0] + (p[0] - mid[0]) * s, p[1]];

  // Torso base
  ctx.fillStyle = SHIRT;
  ctx.beginPath();
  ctx.moveTo(...out(ls, 0.08));
  // Natural curved shoulders to collar
  ctx.quadraticCurveTo(ls[0] + (mid[0] - ls[0]) * 0.5, neckBase[1] - sw * 0.02, neckBase[0] + (ls[0] > rs[0] ? 1 : -1) * neckW * 0.55, neckBase[1]);
  ctx.quadraticCurveTo(neckBase[0], neckBase[1] + sw * 0.06, neckBase[0] - (ls[0] > rs[0] ? 1 : -1) * neckW * 0.55, neckBase[1]);
  ctx.quadraticCurveTo(rs[0] + (mid[0] - rs[0]) * 0.5, neckBase[1] - sw * 0.02, ...out(rs, 0.08));
  // Torso side contours
  ctx.lineTo(rs[0] + (rs[0] - mid[0]) * 0.04, rs[1] + drop);
  ctx.lineTo(ls[0] + (ls[0] - mid[0]) * 0.04, ls[1] + drop);
  ctx.closePath();
  ctx.fill();

  // Shirt chest contour highlight
  ctx.fillStyle = SHIRT_ACCENT;
  ctx.beginPath();
  ctx.ellipse(mid[0], mid[1] + sw * 0.25, sw * 0.35, sw * 0.28, 0, 0, Math.PI);
  ctx.fill();

  // Modern crewneck collar trim
  ctx.strokeStyle = SHIRT_TRIM;
  ctx.lineWidth = Math.max(2.5, sw * 0.025);
  ctx.beginPath();
  ctx.arc(neckBase[0], neckBase[1] - sw * 0.01, neckW * 0.5, 0.2 * Math.PI, 0.8 * Math.PI);
  ctx.stroke();

  // --- 3. Anatomical Head, Realistic Ears, Hair & Facial Features ---
  // Realistic ears
  for (const earSign of [-1, 1]) {
    const earX = headC[0] + earSign * headR * 0.76;
    const earY = headC[1] + headR * 0.05;
    ctx.fillStyle = SKIN_SHADOW;
    ctx.beginPath();
    ctx.ellipse(earX, earY, headR * 0.16, headR * 0.3, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = SKIN;
    ctx.beginPath();
    ctx.ellipse(earX - earSign * headR * 0.03, earY, headR * 0.11, headR * 0.22, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Head oval with gentle tapered chin contour
  ctx.fillStyle = SKIN;
  ctx.beginPath();
  ctx.ellipse(headC[0], headC[1], headR * 0.76, headR * 1.02, 0, 0, Math.PI * 2);
  ctx.fill();

  // Natural cheek warmth & chin contour
  ctx.fillStyle = "rgba(235, 150, 130, 0.22)";
  ctx.beginPath();
  ctx.arc(headC[0] - headR * 0.42, headC[1] + headR * 0.2, headR * 0.26, 0, Math.PI * 2);
  ctx.arc(headC[0] + headR * 0.42, headC[1] + headR * 0.2, headR * 0.26, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = SKIN_SHADOW;
  ctx.beginPath();
  ctx.arc(headC[0], headC[1] + headR * 0.88, headR * 0.22, 0, Math.PI);
  ctx.fill();

  // Natural hair style (neatly combed crown above the forehead, parted left, NO eye mask)
  ctx.fillStyle = HAIR;
  ctx.beginPath();
  // Hair crown volume over top of head
  ctx.ellipse(headC[0], headC[1] - headR * 0.45, headR * 0.82, headR * 0.65, 0, Math.PI, Math.PI * 2);
  ctx.fill();

  // Forehead hairline curve - strictly above the eyebrows (y <= headC[1] - headR * 0.28)
  ctx.beginPath();
  ctx.moveTo(headC[0] - headR * 0.74, headC[1] - headR * 0.32);
  ctx.quadraticCurveTo(headC[0] - headR * 0.25, headC[1] - headR * 0.52, headC[0] + headR * 0.1, headC[1] - headR * 0.36);
  ctx.quadraticCurveTo(headC[0] + headR * 0.45, headC[1] - headR * 0.28, headC[0] + headR * 0.74, headC[1] - headR * 0.32);
  ctx.quadraticCurveTo(headC[0], headC[1] - headR * 0.88, headC[0] - headR * 0.74, headC[1] - headR * 0.32);
  ctx.closePath();
  ctx.fill();

  // Facial features: Expressive almond eyes, delicate brows, nose, and lips
  for (const [ei, eyeSign] of [[2, -1], [5, 1]] as [number, number][]) {
    const eyePt = pose[ei] && pose[ei][0] > 0 ? T(pose[ei]) : [headC[0] + eyeSign * headR * 0.32, headC[1] - headR * 0.04] as P;
    const eyeW = Math.max(3.5, sw * 0.026);

    // Natural arched eyebrow
    ctx.strokeStyle = HAIR;
    ctx.lineWidth = Math.max(2.2, sw * 0.017);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(eyePt[0] - eyeW * 1.25, eyePt[1] - sw * 0.028);
    ctx.quadraticCurveTo(eyePt[0] - eyeSign * eyeW * 0.1, eyePt[1] - sw * 0.038, eyePt[0] + eyeW * 1.2, eyePt[1] - sw * 0.024);
    ctx.stroke();

    // Upper eyelid shadow/crease
    ctx.strokeStyle = "rgba(70, 45, 35, 0.4)";
    ctx.lineWidth = Math.max(1, sw * 0.008);
    ctx.beginPath();
    ctx.arc(eyePt[0], eyePt[1] - eyeW * 0.35, eyeW * 1.15, 1.1 * Math.PI, 1.9 * Math.PI);
    ctx.stroke();

    // Almond eye white (sclera)
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.ellipse(eyePt[0], eyePt[1], eyeW * 1.15, eyeW * 0.72, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "rgba(100, 60, 45, 0.35)";
    ctx.lineWidth = 1;
    ctx.stroke();

    // Iris (warm expressive brown)
    ctx.fillStyle = EYE_COLOR;
    ctx.beginPath();
    ctx.arc(eyePt[0], eyePt[1], eyeW * 0.62, 0, Math.PI * 2);
    ctx.fill();

    // Pupil
    ctx.fillStyle = "#0c0807";
    ctx.beginPath();
    ctx.arc(eyePt[0], eyePt[1], eyeW * 0.34, 0, Math.PI * 2);
    ctx.fill();

    // Crisp white specular catchlight
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(eyePt[0] - eyeW * 0.22, eyePt[1] - eyeW * 0.22, eyeW * 0.22, 0, Math.PI * 2);
    ctx.fill();
  }

  // Refined nose bridge & nostrils
  ctx.strokeStyle = SKIN_SHADOW;
  ctx.lineWidth = Math.max(1.8, sw * 0.013);
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(nose[0], headC[1] - headR * 0.08);
  ctx.lineTo(nose[0] - sw * 0.004, nose[1] - sw * 0.005);
  ctx.lineTo(nose[0] + sw * 0.018, nose[1]);
  ctx.stroke();

  // Natural lips with Cupid's bow
  if (pose[9][0] > 0 && pose[10][0] > 0) {
    const m1 = T(pose[9]), m2 = T(pose[10]);
    const mMid: P = [(m1[0] + m2[0]) / 2, (m1[1] + m2[1]) / 2];
    ctx.fillStyle = LIP_COLOR;
    ctx.beginPath();
    ctx.moveTo(m1[0], m1[1]);
    ctx.quadraticCurveTo((m1[0] + mMid[0]) / 2, mMid[1] - sw * 0.018, mMid[0], mMid[1] - sw * 0.012);
    ctx.quadraticCurveTo((m2[0] + mMid[0]) / 2, mMid[1] - sw * 0.018, m2[0], m2[1]);
    ctx.quadraticCurveTo(mMid[0], mMid[1] + sw * 0.024, m1[0], m1[1]);
    ctx.closePath();
    ctx.fill();
  }

  // --- 4. Educational Posture Skeleton Overlay & Anatomical Arms ---
  const handBySide: Record<string, Hand | undefined> = Object.fromEntries(f.hands.map((h) => [h.side, h]));
  const arms: [number, number, number, "left" | "right"][] = [[11, 13, 15, "left"], [12, 14, 16, "right"]];

  // Posture Crossbar (Shoulder-to-Shoulder)
  ctx.strokeStyle = "rgba(148, 163, 184, 0.4)";
  ctx.lineWidth = Math.max(2, sw * 0.015);
  ctx.beginPath();
  ctx.moveTo(ls[0], ls[1]);
  ctx.lineTo(rs[0], rs[1]);
  ctx.stroke();

  for (const [s, e, w, side] of arms) {
    if (pose[e][0] <= 0) continue;
    const S = T(pose[s]), E = T(pose[e]);
    const hw = handBySide[side]?.points[0];
    const Wr = hw ? T(hw) : T(pose[w]);
    const isLeft = side === "left";
    const armGuideCol = isLeft ? "#0ea5e9" : "#f97316";

    // 4A. Luminous Educational Posture Guide Lines (behind the arms)
    ctx.strokeStyle = isLeft ? "rgba(14, 165, 233, 0.45)" : "rgba(249, 115, 22, 0.45)";
    ctx.lineWidth = Math.max(4, sw * 0.03);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(S[0], S[1]);
    ctx.lineTo(E[0], E[1]);
    ctx.lineTo(Wr[0], Wr[1]);
    ctx.stroke();

    // 4B. Realistic Arm Flesh & Sleeves
    // Deltoid / Shoulder cap
    ctx.fillStyle = SHIRT;
    ctx.beginPath();
    ctx.arc(S[0], S[1], sw * 0.082, 0, Math.PI * 2);
    ctx.fill();

    // Bicep / Sleeve
    limb(ctx, S, E, sw * 0.14, SHIRT_TRIM);

    // Elbow joint
    ctx.fillStyle = SKIN_SHADOW;
    ctx.beginPath();
    ctx.arc(E[0], E[1], sw * 0.065, 0, Math.PI * 2);
    ctx.fill();

    // Forearm (tapering to wrist)
    limb(ctx, E, Wr, sw * 0.105, SKIN);

    // 4C. Posture Joint Tracking Nodes (Shoulder, Elbow, Wrist)
    for (const [pt, r] of [[S, sw * 0.038], [E, sw * 0.032], [Wr, sw * 0.035]] as [P, number][]) {
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(pt[0], pt[1], r, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = armGuideCol;
      ctx.lineWidth = Math.max(2, sw * 0.015);
      ctx.stroke();
    }

    // Wrist tracking ring with side identification
    ctx.strokeStyle = armGuideCol;
    ctx.lineWidth = Math.max(3.5, sw * 0.026);
    ctx.beginPath();
    ctx.arc(Wr[0], Wr[1], sw * 0.05, 0, Math.PI * 2);
    ctx.stroke();
  }

  // --- 5. Articulated Anatomical Hand Mapping ---
  for (const hand of scaleHands(f.hands, k)) {
    const pts = hand.points.map(T);
    const isLeft = hand.side === "left";
    const handCol = isLeft ? "#0284c7" : "#ea580c";
    const jointGlow = isLeft ? "#38bdf8" : "#fb923c";

    // Palm base (natural warm skin tone)
    ctx.fillStyle = SKIN_PALM;
    ctx.beginPath();
    PALM.forEach((j, i) => (i ? ctx.lineTo(pts[j][0], pts[j][1]) : ctx.moveTo(pts[j][0], pts[j][1])));
    ctx.closePath();
    ctx.fill();

    // Palm perimeter shading
    ctx.strokeStyle = SKIN_SHADOW;
    ctx.lineWidth = Math.max(1.8, sw * 0.014);
    ctx.stroke();

    // Palm crease line
    ctx.strokeStyle = "rgba(180, 110, 75, 0.4)";
    ctx.lineWidth = Math.max(1, sw * 0.008);
    ctx.beginPath();
    ctx.moveTo(pts[1][0], pts[1][1]);
    ctx.quadraticCurveTo(pts[0][0] + (pts[9][0] - pts[0][0]) * 0.4, pts[0][1] + (pts[9][1] - pts[0][1]) * 0.4, pts[17][0], pts[17][1]);
    ctx.stroke();

    // Articulated fingers: Flesh pass + bone structure + glowing knuckle joint nodes
    for (const fing of FINGERS) {
      const chain = [pts[0], ...fing.map((j) => pts[j])];

      // Flesh pass (natural finger body)
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.strokeStyle = SKIN;
      ctx.lineWidth = Math.max(4.5, sw * 0.04);
      ctx.beginPath();
      chain.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
      ctx.stroke();

      // Educational bone alignment segment line
      ctx.strokeStyle = handCol;
      ctx.lineWidth = Math.max(1.8, sw * 0.014);
      ctx.beginPath();
      chain.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
      ctx.stroke();

      // Glowing knuckle joint nodes (MCP, PIP, DIP)
      fing.slice(0, 3).forEach((j) => {
        ctx.fillStyle = jointGlow;
        ctx.beginPath();
        ctx.arc(pts[j][0], pts[j][1], Math.max(2.4, sw * 0.018), 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.stroke();
      });
    }

    // Fingertips (clean rounded pads with glowing tracker dot & nail contour)
    for (const j of [4, 8, 12, 16, 20]) {
      ctx.fillStyle = jointGlow;
      ctx.beginPath();
      ctx.arc(pts[j][0], pts[j][1], Math.max(3.2, sw * 0.024), 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(pts[j][0], pts[j][1], Math.max(1.4, sw * 0.01), 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
