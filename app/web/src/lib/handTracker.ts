import { FilesetResolver, HandLandmarker, PoseLandmarker, type HandLandmarkerResult, type PoseLandmarkerResult } from "@mediapipe/tasks-vision";

/**
 * Browser-side MediaPipe hand tracking (WebAssembly + GPU).
 *
 * Same model file (/models/hand_landmarker.task, float16 v1), library version (0.10.21) and
 * thresholds (0.3) as the Python extractor that produced the training data, so the 128-D frame is
 * built exactly like src/extraction/hand_landmarks.py:
 *   [0:63]  slot 0 = MediaPipe "Left"  hand, 21 x (x, y, z)
 *   [63:126] slot 1 = MediaPipe "Right" hand
 *   [126:128] presence flags
 * Frames come from the UNMIRRORED camera image, as in training.
 */
let landmarker: HandLandmarker | null = null;
let loading: Promise<HandLandmarker> | null = null;
let poser: PoseLandmarker | null = null;
let poseLoading: Promise<PoseLandmarker> | null = null;
export let trackerDelegate: "GPU" | "CPU" | null = null;

/** Body pose (BlazePose full, as in the training keypoints): needed by body-relative (v3) models. */
export async function getPoseLandmarker(): Promise<PoseLandmarker> {
  if (poser) return poser;
  if (poseLoading) return poseLoading;
  poseLoading = (async () => {
    const fileset = await FilesetResolver.forVisionTasks("/mediapipe");
    const make = (delegate: "GPU" | "CPU") =>
      PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "/models/pose_landmarker_full.task", delegate },
        runningMode: "VIDEO", numPoses: 1,
        minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
      });
    try { poser = await make("GPU"); } catch { poser = await make("CPU"); }
    return poser;
  })();
  return poseLoading;
}

/** 33 pose points (x, y) -> 66 floats; zeros when no person is visible. */
export function poseToArray(res: PoseLandmarkerResult | null): Float32Array {
  const out = new Float32Array(66);
  const lm = res?.landmarks?.[0];
  if (lm) lm.forEach((p, i) => { out[2 * i] = p.x; out[2 * i + 1] = p.y; });
  return out;
}

export async function getHandLandmarker(): Promise<HandLandmarker> {
  if (landmarker) return landmarker;
  if (loading) return loading;
  loading = (async () => {
    const fileset = await FilesetResolver.forVisionTasks("/mediapipe");
    const make = (delegate: "GPU" | "CPU") =>
      HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "/models/hand_landmarker.task", delegate },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.3,
        minHandPresenceConfidence: 0.3,
        minTrackingConfidence: 0.3,
      });
    try {
      landmarker = await make("GPU");
      trackerDelegate = "GPU";
    } catch {
      landmarker = await make("CPU");
      trackerDelegate = "CPU";
    }
    return landmarker;
  })();
  return loading;
}

/** Slot policy: maps MediaPipe results to left (0) / right (1) slots with spatial-position fallback. */
export function toFrame(res: HandLandmarkerResult): Float32Array {
  const f = new Float32Array(128);
  const hands = res.landmarks ?? [];
  const labels = (res.handedness ?? []).map((h) => h?.[0]?.categoryName ?? "Unknown");
  const put = (slot: number, pts: { x: number; y: number; z: number }[]) => {
    pts.forEach((p, j) => {
      f[slot * 63 + j * 3] = p.x;
      f[slot * 63 + j * 3 + 1] = p.y;
      f[slot * 63 + j * 3 + 2] = p.z;
    });
    f[126 + slot] = 1;
  };
  if (hands.length === 1) {
    if (labels[0] === "Left") put(0, hands[0]);
    else if (labels[0] === "Right") put(1, hands[0]);
    else put(hands[0][0].x < 0.5 ? 0 : 1, hands[0]);
  } else if (hands.length >= 2) {
    const [a, b] = labels;
    if ((a === "Left" || a === "Right") && (b === "Left" || b === "Right") && a !== b) {
      put(a === "Left" ? 0 : 1, hands[0]);
      put(b === "Left" ? 0 : 1, hands[1]);
    } else {
      // Spatial fallback: left-most hand in frame to slot 0, right-most to slot 1
      const sorted = hands.slice(0, 2).map((h) => ({ h, x: h[0].x })).sort((p, q) => p.x - q.x);
      put(0, sorted[0].h);
      put(1, sorted[1].h);
    }
  }
  return f;
}

/** WebSocket payload "LMK2": magic + float64 capture time (s) + 128 (hands) or 194 (hands + pose) float32. */
export function packFrame(f: Float32Array, tSeconds: number): ArrayBuffer {
  const buf = new ArrayBuffer(12 + f.length * 4);
  new Uint8Array(buf, 0, 4).set([76, 77, 75, 50]);
  new DataView(buf).setFloat64(4, tSeconds, true);
  new Float32Array(buf, 12, f.length).set(f);
  return buf;
}

/**
 * Parity check (diagnostics): run in-browser MediaPipe on every frame of a demo video and compare
 * with the Python landmarks of the same video. Exposed as window.islParityCheck(videoId).
 */
export async function parityCheck(videoId: number, maxFrames = 80) {
  const ref = await fetch(`/api/demo-videos/${videoId}/landmarks`).then((r) => r.json());
  const v = document.createElement("video");
  v.src = `/api/demo-videos/${videoId}`;
  v.muted = true;
  await new Promise((res) => (v.onloadeddata = res));
  const c = document.createElement("canvas");
  c.width = 640;
  c.height = Math.round((v.videoHeight / v.videoWidth) * 640);
  const lm = await getHandLandmarker();
  let flagsAgree = 0, flagsTotal = 0, diffSum = 0, diffN = 0;
  const n = Math.min(maxFrames, ref.frames.length);
  for (let i = 0; i < n; i++) {
    v.currentTime = (i + 0.5) / ref.fps;
    await new Promise((res) => (v.onseeked = res));
    c.getContext("2d")!.drawImage(v, 0, 0, c.width, c.height);
    const f = toFrame(lm.detectForVideo(c, 1000 + i * 40));
    const g: number[] = ref.frames[i];
    for (let h = 0; h < 2; h++) {
      flagsTotal++;
      if ((f[126 + h] > 0.5) === (g[126 + h] > 0.5)) flagsAgree++;
      if (f[126 + h] > 0.5 && g[126 + h] > 0.5)
        for (let k = h * 63; k < h * 63 + 63; k += 3) { diffSum += Math.abs(f[k] - g[k]) + Math.abs(f[k + 1] - g[k + 1]); diffN += 2; }
    }
  }
  return { frames: n, flag_agreement: flagsAgree / flagsTotal, mean_abs_xy_diff: diffN ? diffSum / diffN : null, delegate: trackerDelegate };
}
(window as any).islParityCheck = parityCheck;
