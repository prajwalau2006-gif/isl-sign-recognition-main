// Typed client for the FastAPI backend (app/server/main.py).

export type Hand = { side: "left" | "right"; points: [number, number][] };
/** One recorded frame: hands + optional 33 body points (MediaPipe pose, image coordinates). */
export type Frame = { hands: Hand[]; pose: [number, number][] | null };

export type TopK = { index: number; label: string; category: string; prob: number };

export type Explanation = {
  target: number;
  frame_importance: number[];
  joint_groups: Record<string, number>;
  joint_importance: number[][];
};

export type SignEvent = {
  type: "sign" | "unknown" | "enrolled";
  label?: string | null;
  source?: "model" | "custom" | "rejected";
  confidence?: number;
  top5?: TopK[];
  max_prob?: number;
  frames?: number;
  latency_ms?: number;
  explanation?: Explanation;
  reason?: string;
  examples?: number;
};

export type LiveResult = {
  hands: Hand[];
  pose: [number, number][] | null;
  quality: { visibility: number; hand_scale: number | null; score: number; tips: string[] };
  state: string;
  mode: "sign" | "continuous";
  event: SignEvent | null;
  live: { label: string; prob: number; accepted: boolean } | null;
  enrolling: string | null;
  transcript: { label: string; confidence: number; source: string; t: number }[];
  sentence: string;
  timing: { mediapipe_ms: number; total_ms: number; fps: number };
};

export type Info = {
  members: { name: string; model_name: string; seed: number }[];
  member_selection: string;
  num_classes: number;
  categories: string[];
  calibration: { temperature: number; max_prob_threshold: number; energy_threshold: number };
  feature_set: string;
  uses_pose: boolean;
  report: Record<string, number>;
  stream: Record<string, unknown>;
  fewshot: Record<string, number>;
  llm_available: boolean;
};

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) throw new Error((await r.text()) || r.statusText);
  return r.json() as Promise<T>;
}

export const api = {
  info: () => fetch("/api/info").then((r) => json<Info>(r)),
  results: () => fetch("/api/results").then((r) => json<any>(r)),
  dataset: () =>
    fetch("/api/dataset").then((r) => json<{ categories: { name: string; signs: { index: number; label: string }[] }[] }>(r)),
  exemplar: (i: number) =>
    fetch(`/api/dataset/exemplar/${i}`).then((r) => json<{ label: string; category: string; frames: Frame[] }>(r)),
  sentence: (glosses: string[], use_llm = false) =>
    fetch("/api/sentence", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ glosses, use_llm }),
    }).then((r) => json<{ sentence: string; method: string; rule_based: string }>(r)),
  textToSign: (text: string) =>
    fetch("/api/text-to-sign", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    }).then((r) =>
      json<{ items: { word: string; known: boolean; display?: string; frames?: Frame[] }[]; known: number; total: number }>(r),
    ),
  demoVideos: () => fetch("/api/demo-videos").then((r) => json<Demo[]>(r)),
  customSigns: () => fetch("/api/custom-signs").then((r) => json<{ label: string; examples: number }[]>(r)),
  deleteCustom: (label: string) =>
    fetch(`/api/custom-signs/${encodeURIComponent(label)}`, { method: "DELETE" }).then((r) => json<unknown>(r)),
  video: (file: File, mode: "sign" | "continuous") => {
    const fd = new FormData();
    fd.append("file", file);
    return fetch(`/api/video?mode=${mode}`, { method: "POST", body: fd }).then((r) => json<any>(r));
  },
};

export function speak(text: string) {
  if (!text || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "en-IN";
  window.speechSynthesis.speak(u);
}

export const pct = (x: number | undefined | null, d = 1) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);

export type Demo = { id: number; name: string; source: string; expected: string; kind: "single" | "external_single" | "continuous" | "include" | "islvt" };
