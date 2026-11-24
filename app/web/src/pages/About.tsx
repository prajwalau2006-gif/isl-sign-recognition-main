import { useEffect, useState } from "react";
import { api, type Info } from "../lib/api";
import { Card, PageHeader } from "../components/ui";

const STEPS = [
  ["Webcam", "MediaPipe runs in the browser; only landmark numbers (not video) go to the local server, never stored"],
  ["MediaPipe hands + body", "21 points per hand and 33 body points, same MediaPipe version as the training data (0.10.21)"],
  ["Segmentation", "Sign-by-sign (hand motion + pauses) or continuous sliding windows, timed in seconds"],
  ["v3 features", "Hands relative to the shoulders (body-relative position, handshape, bones, arm angles, velocities), train-fitted scaling"],
  ["Ensemble", "Validation-selected models (listed below), temperature-calibrated"],
  ["Trust gate", "Rejects unsure or unknown signs instead of guessing"],
  ["Language", "Glosses → English sentence → speech; text → signs performed by an avatar"],
];

export default function AboutPage() {
  const [info, setInfo] = useState<Info | null>(null);
  useEffect(() => { api.info().then(setInfo).catch(() => {}); }, []);
  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <PageHeader title="About SignBridge" subtitle="Real-time and continuous Indian Sign Language recognition. RV College of Engineering, Experiential Learning (III semester), ANN & DL." />
      <Card title="Pipeline">
        <ol className="grid gap-3 md:grid-cols-2">
          {STEPS.map(([t, d], i) => (
            <li key={t} className="flex gap-3 rounded-xl bg-surface p-3">
              <span className="grid h-7 w-7 shrink-0 place-items-center rounded-full bg-brand text-sm font-semibold text-white">{i + 1}</span>
              <div><div className="font-medium">{t}</div><div className="text-sm text-ink-2">{d}</div></div>
            </li>
          ))}
        </ol>
      </Card>
      <div className="grid gap-5 md:grid-cols-2">
        <Card title="What is new in Phase 2">
          <ul className="space-y-2 text-sm text-ink-2">
            <li><b className="text-ink">Trustworthy output:</b> calibrated confidence and an “I’m not sure” gate for unknown signs.</li>
            <li><b className="text-ink">Teach a sign:</b> few-shot enrolment of new or personal signs without retraining.</li>
            <li><b className="text-ink">Explanations:</b> which frames and fingers drove each prediction.</li>
            <li><b className="text-ink">Two-way conversation:</b> signs → speech and text/speech → sign animations.</li>
            <li><b className="text-ink">Signer guidance:</b> live feedback on visibility, distance and framing.</li>
            <li><b className="text-ink">Privacy by design:</b> landmarks only; no video stored.</li>
          </ul>
        </Card>
        <Card title="Model in use">
          {info ? (
            <dl className="grid grid-cols-2 gap-y-2 text-sm">
              <dt className="text-ink-2">Members</dt><dd>{info.members.map((m) => m.name).join(", ")}</dd>
              <dt className="text-ink-2">Selection</dt><dd>{info.member_selection}</dd>
              <dt className="text-ink-2">Vocabulary</dt><dd>{info.num_classes} signs, {info.categories.length} categories</dd>
              <dt className="text-ink-2">Temperature</dt><dd className="tabular">{info.calibration.temperature.toFixed(3)}</dd>
              <dt className="text-ink-2">Confidence gate</dt><dd className="tabular">≥ {(info.calibration.max_prob_threshold * 100).toFixed(0)}%</dd>
            </dl>
          ) : <p className="text-sm text-ink-2">Backend not reachable.</p>}
        </Card>
      </div>
      <Card title="Data and credits">
        <ul className="space-y-1 text-sm text-ink-2">
          <li>Training data: INCLUDE (AI4Bharat / IIT Madras), Sridhar et al., ACM Multimedia 2020.</li>
          <li>New-signer test videos (CC BY 4.0): “A Video Dataset of the Hand Gestures of Indian Sign Language Words used in Emergency Situations”, Mendeley Data, DOI 10.17632/2vfdm42337.1; “Indian Sign Language Video and Text dataset for sentences (ISLVT)”, Mendeley Data, DOI 10.17632/98mzk82wbb.1.</li>
          <li>Hand landmarks: Google MediaPipe. UI: React, Vite, Tailwind CSS. Backend: FastAPI, PyTorch.</li>
        </ul>
      </Card>
    </div>
  );
}
