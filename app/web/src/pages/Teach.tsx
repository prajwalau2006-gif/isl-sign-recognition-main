import { useEffect, useState } from "react";
import { GraduationCap, Play, Square, Trash2, CheckCircle2, AlertTriangle } from "lucide-react";
import { api } from "../lib/api";
import { useLiveSession } from "../lib/useLiveSession";
import { CameraStage } from "../components/CameraStage";
import { Card, PageHeader, Empty } from "../components/ui";

const TARGET = 3;

/** Few-shot enrolment: teach the system a new sign with a few examples (no retraining). */
export default function TeachPage() {
  const live = useLiveSession();
  const [label, setLabel] = useState("");
  const [active, setActive] = useState<string | null>(null);
  const [count, setCount] = useState(0);
  const [signs, setSigns] = useState<{ label: string; examples: number }[]>([]);
  const refresh = () => api.customSigns().then(setSigns).catch(() => {});
  useEffect(() => { refresh(); }, []);

  useEffect(() => {
    const e = live.events[0];
    if (e?.type === "enrolled" && e.label === active) {
      setCount(e.examples ?? 0);
      if ((e.examples ?? 0) >= TARGET) { live.send({ type: "enroll", label: "" }); setActive(null); refresh(); }
    }
  }, [live.events]); // eslint-disable-line

  const begin = () => {
    const l = label.trim();
    if (!l) return;
    setActive(l);
    const existing = signs.find((s) => s.label.toLowerCase() === l.toLowerCase())?.examples ?? 0;
    setCount(existing);
    live.clearEvents();
    live.send({ type: "reset" });
    live.send({ type: "enroll", label: l });
  };

  return (
    <div className="mx-auto max-w-6xl">
      <PageHeader title="Teach a new sign"
        subtitle={`Add a sign the model has never seen, or your personal way of signing a word. Record ${TARGET} examples; the sign is learned instantly from their embeddings, with no retraining and no video stored.`} />
      {live.error && (
        <div className="mb-4 flex items-center gap-2 rounded-xl border border-bad/30 bg-bad/5 px-4 py-3 text-sm text-bad">
          <AlertTriangle size={16} /> {live.error}
        </div>
      )}
      <div className="grid gap-5 lg:grid-cols-[1.5fr_1fr]">
        <Card title="Record examples" right={live.status === "live"
          ? <button className="btn-ghost !py-1" onClick={live.stop}><Square size={14} /> Stop</button>
          : <button className="btn-primary !py-1" onClick={() => live.start("sign")}><Play size={14} /> Start camera</button>}>
          <CameraStage videoRef={live.videoRef} result={live.result} status={live.status} engine={live.engine} />
          {live.result?.quality && live.result.quality.tips.length > 0 && (
            <div className="mt-2 rounded-lg bg-warn/10 px-3 py-1.5 text-xs text-ink-2">
              {live.result.quality.tips.join(" · ")}
            </div>
          )}
          <div className="mt-4 flex flex-wrap items-center gap-2">
            <input value={label} onChange={(e) => setLabel(e.target.value)} placeholder="Name of the sign, e.g. help"
              className="flex-1 rounded-xl border border-line px-3 py-2 text-sm outline-none focus:border-brand" aria-label="New sign name" disabled={!!active} />
            {active
              ? <button className="btn-ghost" onClick={() => { live.send({ type: "enroll", label: "" }); setActive(null); refresh(); }}>Finish</button>
              : <button className="btn-primary" onClick={begin} disabled={live.status !== "live" || !label.trim()}><GraduationCap size={16} /> Start teaching</button>}
          </div>
          {active && (
            <div className="mt-4 rounded-xl bg-warn/10 p-4 text-sm">
              <div className="font-medium">Perform “{active}”, then lower your hands. Repeat {TARGET} times.</div>
              <div className="mt-3 flex gap-2">
                {Array.from({ length: TARGET }).map((_, i) => (
                  <div key={i} className={`grid h-9 w-9 place-items-center rounded-full border ${i < count ? "border-good bg-good text-white" : "border-line bg-white text-muted"}`}>
                    {i < count ? <CheckCircle2 size={18} /> : i + 1}
                  </div>
                ))}
              </div>
            </div>
          )}
        </Card>
        <Card title="Your custom signs">
          {signs.length ? (
            <ul className="divide-y divide-line">
              {signs.map((s) => (
                <li key={s.label} className="flex items-center justify-between py-2 text-sm">
                  <span className="font-medium capitalize">{s.label}</span>
                  <span className="flex items-center gap-3 text-ink-2">{s.examples} examples
                    <button onClick={() => api.deleteCustom(s.label).then(refresh)} aria-label={`Delete ${s.label}`} className="text-muted hover:text-bad"><Trash2 size={15} /></button>
                  </span>
                </li>
              ))}
            </ul>
          ) : <Empty>No custom signs yet. Taught signs are recognised on the Live page alongside the 262 built-in signs.</Empty>}
          <p className="mt-4 text-xs leading-relaxed text-ink-2">
            How it works: each recording is embedded by the recognition network; a sign’s prototype is the mean embedding (prototypical
            networks). A custom sign is chosen only when it is closer than the model’s own best match, using thresholds validated in
            the Phase 2 evaluation.
          </p>
        </Card>
      </div>
    </div>
  );
}
