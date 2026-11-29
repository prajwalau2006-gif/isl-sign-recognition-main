import { useState } from "react";
import { FileVideo, Loader2, Volume2 } from "lucide-react";
import { api, speak } from "../lib/api";
import { Card, ExplainPanel, PageHeader, TopKBars, Empty } from "../components/ui";

/** Offline recognition of a recorded clip (same pipeline as live). */
export default function UploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<"sign" | "continuous">("sign");
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [sel, setSel] = useState(0);

  const run = async () => {
    if (!file) return;
    setBusy(true); setErr(null); setRes(null);
    try { setRes(await api.video(file, mode)); setSel(0); } catch (e: any) { setErr(String(e.message ?? e)); } finally { setBusy(false); }
  };
  const ev = res?.events?.[sel];

  return (
    <div className="mx-auto max-w-6xl">
      <PageHeader title="Recognise a video" subtitle="Upload a recorded clip (MP4, MOV, AVI, WebM). It is analysed with the same models and then deleted from the server." />
      <Card>
        <div className="flex flex-wrap items-center gap-3">
          <label className="btn-ghost cursor-pointer">
            <FileVideo size={16} /> {file ? file.name : "Choose a video"}
            <input type="file" accept="video/*" className="hidden" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          </label>
          <select value={mode} onChange={(e) => setMode(e.target.value as any)} className="rounded-xl border border-line bg-white px-3 py-2 text-sm" aria-label="Analysis mode">
            <option value="sign">One or more separate signs</option>
            <option value="continuous">Continuous signing</option>
          </select>
          <button className="btn-primary" onClick={run} disabled={!file || busy}>{busy ? <Loader2 size={16} className="animate-spin" /> : null} Analyse</button>
        </div>
        {err && <p className="mt-3 text-sm text-bad">{err}</p>}
      </Card>
      {res && (
        <div className="mt-5 grid gap-5 lg:grid-cols-[1.4fr_1fr]">
          <Card title={`Timeline · ${res.duration_s}s · hands visible ${res.hand_frames_pct}%`}>
            {res.events.length ? (
              <>
                <div className="relative h-14 overflow-x-auto rounded-xl bg-surface">
                  {res.events.map((e: any, i: number) => {
                    const pctPos = res.duration_s > 0 ? Math.min(86, Math.max(0, (e.t / res.duration_s) * 86)) : i * 12;
                    return (
                      <button key={i} onClick={() => setSel(i)} title={`${e.label ?? "not sure"} (${e.t}s)`}
                        className={`absolute top-2 h-10 rounded-lg px-2 text-xs font-medium capitalize ${e.accepted ? "bg-brand text-white" : "bg-warn/40 text-ink"} ${sel === i ? "ring-2 ring-ink" : ""}`}
                        style={{ left: `${pctPos}%` }}>
                        {e.label ?? "?"}
                      </button>
                    );
                  })}
                </div>
                <div className="mt-4 flex items-center justify-between rounded-xl bg-surface px-4 py-3">
                  <span className="text-lg">{res.sentence || "No confident signs found."}</span>
                  {res.sentence && <button className="btn-primary" onClick={() => speak(res.sentence)}><Volume2 size={15} /> Speak</button>}
                </div>
              </>
            ) : <Empty>No sign segments were detected. Make sure hands are visible, or try continuous mode.</Empty>}
          </Card>
          <Card title="Selected sign">
            {ev ? (
              <>
                <div className="mb-2 text-2xl font-semibold capitalize">{ev.label ?? "Not sure"}</div>
                <p className="mb-3 text-xs text-ink-2">at {ev.t}s · {ev.frames} frames · {ev.accepted ? `${(ev.confidence * 100).toFixed(0)}% confident` : ev.reason}</p>
                <TopKBars items={ev.top5} />
                {ev.explanation && <div className="mt-4 border-t border-line pt-3"><ExplainPanel ex={ev.explanation} /></div>}
              </>
            ) : <Empty>Pick a sign on the timeline.</Empty>}
          </Card>
        </div>
      )}
    </div>
  );
}
