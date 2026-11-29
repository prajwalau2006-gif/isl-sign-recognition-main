import { useEffect, useMemo, useState } from "react";
import { Play, Square, Undo2, Trash2, Volume2, Sparkles, AlertTriangle, RotateCcw } from "lucide-react";
import { api, speak, type Demo, type Info, type SignEvent } from "../lib/api";
import { useLiveSession, type Extraction, type Source } from "../lib/useLiveSession";
import { CameraStage } from "../components/CameraStage";
import { Card, ExplainPanel, PageHeader, TopKBars, Empty } from "../components/ui";

export default function LivePage() {
  const live = useLiveSession();
  const [mode, setMode] = useState<"sign" | "continuous">("sign");
  const [info, setInfo] = useState<Info | null>(null);
  const [cats, setCats] = useState<string[]>([]);
  const [polished, setPolished] = useState<string | null>(null);
  const [lastSign, setLastSign] = useState<SignEvent | null>(null);
  const [demos, setDemos] = useState<Demo[]>([]);
  const [srcKey, setSrcKey] = useState("camera");
  const [extraction, setExtraction] = useState<Extraction>("browser");
  const [sensitivity, setSensitivity] = useState<"sensitive" | "balanced" | "strict">("balanced");

  useEffect(() => { api.info().then(setInfo).catch(() => setInfo(null)); api.demoVideos().then(setDemos).catch(() => {}); }, []);
  const chosenSource = (): Source => {
    if (srcKey === "camera") return { kind: "camera" };
    const d = demos.find((x) => String(x.id) === srcKey)!;
    return { kind: "video", url: `/api/demo-videos/${d.id}`, name: d.name };
  };
  useEffect(() => {
    const e = live.events[0];
    if (e && (e.type === "sign" || e.type === "unknown")) setLastSign(e);
  }, [live.events]);
  useEffect(() => { if (live.status === "live") live.send({ type: "mode", mode }); }, [mode, live.status]); // eslint-disable-line
  useEffect(() => { if (live.status === "live") live.send({ type: "categories", categories: cats }); }, [cats, live.status]); // eslint-disable-line
  useEffect(() => {
    if (live.status !== "live") return;
    const th = sensitivity === "sensitive" ? 0.35 : sensitivity === "balanced" ? 0.45 : 0.75;
    live.send({ type: "threshold", threshold: th });
  }, [sensitivity, live.status]); // eslint-disable-line
  useEffect(() => setPolished(null), [live.result?.transcript.length]);

  const handleSourceChange = (newKey: string) => {
    setSrcKey(newKey);
    if (live.status === "live" || live.status === "ended") {
      live.stop();
    }
    const d = demos.find((x) => String(x.id) === newKey);
    if (d) {
      if (d.kind === "continuous") {
        setMode("continuous");
      } else {
        setMode("sign");
      }
    }
    setLastSign(null);
    live.clearEvents();
  };

  const handleExtractionChange = (newEx: Extraction) => {
    setExtraction(newEx);
    if (live.status === "live" || live.status === "ended") {
      live.stop();
    }
  };

  const demo = srcKey === "camera" ? undefined : demos.find((x) => String(x.id) === srcKey);
  const transcript = live.result?.transcript ?? [];
  const sentence = polished ?? live.result?.sentence ?? "";
  const q = live.result?.quality;
  const heat = useMemo(() => lastSign?.explanation?.joint_importance, [lastSign]);

  return (
    <div className="mx-auto max-w-7xl">
      <PageHeader
        title="Live recognition"
        subtitle="Sign in front of your webcam. In sign-by-sign mode, lower your hands briefly between signs; continuous mode reads signs from a sliding window."
        right={
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-xl border border-line bg-white p-1 text-sm" role="tablist" aria-label="Recognition mode">
              {(["sign", "continuous"] as const).map((m) => (
                <button key={m} role="tab" aria-selected={mode === m} onClick={() => setMode(m)}
                  className={`rounded-lg px-3 py-1.5 ${mode === m ? "bg-brand text-white" : "text-ink-2"}`}>
                  {m === "sign" ? "Sign-by-sign" : "Continuous"}
                </button>
              ))}
            </div>
            {live.status === "ended" && <button className="btn-primary" onClick={live.replay}><RotateCcw size={16} /> Play again</button>}
            {live.status === "live" || live.status === "ended"
              ? <button className="btn-ghost" onClick={live.stop}><Square size={16} /> Stop</button>
              : <button className="btn-primary" onClick={() => live.start(mode, chosenSource(), extraction)}><Play size={16} /> Start</button>}
          </div>
        }
      />
      {live.error && (
        <div className="mb-4 flex items-center gap-2 rounded-xl border border-bad/30 bg-bad/5 px-4 py-3 text-sm text-bad">
          <AlertTriangle size={16} /> {live.error}
        </div>
      )}
      <div className="grid gap-5 lg:grid-cols-[1.6fr_1fr]">
        <div className="space-y-5">
          <CameraStage videoRef={live.videoRef} result={live.result} status={live.status} jointHeat={heat}
            mirror={live.source.kind === "camera"} engine={live.engine} />
          <div className="flex flex-wrap items-center gap-3 text-sm">
            <label className="flex items-center gap-2 text-ink-2">Input
              <select value={srcKey} onChange={(e) => handleSourceChange(e.target.value)}
                className="max-w-[22rem] rounded-lg border border-line bg-white px-2 py-1 text-ink focus:border-brand" aria-label="Video input">
                <option value="camera">Webcam</option>
                {demos.some((d) => d.kind === "single" || d.kind === "include") && (
                  <optgroup label="Single Word Signs (Held-out Test)">
                    {demos.filter((d) => d.kind === "single" || d.kind === "include").map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                  </optgroup>
                )}
                {demos.some((d) => d.kind === "external_single") && (
                  <optgroup label="Single Word Signs (External Signers)">
                    {demos.filter((d) => d.kind === "external_single").map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                  </optgroup>
                )}
                {demos.some((d) => d.kind === "continuous") && (
                  <optgroup label="Continuous Sentences (Multi-word)">
                    {demos.filter((d) => d.kind === "continuous").map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                  </optgroup>
                )}
              </select>
            </label>
            <label className="flex items-center gap-2 text-ink-2">Hand tracking
              <select value={extraction} onChange={(e) => handleExtractionChange(e.target.value as Extraction)}
                className="rounded-lg border border-line bg-white px-2 py-1 text-ink focus:border-brand" aria-label="Hand tracking engine">
                <option value="browser">In browser (fast, private)</option>
                <option value="server">On server</option>
              </select>
            </label>
            <label className="flex items-center gap-2 text-ink-2">Sensitivity
              <select value={sensitivity} onChange={(e) => setSensitivity(e.target.value as any)}
                className="rounded-lg border border-line bg-white px-2 py-1 text-ink focus:border-brand" aria-label="Recognition sensitivity">
                <option value="sensitive">Sensitive (0.35) · Live & Demo</option>
                <option value="balanced">Balanced (0.45) · Recommended</option>
                <option value="strict">Strict (0.75) · In-Domain</option>
              </select>
            </label>
            {live.engine && <span className="text-xs text-muted tabular">{live.engine}{live.detectMs != null ? ` · ${live.detectMs.toFixed(0)} ms/frame` : ""}</span>}
          </div>
          {demo && (
            <div className={`rounded-xl border px-4 py-2.5 text-sm ${demo.kind === "continuous" ? "border-brand/40 bg-brand/5" : "border-line bg-white"}`}>
              <span className="text-ink-2">Expected: </span><span className="font-medium capitalize">{demo.expected}</span>
              <span className="ml-2 text-xs text-muted">{demo.source}</span>
              {demo.kind === "continuous" && (
                <p className="mt-1 text-xs text-brand">
                  Continuous recognition mode active: words are transcribed sequentially from the continuous sliding stream into the live transcript.
                </p>
              )}
              {live.status === "ended" && <p className="mt-1 text-xs text-ink-2">Video finished. Press “Play again” to watch it once more.</p>}
            </div>
          )}
          <Card title="Transcript" right={
            <div className="flex gap-2">
              <button className="btn-ghost !px-2 !py-1" onClick={() => live.send({ type: "undo" })} disabled={!transcript.length} aria-label="Undo last sign"><Undo2 size={15} /></button>
              <button className="btn-ghost !px-2 !py-1" onClick={() => { live.send({ type: "reset" }); setLastSign(null); live.clearEvents(); }} disabled={!transcript.length} aria-label="Clear transcript"><Trash2 size={15} /></button>
            </div>}>
            {transcript.length ? (
              <>
                <div className="flex flex-wrap gap-2">
                  {transcript.map((t, i) => (
                    <span key={i} className={`chip ${t.source === "custom" ? "bg-warn/20 text-ink" : "bg-brand/10 text-brand"}`} title={`confidence ${(t.confidence * 100).toFixed(0)}%`}>
                      {t.label.toUpperCase()}
                    </span>
                  ))}
                </div>
                <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl bg-surface px-4 py-3">
                  <p className="text-lg">{sentence}</p>
                  <div className="flex gap-2">
                    {info?.llm_available && (
                      <button className="btn-ghost" onClick={() => api.sentence(transcript.map((t) => t.label), true).then((r) => setPolished(r.sentence))}>
                        <Sparkles size={15} /> Polish
                      </button>
                    )}
                    <button className="btn-primary" onClick={() => speak(sentence)}><Volume2 size={15} /> Speak</button>
                  </div>
                </div>
              </>
            ) : <Empty>Recognised signs appear here and are turned into an English sentence you can play aloud.</Empty>}
          </Card>
        </div>

        <div className="space-y-5">
          <Card title="Last sign">
            {lastSign ? (
              <div>
                <div className="mb-3 flex items-baseline justify-between">
                  <div className="text-3xl font-semibold capitalize">
                    {lastSign.type === "unknown" ? (
                      lastSign.top5?.[0] ? (
                        <span className="text-ink flex items-baseline gap-2">
                          {lastSign.top5[0].label}
                          <span className="text-xs font-normal text-muted">(Borderline match)</span>
                        </span>
                      ) : <span className="text-ink-2">Not sure</span>
                    ) : lastSign.label}
                  </div>
                  <span className={`chip ${lastSign.type === "unknown" ? "bg-warn/20 text-ink" : lastSign.source === "custom" ? "bg-warn/20" : "bg-good/15 text-good"}`}>
                    {lastSign.type === "unknown" ? (lastSign.top5?.[0] ? `${(lastSign.top5[0].prob * 100).toFixed(0)}% candidate` : "rejected") : lastSign.source === "custom" ? "custom sign" : `${((lastSign.confidence ?? 0) * 100).toFixed(0)}% sure`}
                  </span>
                </div>
                {lastSign.type === "unknown" && (
                  <div className="mb-3">
                    <p className="text-sm text-ink-2">
                      {lastSign.top5?.[0] ? "Below current threshold. Best candidate predictions:" : "The model was not confident enough to verify a clear sign. Candidate options:"}
                    </p>
                    {lastSign.top5?.[0] && (
                      <button
                        onClick={() => {
                          const cand = lastSign.top5![0];
                          live.appendManual(cand.label, cand.prob);
                          setLastSign({ ...lastSign, type: "sign", label: cand.label, source: "model", confidence: cand.prob });
                        }}
                        className="mt-2 text-xs font-medium text-brand hover:underline"
                      >
                        + Accept "{lastSign.top5[0].label}" and add to transcript
                      </button>
                    )}
                  </div>
                )}
                {lastSign.top5 && <TopKBars items={lastSign.top5} />}
                <p className="mt-3 text-xs text-muted tabular">{lastSign.frames} frames · {lastSign.latency_ms} ms model time</p>
              </div>
            ) : <Empty>Start the camera and sign a word.</Empty>}
          </Card>

          {lastSign?.explanation && <Card title="Why this prediction"><ExplainPanel ex={lastSign.explanation} /></Card>}

          <Card title="Signer guidance">
            {q ? (
              <div>
                <div className="flex items-center gap-3">
                  <div className="h-2 flex-1 rounded-full bg-line/60">
                    <div className="h-2 rounded-full" style={{ width: `${q.score * 100}%`, background: q.score > 0.7 ? "#1baf7a" : q.score > 0.4 ? "#eda100" : "#e34948" }} />
                  </div>
                  <span className="text-sm tabular">{(q.score * 100).toFixed(0)}%</span>
                </div>
                <ul className="mt-3 space-y-1 text-sm text-ink-2">
                  {q.tips.length ? q.tips.map((t) => <li key={t}>• {t}</li>) : <li>• Framing looks good</li>}
                </ul>
              </div>
            ) : <p className="text-sm text-ink-2">Shows hand visibility, distance and framing while the camera runs.</p>}
          </Card>

          <Card title="Vocabulary filter">
            <p className="mb-2 text-xs text-ink-2">Optional: restrict recognition to a few categories for a focused conversation.</p>
            <div className="flex flex-wrap gap-1.5">
              {info?.categories.map((c) => {
                const on = cats.includes(c);
                return (
                  <button key={c} onClick={() => setCats(on ? cats.filter((x) => x !== c) : [...cats, c])}
                    className={`rounded-full border px-2.5 py-1 text-xs ${on ? "border-brand bg-brand text-white" : "border-line text-ink-2 hover:bg-surface"}`}>
                    {c.replace(/_/g, " ")}
                  </button>
                );
              })}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
