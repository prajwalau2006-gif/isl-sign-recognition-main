import { useEffect, useRef, useState } from "react";
import { Mic, Send, Volume2, Play, Square, RotateCcw, ArrowRight, AlertTriangle } from "lucide-react";
import { api, speak, type Frame } from "../lib/api";
import { useLiveSession } from "../lib/useLiveSession";
import { CameraStage } from "../components/CameraStage";
import { Card, PageHeader, SkeletonPlayer, Empty } from "../components/ui";

type Msg = { who: "signer" | "speaker"; text: string; items?: { word: string; known: boolean; display?: string; frames?: Frame[] }[] };

/** Two-way conversation: signs -> text/speech, and text/speech -> sign skeleton animation. */
export default function ConversePage() {
  const live = useLiveSession();
  const [mode, setMode] = useState<"sign" | "continuous">("sign");
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [text, setText] = useState("");
  const [playing, setPlaying] = useState<{ items: NonNullable<Msg["items"]>; k: number } | null>(null);
  const [listening, setListening] = useState(false);
  const recRef = useRef<any>(null);
  const SpeechRec = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

  useEffect(() => {
    if (live.status !== "live") return;
    live.send({ type: "mode", mode });
    live.send({ type: "threshold", threshold: 0.38 }); // Sensitive threshold for conversational fluid signing
  }, [mode, live.status]); // eslint-disable-line

  // Signer side: when the signer pauses for ~3 s after signing, auto-post their sentence.
  const sentence = live.result?.sentence ?? "";
  const transcript = live.result?.transcript ?? [];
  const nSigns = transcript.length;

  const commitSignerSentence = () => {
    if (!sentence && !transcript.length) return;
    const finalSentence = sentence || transcript.map((t) => t.label).join(" ");
    setMsgs((m) => [...m, { who: "signer", text: finalSentence }]);
    speak(finalSentence);
    live.send({ type: "reset" });
  };

  useEffect(() => {
    if (!nSigns) return;
    const id = setTimeout(() => {
      commitSignerSentence();
    }, 3500);
    return () => clearTimeout(id);
  }, [nSigns, sentence]); // eslint-disable-line

  const reply = async (t: string) => {
    if (!t.trim()) return;
    const r = await api.textToSign(t);
    const m: Msg = { who: "speaker", text: t, items: r.items };
    setMsgs((x) => [...x, m]);
    const known = r.items.filter((i) => i.known);
    if (known.length) setPlaying({ items: known, k: 0 });
    setText("");
  };

  const listen = () => {
    if (!SpeechRec) return;
    const rec = new SpeechRec();
    rec.lang = "en-IN";
    rec.interimResults = false;
    rec.onresult = (e: any) => reply(e.results[0][0].transcript);
    rec.onend = () => setListening(false);
    recRef.current = rec;
    setListening(true);
    rec.start();
  };

  const cur = playing?.items[playing.k];
  return (
    <div className="mx-auto max-w-7xl">
      <PageHeader
        title="Converse"
        subtitle="A two-way bridge: the signer's signs become text and speech; the hearing person's words are shown back as signs."
        right={
          <div className="flex items-center gap-2">
            <div className="flex rounded-xl border border-line bg-white p-1 text-xs" role="tablist" aria-label="Conversation mode">
              {(["sign", "continuous"] as const).map((m) => (
                <button
                  key={m}
                  role="tab"
                  aria-selected={mode === m}
                  onClick={() => setMode(m)}
                  className={`rounded-lg px-2.5 py-1 ${mode === m ? "bg-brand text-white" : "text-ink-2 hover:bg-surface"}`}
                >
                  {m === "sign" ? "Sign-by-sign" : "Continuous stream"}
                </button>
              ))}
            </div>
            {live.status === "live" ? (
              <button className="btn-ghost !py-1 !text-xs" onClick={live.stop}>
                <Square size={13} /> Stop camera
              </button>
            ) : (
              <button className="btn-primary !py-1 !text-xs" onClick={() => live.start(mode)}>
                <Play size={13} /> Start camera
              </button>
            )}
          </div>
        }
      />

      {live.error && (
        <div className="mb-4 flex items-center gap-2 rounded-xl border border-bad/30 bg-bad/5 px-4 py-3 text-sm text-bad">
          <AlertTriangle size={16} /> {live.error}
        </div>
      )}
      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Signer (Webcam Input)">
          <CameraStage videoRef={live.videoRef} result={live.result} status={live.status} engine={live.engine} mirror={true} />
          {live.result?.quality && live.result.quality.tips.length > 0 && (
            <div className="mt-2 rounded-lg bg-warn/10 px-3 py-1.5 text-xs text-ink-2">
              {live.result.quality.tips.join(" · ")}
            </div>
          )}

          <div className="mt-3 flex flex-col gap-2 rounded-xl bg-surface p-3 text-sm">
            <div className="flex items-center justify-between text-xs text-muted">
              <span>Recognised signs in progress:</span>
              {transcript.length > 0 && (
                <button
                  onClick={() => live.send({ type: "reset" })}
                  className="hover:text-ink flex items-center gap-1"
                >
                  <RotateCcw size={11} /> Clear
                </button>
              )}
            </div>

            <div className="min-h-9 flex flex-wrap items-center gap-2">
              {transcript.length ? (
                transcript.map((t, idx) => (
                  <span
                    key={idx}
                    className="chip bg-brand/15 text-brand font-semibold capitalize"
                    title={`Confidence ${(t.confidence * 100).toFixed(0)}%`}
                  >
                    {t.label}
                  </span>
                ))
              ) : (
                <span className="text-xs text-ink-2 italic">
                  Sign in front of camera. Recognised signs appear here automatically.
                </span>
              )}
            </div>

            {transcript.length > 0 && (
              <div className="mt-1 flex items-center justify-between border-t border-line/60 pt-2">
                <span className="font-medium text-ink">{sentence || transcript.map((t) => t.label).join(" ")}</span>
                <button
                  onClick={commitSignerSentence}
                  className="btn-primary !py-1 !px-3 !text-xs flex items-center gap-1"
                >
                  <span>Send now</span>
                  <ArrowRight size={13} />
                </button>
              </div>
            )}
          </div>
        </Card>

        <Card title="Hearing Person (Sign Avatar Output)">
          <div className="grid place-items-center rounded-xl bg-[#f8f9fa] p-3">
            {cur?.frames ? (
              <SkeletonPlayer
                key={`${playing!.k}-${cur.word}`}
                frames={cur.frames}
                label={cur.display}
                size={380}
                loop={false}
                onDone={() => setTimeout(() => setPlaying((p) => (p && p.k + 1 < p.items.length ? { ...p, k: p.k + 1 } : null)), 300)}
              />
            ) : (
              <div className="grid h-[285px] place-items-center text-sm text-ink-2">Type or speak something to see it demonstrated by the avatar.</div>
            )}
          </div>
          <div className="mt-3 flex gap-2">
            <input
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && reply(text)}
              placeholder="e.g. Good morning, how are you?"
              className="flex-1 rounded-xl border border-line px-3 py-2 text-sm outline-none focus:border-brand"
              aria-label="Message to sign"
            />
            {SpeechRec && (
              <button
                className={`btn-ghost ${listening ? "!border-accent !text-accent" : ""}`}
                onClick={listen}
                aria-label="Speak instead of typing"
              >
                <Mic size={16} />
              </button>
            )}
            <button className="btn-primary" onClick={() => reply(text)} aria-label="Send message to sign">
              <Send size={16} />
            </button>
          </div>
        </Card>
      </div>

      <Card title="Conversation History" className="mt-5">
        {msgs.length ? (
          <ul className="space-y-3">
            {msgs.map((m, i) => (
              <li key={i} className={`flex ${m.who === "signer" ? "justify-start" : "justify-end"}`}>
                <div className={`max-w-[75%] rounded-2xl px-4 py-2.5 text-sm ${m.who === "signer" ? "bg-brand/10 border border-brand/20" : "bg-accent/10 border border-accent/20"}`}>
                  <div className="mb-0.5 text-[11px] font-semibold uppercase tracking-wide text-ink-2">
                    {m.who === "signer" ? "Signer (ISL)" : "Hearing Person"}
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="font-medium text-ink">{m.text}</span>
                    {m.who === "signer" && (
                      <button onClick={() => speak(m.text)} aria-label="Play aloud" className="text-brand hover:opacity-80">
                        <Volume2 size={15} />
                      </button>
                    )}
                  </div>
                  {m.items && (
                    <div className="mt-1.5 flex flex-wrap gap-1">
                      {m.items.map((it, k) => (
                        <span
                          key={k}
                          className={`rounded px-1.5 text-[11px] ${it.known ? "bg-white text-ink border border-line/60" : "bg-white/50 text-muted line-through"}`}
                          title={it.known ? "Demonstrated by avatar" : "Not in the 262-word vocabulary"}
                        >
                          {it.word}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </li>
            ))}
          </ul>
        ) : (
          <Empty>The two-way conversation history appears here.</Empty>
        )}
      </Card>
    </div>
  );
}
