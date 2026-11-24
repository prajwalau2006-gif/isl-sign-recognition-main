import { useEffect, useRef, useState } from "react";
import { Mic, Send, Volume2, Play, Square } from "lucide-react";
import { api, speak, type Frame } from "../lib/api";
import { useLiveSession } from "../lib/useLiveSession";
import { CameraStage } from "../components/CameraStage";
import { Card, PageHeader, SkeletonPlayer, Empty } from "../components/ui";

type Msg = { who: "signer" | "speaker"; text: string; items?: { word: string; known: boolean; display?: string; frames?: Frame[] }[] };

/** Two-way conversation: signs -> text/speech, and text/speech -> sign skeleton animation. */
export default function ConversePage() {
  const live = useLiveSession();
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [text, setText] = useState("");
  const [playing, setPlaying] = useState<{ items: NonNullable<Msg["items"]>; k: number } | null>(null);
  const [listening, setListening] = useState(false);
  const recRef = useRef<any>(null);
  const SpeechRec = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

  // Signer side: when the signer pauses for ~3 s after signing, post their sentence.
  const sentence = live.result?.sentence ?? "";
  const nSigns = live.result?.transcript.length ?? 0;
  useEffect(() => {
    if (!nSigns) return;
    const id = setTimeout(() => {
      if (!sentence) return;
      setMsgs((m) => [...m, { who: "signer", text: sentence }]);
      speak(sentence);
      live.send({ type: "reset" });
    }, 3000);
    return () => clearTimeout(id);
  }, [nSigns]); // eslint-disable-line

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
      <PageHeader title="Converse" subtitle="A two-way bridge: the signer's signs become text and speech; the hearing person's words are shown back as signs." />
      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Signer" right={live.status === "live"
          ? <button className="btn-ghost !py-1" onClick={live.stop}><Square size={14} /> Stop</button>
          : <button className="btn-primary !py-1" onClick={() => live.start("sign")}><Play size={14} /> Start camera</button>}>
          <CameraStage videoRef={live.videoRef} result={live.result} status={live.status} engine={live.engine} />
          <div className="mt-3 min-h-10 rounded-xl bg-surface px-4 py-2 text-sm">
            {live.result?.transcript.length ? live.result.transcript.map((t) => t.label.toUpperCase()).join("  ·  ") : <span className="text-ink-2">Signs in progress appear here; pause for 3 s to send.</span>}
          </div>
        </Card>

        <Card title="Hearing person">
          <div className="grid place-items-center rounded-xl bg-[#f3f2ef] p-3">
            {cur?.frames ? (
              <SkeletonPlayer key={`${playing!.k}-${cur.word}`} frames={cur.frames} label={cur.display} size={380} loop={false}
                onDone={() => setTimeout(() => setPlaying((p) => (p && p.k + 1 < p.items.length ? { ...p, k: p.k + 1 } : null)), 300)} />
            ) : (
              <div className="grid h-[285px] place-items-center text-sm text-ink-2">Type or say something to see it signed.</div>
            )}
          </div>
          <div className="mt-3 flex gap-2">
            <input value={text} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && reply(text)}
              placeholder="e.g. Good morning, how are you?" className="flex-1 rounded-xl border border-line px-3 py-2 text-sm outline-none focus:border-brand" aria-label="Message to sign" />
            {SpeechRec && <button className={`btn-ghost ${listening ? "!border-accent !text-accent" : ""}`} onClick={listen} aria-label="Speak instead of typing"><Mic size={16} /></button>}
            <button className="btn-primary" onClick={() => reply(text)}><Send size={16} /></button>
          </div>
        </Card>
      </div>

      <Card title="Conversation" className="mt-5">
        {msgs.length ? (
          <ul className="space-y-3">
            {msgs.map((m, i) => (
              <li key={i} className={`flex ${m.who === "signer" ? "justify-start" : "justify-end"}`}>
                <div className={`max-w-[75%] rounded-2xl px-4 py-2 text-sm ${m.who === "signer" ? "bg-brand/10" : "bg-accent/10"}`}>
                  <div className="mb-0.5 text-[11px] font-semibold uppercase tracking-wide text-ink-2">{m.who === "signer" ? "Signer" : "Hearing person"}</div>
                  <div className="flex items-center gap-2">{m.text}
                    {m.who === "signer" && <button onClick={() => speak(m.text)} aria-label="Play aloud"><Volume2 size={14} /></button>}
                  </div>
                  {m.items && (
                    <div className="mt-1 flex flex-wrap gap-1">
                      {m.items.map((it, k) => (
                        <span key={k} className={`rounded px-1.5 text-[11px] ${it.known ? "bg-white" : "bg-white/50 text-muted line-through"}`} title={it.known ? "shown as a sign" : "no sign in the 262-word vocabulary"}>{it.word}</span>
                      ))}
                    </div>
                  )}
                </div>
              </li>
            ))}
          </ul>
        ) : <Empty>The conversation history appears here.</Empty>}
      </Card>
    </div>
  );
}
