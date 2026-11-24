import { useEffect, useMemo, useState } from "react";
import { Search } from "lucide-react";
import { api, type Frame } from "../lib/api";
import { Card, PageHeader, SkeletonPlayer, Empty } from "../components/ui";

export default function DictionaryPage() {
  const [cats, setCats] = useState<{ name: string; signs: { index: number; label: string }[] }[]>([]);
  const [q, setQ] = useState("");
  const [sel, setSel] = useState<{ label: string; category: string; frames: Frame[] } | null>(null);
  useEffect(() => { api.dataset().then((d) => setCats(d.categories)).catch(() => {}); }, []);
  const filtered = useMemo(() => cats.map((c) => ({ ...c, signs: c.signs.filter((s) => s.label.includes(q.toLowerCase())) })).filter((c) => c.signs.length), [cats, q]);

  return (
    <div className="mx-auto max-w-7xl">
      <PageHeader title="Sign dictionary" subtitle="All 262 signs the model knows, grouped by category. Click a sign to watch an avatar perform it, driven by the body and hand movement of a typical training recording." />
      <div className="grid gap-5 lg:grid-cols-[1fr_420px]">
        <div className="space-y-4">
          <div className="flex items-center gap-2 rounded-xl border border-line bg-white px-3 py-2">
            <Search size={16} className="text-muted" />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search signs" className="w-full text-sm outline-none" aria-label="Search signs" />
          </div>
          {filtered.map((c) => (
            <Card key={c.name} title={`${c.name.replace(/_/g, " ")} · ${c.signs.length}`}>
              <div className="flex flex-wrap gap-1.5">
                {c.signs.map((s) => (
                  <button key={s.index} onClick={() => api.exemplar(s.index).then(setSel)}
                    className={`rounded-lg border px-2.5 py-1 text-sm capitalize ${sel?.label === s.label ? "border-brand bg-brand text-white" : "border-line hover:bg-surface"}`}>
                    {s.label}
                  </button>
                ))}
              </div>
            </Card>
          ))}
        </div>
        <div className="lg:sticky lg:top-0 lg:self-start">
          <Card title="Preview">
            {sel ? (
              <div className="grid place-items-center gap-2">
                <SkeletonPlayer frames={sel.frames} label={sel.label} size={380} />
                <p className="text-xs text-ink-2">Finger outlines: blue = hand labelled left, orange = right (MediaPipe convention).</p>
              </div>
            ) : <Empty>Select a sign.</Empty>}
          </Card>
        </div>
      </div>
    </div>
  );
}
