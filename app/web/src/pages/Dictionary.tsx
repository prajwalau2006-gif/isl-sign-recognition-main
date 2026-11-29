import { useEffect, useMemo, useState } from "react";
import { Search } from "lucide-react";
import { api, type Frame } from "../lib/api";
import { Card, PageHeader, SkeletonPlayer, Empty } from "../components/ui";

export default function DictionaryPage() {
  const [cats, setCats] = useState<{ name: string; signs: { index: number; label: string }[] }[]>([]);
  const [q, setQ] = useState("");
  const [sel, setSel] = useState<{ label: string; category: string; frames: Frame[] } | null>(null);
  useEffect(() => { api.dataset().then((d) => setCats(d.categories)).catch(() => {}); }, []);
  const filtered = useMemo(() => cats.map((c) => ({ ...c, signs: c.signs.filter((s) => s.label.toLowerCase().includes(q.toLowerCase())) })).filter((c) => c.signs.length), [cats, q]);

  return (
    <div className="mx-auto max-w-7xl">
      <PageHeader title="Sign dictionary" subtitle="Browse the full ISL vocabulary and your custom taught signs. Click any sign to watch the 3D avatar demonstrate proper hand posture, movement, and joint articulation." />
      <div className="grid gap-5 lg:grid-cols-[1fr_420px]">
        <div className="space-y-4">
          <div className="flex items-center gap-2 rounded-xl border border-line bg-white px-3 py-2">
            <Search size={16} className="text-muted" />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search signs" className="w-full text-sm outline-none" aria-label="Search signs" />
          </div>
          {filtered.map((c) => (
            <Card key={c.name} title={`${c.name.replace(/_/g, " ")} · ${c.signs.length}`} className={c.name === "Custom Signs (Taught)" ? "border-indigo-200 bg-indigo-50/20" : ""}>
              <div className="flex flex-wrap gap-1.5">
                {c.signs.map((s) => (
                  <button key={s.index} onClick={() => api.exemplar(s.index).then(setSel)}
                    className={`rounded-lg border px-2.5 py-1 text-sm capitalize ${sel?.label?.toLowerCase() === s.label.toLowerCase() ? "border-brand bg-brand text-white" : c.name === "Custom Signs (Taught)" ? "border-indigo-300 bg-white text-indigo-700 hover:bg-indigo-50" : "border-line bg-white hover:bg-surface"}`}>
                    {s.label}
                  </button>
                ))}
              </div>
            </Card>
          ))}
        </div>
        <div className="lg:sticky lg:top-0 lg:self-start">
          <Card title="Avatar Demonstration">
            {sel ? (
              <div className="flex flex-col items-center gap-3">
                <SkeletonPlayer frames={sel.frames} label={sel.label} size={400} showControls={true} />
                <div className="w-full rounded-xl bg-surface p-2.5 text-xs text-ink-2 space-y-1">
                  <p className="font-medium text-ink capitalize">Sign: {sel.label} ({sel.category})</p>
                  <p>• Realistic anatomical humanoid model with articulated finger joints and luminous posture mapping.</p>
                  <p>• Use the speed presets (0.5x – 1.5x) or scrub bar above to study signs at your own pace.</p>
                </div>
              </div>
            ) : <Empty>Select a sign from the vocabulary to watch the 3D avatar demonstrate it.</Empty>}
          </Card>
        </div>
      </div>
    </div>
  );
}
