import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { Explanation, Frame, TopK } from "../lib/api";
import { clipBox, drawAvatar, SOURCE_ASPECT, withAspect } from "../lib/skeleton";

export function PageHeader({ title, subtitle, right }: { title: string; subtitle?: string; right?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        {subtitle && <p className="mt-1 max-w-3xl text-sm text-ink-2">{subtitle}</p>}
      </div>
      {right}
    </div>
  );
}

export function Card({ title, children, className = "", right }: { title?: string; children: ReactNode; className?: string; right?: ReactNode }) {
  return (
    <section className={`card card-pad ${className}`}>
      {(title || right) && (
        <div className="mb-3 flex items-center justify-between gap-2">
          {title && <h2 className="label">{title}</h2>}
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="card card-pad">
      <div className="label">{label}</div>
      <div className="mt-2 text-3xl font-semibold tabular">{value}</div>
      {hint && <div className="mt-1 text-xs text-ink-2">{hint}</div>}
    </div>
  );
}

/** Horizontal top-k probability bars (single series -> one hue, labels in ink). */
export function TopKBars({ items, highlight }: { items: TopK[]; highlight?: number }) {
  return (
    <ul className="space-y-2">
      {items.map((t, i) => (
        <li key={t.index} className="text-sm">
          <div className="flex justify-between gap-2">
            <span className={i === 0 ? "font-semibold" : "text-ink-2"}>
              {t.label} <span className="text-xs text-muted">· {t.category}</span>
            </span>
            <span className="tabular text-ink-2">{(t.prob * 100).toFixed(1)}%</span>
          </div>
          <div className="mt-1 h-2 rounded-full bg-line/60">
            <div
              className="h-2 rounded-full"
              style={{ width: `${Math.max(2, t.prob * 100)}%`, background: t.index === highlight || i === 0 ? "#2a78d6" : "#86b6ef" }}
            />
          </div>
        </li>
      ))}
    </ul>
  );
}

/** Animated human avatar for exemplar signs (text-to-sign, dictionary): body + arms + hands. */
export function SkeletonPlayer({ frames: raw, fps = 16, size = 260, loop = true, onDone, label, aspect = SOURCE_ASPECT }: {
  frames: Frame[]; fps?: number; size?: number; loop?: boolean; onDone?: () => void; label?: string; aspect?: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [i, setI] = useState(0);
  const frames = useMemo(() => raw.map((f) => withAspect(f, aspect)), [raw, aspect]);
  const box = useMemo(() => clipBox(frames, 0.03, 1.6), [frames]);
  useEffect(() => setI(0), [frames]);
  useEffect(() => {
    if (!frames.length) return;
    const id = setInterval(() => {
      setI((k) => {
        if (k + 1 >= frames.length) {
          if (!loop) { clearInterval(id); onDone?.(); return k; }
          return 0;
        }
        return k + 1;
      });
    }, 1000 / fps);
    return () => clearInterval(id);
  }, [frames, fps, loop, onDone]);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (ctx && frames[i]) drawAvatar(ctx, frames[i], { box, handScale: 1.6 });
  }, [i, frames, box]);
  return (
    <div className="relative w-full overflow-hidden rounded-xl bg-[#f3f2ef]" style={{ maxWidth: size, aspectRatio: "4 / 3" }}>
      <canvas ref={ref} width={size * 2} height={size * 1.5} className="h-full w-full" aria-label={label ? `Avatar performing the sign ${label}` : "Sign avatar animation"} />
      {label && <div className="absolute left-2 top-2 rounded-md bg-white/90 px-2 py-0.5 text-xs font-semibold">{label}</div>}
      <div className="absolute bottom-1 left-2 text-[10px] text-muted">avatar from a real recording · hands shown 1.6× larger</div>
      <div className="absolute bottom-1 right-2 text-[10px] text-muted tabular">{i + 1}/{frames.length}</div>
    </div>
  );
}

/** Explanation: which frames and which fingers drove the decision (gradient x input). */
export function ExplainPanel({ ex }: { ex: Explanation }) {
  const groups = Object.entries(ex.joint_groups).sort((a, b) => b[1] - a[1]).slice(0, 6);
  const fi = ex.frame_importance;
  const W = 300, H = 56;
  const path = fi.map((v, k) => `${k === 0 ? "M" : "L"}${(k / (fi.length - 1)) * W},${H - v * (H - 6) - 3}`).join(" ");
  return (
    <div className="space-y-4">
      <div>
        <div className="mb-1 text-xs text-ink-2">Importance over time (48 sampled frames)</div>
        <svg viewBox={`0 0 ${W} ${H}`} className="h-14 w-full" role="img" aria-label="Frame importance curve">
          <path d={`${path} L${W},${H} L0,${H} Z`} fill="#cde2fb" />
          <path d={path} fill="none" stroke="#2a78d6" strokeWidth={2} />
        </svg>
      </div>
      <div>
        <div className="mb-1 text-xs text-ink-2">Most influential hand parts</div>
        <ul className="space-y-1.5">
          {groups.map(([k, v]) => (
            <li key={k} className="flex items-center gap-2 text-sm">
              <span className="w-28 capitalize text-ink-2">{k.replace("_", " ")}</span>
              <span className="h-2 flex-1 rounded-full bg-line/60">
                <span className="block h-2 rounded-full bg-accent" style={{ width: `${Math.max(3, v * 100 / groups[0][1])}%` }} />
              </span>
              <span className="w-12 text-right tabular text-xs text-ink-2">{(v * 100).toFixed(0)}%</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

/** Simple vertical bar chart (SVG) with error bars and hover tooltips. */
export function BarChart({ data, yLabel, max = 100, height = 240, colorKey }: {
  data: { label: string; value: number; err?: number; highlight?: boolean; note?: string }[];
  yLabel: string; max?: number; height?: number; colorKey?: (d: any) => string;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const W = Math.max(420, data.length * 70), H = height, pad = { l: 40, r: 10, t: 16, b: 56 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const bw = Math.min(42, (iw / data.length) * 0.6);
  const y = (v: number) => pad.t + ih - (v / max) * ih;
  return (
    <div className="relative overflow-x-auto">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ minWidth: W * 0.6 }} role="img" aria-label={yLabel}>
        {[0, 25, 50, 75, 100].filter((t) => t <= max).map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke="#e4e3df" />
            <text x={pad.l - 6} y={y(t) + 4} textAnchor="end" fontSize={10} fill="#8a8984">{t}</text>
          </g>
        ))}
        {data.map((d, i) => {
          const cx = pad.l + (iw / data.length) * (i + 0.5);
          const col = colorKey ? colorKey(d) : d.highlight ? "#eb6834" : "#2a78d6";
          return (
            <g key={d.label} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
              <rect x={cx - (iw / data.length) / 2} y={pad.t} width={iw / data.length} height={ih} fill="transparent" />
              <path d={`M${cx - bw / 2},${y(0)} L${cx - bw / 2},${y(d.value) + 4} Q${cx - bw / 2},${y(d.value)} ${cx - bw / 2 + 4},${y(d.value)} L${cx + bw / 2 - 4},${y(d.value)} Q${cx + bw / 2},${y(d.value)} ${cx + bw / 2},${y(d.value) + 4} L${cx + bw / 2},${y(0)} Z`}
                fill={col} opacity={hover === null || hover === i ? 1 : 0.55} />
              {d.err ? <line x1={cx} x2={cx} y1={y(d.value - d.err)} y2={y(d.value + d.err)} stroke="#52514e" strokeWidth={1.2} /> : null}
              <text x={cx} y={y(d.value + (d.err ?? 0)) - 5} textAnchor="middle" fontSize={10} fill="#0b0b0b">{d.value.toFixed(1)}</text>
              <text x={cx} y={H - pad.b + 14} textAnchor="middle" fontSize={10} fill="#52514e">
                {d.label.split("_").map((w, k) => <tspan key={k} x={cx} dy={k ? 11 : 0}>{w}</tspan>)}
              </text>
            </g>
          );
        })}
        <text x={12} y={pad.t + ih / 2} transform={`rotate(-90 12 ${pad.t + ih / 2})`} textAnchor="middle" fontSize={10} fill="#52514e">{yLabel}</text>
      </svg>
      {hover !== null && (
        <div className="pointer-events-none absolute right-2 top-0 rounded-lg border border-line bg-white px-3 py-2 text-xs shadow-sm">
          <div className="font-semibold">{data[hover].label.replace(/_/g, " ")}</div>
          <div className="tabular">{data[hover].value.toFixed(2)}{data[hover].err ? ` ± ${data[hover].err!.toFixed(2)}` : ""}</div>
          {data[hover].note && <div className="text-ink-2">{data[hover].note}</div>}
        </div>
      )}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-xl border border-dashed border-line p-6 text-center text-sm text-ink-2">{children}</div>;
}
