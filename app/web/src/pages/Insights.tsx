import { useEffect, useState } from "react";
import { api, pct } from "../lib/api";
import { BarChart, Card, PageHeader, Stat, Empty } from "../components/ui";

const n = (x: any) => (x == null || x === "" ? NaN : Number(x));
const LEGACY: Record<string, string> = { Hierarchical_MLP: "MLP", TCN_Kinematic: "CNN", Standard_LSTM: "LSTM",
  LSTM_Attention: "LSTM_Attention", BiLSTM_Attention: "BiLSTM_Attention", CNN_BiLSTM: "CNN_BiLSTM_Attention" };

export default function InsightsPage() {
  const [r, setR] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.results().then(setR).catch((e) => setErr(String(e))); }, []);
  if (err) return <Empty>Could not load results: {err}</Empty>;
  if (!r) return <div className="text-sm text-ink-2">Loading results…</div>;

  const models: any[] = r.phase1.models ?? [];
  const ens = r.phase1.test_metrics?.greedy_ensemble;
  const legacy = r.phase1.legacy?.individual_models_test_results ?? {};
  const fs = r.phase2.fewshot_openset?.summary;
  const se = r.phase2.stream_eval;
  const ns = r.phase2.newsigner_eval;
  const v3: any[] = r.phase1_v3?.models ?? [];
  const ens3 = r.phase1_v3?.test_metrics?.greedy_ensemble;
  const live3 = r.feature_set === "v3" && v3.length > 0;

  return (
    <div className="mx-auto max-w-7xl space-y-5">
      <PageHeader title="Insights" subtitle="Evaluation results behind the system. All Phase 1 numbers are on the locked 816-video INCLUDE test split; Phase 2 adds continuous streams, unseen-sign rejection, few-shot learning and new signers from openly licensed web videos." />

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Best single model" value={pct(n((live3 ? v3 : models).find((m) => m.model === "CNN")?.test_accuracy_mean))} hint={`CNN, mean of 3 seeds${live3 ? " · v3 hands + body" : ""}`} />
        <Stat label="Validation-chosen ensemble (live)" value={pct((live3 ? ens3 : ens)?.test?.accuracy)} hint={(live3 ? ens3 : ens)?.members?.join(" + ")} />
        <Stat label="Live bundle calibration error" value={r.bundle ? `${(r.bundle.test_ece_after * 100).toFixed(1)}%` : "–"} hint={r.bundle ? `was ${(r.bundle.test_ece_before * 100).toFixed(1)}% before temperature scaling` : ""} />
        <Stat label="3-shot new-sign accuracy" value={fs ? pct(fs.fewshot_3shot_50way.mean) : "–"} hint="50 never-seen signs, no retraining" />
      </div>

      <Card title="Phase 1 · test accuracy by architecture (mean ± std, 3 seeds)">
        {models.length ? (
          <BarChart yLabel="Test accuracy (%)"
            data={[...models.map((m) => ({ label: m.model, value: n(m.test_accuracy_mean) * 100, err: n(m.test_accuracy_std) * 100,
              note: `macro-F1 ${n(m.test_f1_macro_mean).toFixed(3)} · ${n(m.latency_ms_cpu_b1).toFixed(1)} ms CPU` })),
              ...(ens ? [{ label: "Ensemble", value: ens.test.accuracy * 100, highlight: true, note: ens.members.join(" + ") }] : [])]} />
        ) : <Empty>Run scripts/evaluate_v2.py to populate.</Empty>}
      </Card>

      {v3.length > 0 && (
        <Card title="Hands only (v2) vs hands + body (v3, live model): test accuracy, mean of 3 seeds">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-ink-2"><tr><th className="py-1">Architecture</th><th className="text-right">v2 hands only</th><th className="text-right">v3 hands + body</th><th className="text-right">Δ</th></tr></thead>
            <tbody className="tabular">
              {v3.map((m) => {
                const before = n(models.find((x) => x.model === m.model)?.test_accuracy_mean), after = n(m.test_accuracy_mean);
                return <tr key={m.model} className="border-t border-line"><td className="py-1.5">{m.model.replace(/_/g, " ")}</td><td className="text-right">{pct(before)}</td><td className="text-right font-medium">{pct(after)}</td><td className="text-right text-good">+{((after - before) * 100).toFixed(1)}</td></tr>;
              })}
              {ens && ens3 && <tr className="border-t border-line font-medium"><td className="py-1.5">Ensemble</td><td className="text-right">{pct(ens.test.accuracy)}</td><td className="text-right">{pct(ens3.test.accuracy)}</td><td className="text-right text-good">+{((ens3.test.accuracy - ens.test.accuracy) * 100).toFixed(1)}</td></tr>}
            </tbody>
          </table>
          <p className="mt-3 text-xs text-ink-2">v3 measures the hands relative to the shoulders (MediaPipe body pose), so recognition no longer depends on camera distance or framing.</p>
        </Card>
      )}

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Before vs after the Phase 1 corrections">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-ink-2"><tr><th className="py-1">Architecture</th><th className="text-right">Legacy (reported)</th><th className="text-right">Corrected</th><th className="text-right">Δ</th></tr></thead>
            <tbody className="tabular">
              {Object.entries(LEGACY).map(([lk, vk]) => {
                const v = models.find((m) => m.model === vk);
                const before = legacy[lk]?.test_accuracy, after = n(v?.test_accuracy_mean);
                return <tr key={lk} className="border-t border-line"><td className="py-1.5">{vk.replace(/_/g, " ")}</td><td className="text-right">{pct(before)}</td><td className="text-right font-medium">{pct(after)}</td><td className="text-right text-good">+{((after - before) * 100).toFixed(1)}</td></tr>;
              })}
            </tbody>
          </table>
        </Card>
        <Card title="Unseen-sign rejection (held-out classes)">
          {fs ? (
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-ink-2"><tr><th className="py-1">Score</th><th className="text-right">AUROC</th><th className="text-right">Unknown rejected</th><th className="text-right">Known accepted</th></tr></thead>
              <tbody className="tabular">
                {[["msp", "Max probability"], ["msp_temperature", "Calibrated max prob."], ["energy", "Energy"]].map(([k, name]) => (
                  <tr key={k} className="border-t border-line"><td className="py-1.5">{name}</td>
                    <td className="text-right">{fs[`openset_${k}_auroc`].mean.toFixed(3)}</td>
                    <td className="text-right">{pct(fs[`openset_${k}_ood_rejected_at_val_threshold`].mean)}</td>
                    <td className="text-right">{pct(fs[`openset_${k}_id_accepted_at_val_threshold`].mean)}</td></tr>
                ))}
              </tbody>
            </table>
          ) : <Empty>Run scripts/phase2_fewshot_openset.py.</Empty>}
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Few-shot: teaching never-seen signs (50-way)">
          {fs ? <BarChart yLabel="Accuracy (%)" height={200}
            data={[1, 3, 5].map((k) => ({ label: `${k}-shot`, value: fs[`fewshot_${k}shot_50way`].mean * 100, err: fs[`fewshot_${k}shot_50way`].std * 100 }))} />
            : <Empty>Run scripts/phase2_fewshot_openset.py.</Empty>}
        </Card>
        <Card title="Continuous streams (test clips)">
          {se ? (
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-ink-2"><tr><th className="py-1">Setting</th><th className="text-right">Sign error rate ↓</th><th className="text-right">Precision</th><th className="text-right">Recall</th></tr></thead>
              <tbody className="tabular">
                {Object.entries(se.test ?? {}).map(([k, v]: any) => (
                  <tr key={k} className="border-t border-line"><td className="py-1.5">{k.replace(/_/g, " ")}</td><td className="text-right">{pct(v.ser)}</td><td className="text-right">{pct(v.precision)}</td><td className="text-right">{pct(v.recall)}</td></tr>
                ))}
              </tbody>
            </table>
          ) : <Empty>Run scripts/phase2_stream_eval.py.</Empty>}
        </Card>
      </div>

      <Card title="New signers from openly licensed web videos (CC BY 4.0)">
        {ns ? (
          <>
          <p className="mb-4 text-sm text-ink-2">
            Honest finding: signs from people the model has never seen are recognised poorly, even with body-relative features (v3):
            the INCLUDE signers come from one school, and ISL varies between signers and regions. v3 is much better at saying
            “Not sure” for words it does not know. Teaching signs with a few examples adapts well. Causes and solutions:
            docs/KNOWN_ISSUES_AND_SOLUTIONS.md.
          </p>
          <div className="grid gap-4 md:grid-cols-3">
            {Object.entries(ns.summary ?? {}).map(([k, v]: any) => (
              <div key={k} className="rounded-xl bg-surface p-4"><div className="label">{k.replace(/_/g, " ")}</div><div className="mt-1 text-2xl font-semibold tabular">{typeof v === "number" ? (k.includes("auroc") ? v.toFixed(3) : v <= 1 ? pct(v) : v.toFixed(2)) : String(v)}</div></div>
            ))}
          </div>
          </>
        ) : <Empty>Run scripts/phase2_newsigner_eval.py.</Empty>}
      </Card>

      <Card title="Accuracy by category (Phase 1 ensemble)">
        {r.phase1.categories ? <BarChart yLabel="Accuracy (%)" height={220}
          data={r.phase1.categories.map((c: any) => ({ label: c.category, value: n(c.accuracy) * 100, note: `${c.test_videos} test videos` }))} /> : <Empty>No data.</Empty>}
      </Card>
    </div>
  );
}
