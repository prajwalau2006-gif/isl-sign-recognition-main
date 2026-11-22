"""
Build the Phase 1 before/after comparison tables and figures.

Inputs : reports/v2/<experiment>/model_summary.csv + test_metrics.json  (from evaluate_v2.py)
         reports/evaluation/mandated_models_test_metrics.json           (original pipeline)
         reports/audit/phase1_integrity_audit.json                      (audit_phase1_integrity.py)
Outputs: reports/v2/PHASE1_RESULTS.md, reports/v2/plots/*.png

    python scripts/build_phase1_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import paths

ROOT = paths.PROJECT_ROOT
V2 = ROOT / "reports" / "v2"
PLOTS = paths.reports_dir("v2", "plots")

# Reference palette (dataviz skill, light mode)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

LEGACY_TO_V2 = {"Hierarchical_MLP": "MLP", "TCN_Kinematic": "CNN", "Standard_LSTM": "LSTM",
                "LSTM_Attention": "LSTM_Attention", "BiLSTM_Attention": "BiLSTM_Attention",
                "CNN_BiLSTM": "CNN_BiLSTM_Attention"}
ABLATIONS = [("ablation_A0_legacy", "A0  Original pipeline (legacy 374-D, no aug, 40 ep)"),
             ("ablation_A1_features", "A1  + corrected v2 features"),
             ("ablation_A2_features_aug", "A2  + training augmentation"),
             ("v2_main", "A3  + longer schedule & F1 selection (final)")]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_summary(exp):
    p = V2 / exp / "model_summary.csv"
    return pd.read_csv(p) if p.exists() else None


def main():
    s = load_summary("v2_main")
    tm = json.loads((V2 / "v2_main" / "test_metrics.json").read_text())
    legacy = json.loads((ROOT / "reports" / "evaluation" / "mandated_models_test_metrics.json").read_text())
    audit = json.loads((ROOT / "reports" / "audit" / "phase1_integrity_audit.json").read_text())
    leg_rows = pd.DataFrame(audit["legacy_checkpoint_reproduction"])
    leg_mean = leg_rows.groupby("model")["test_acc_recomputed"].agg(["mean", "std"])

    md = ["# Phase 1 results — corrected (v2) pipeline", "",
          "All numbers are on the **locked 816-video test split**, which was only read after models, seeds "
          "and ensemble members were chosen on validation data. v2 values are mean ± std over 3 seeds "
          "(42, 123, 2026).", ""]

    # ---- Table 1: full v2 comparison
    md += ["## 1. Model comparison (v2, 9 architectures)", ""]
    md += [(V2 / "v2_main" / "comparison_table.md").read_text(encoding="utf-8"), ""]
    g = tm["greedy_ensemble"]
    md += [f"Ensemble members were picked by greedy forward selection on **validation** macro-F1 "
           f"(equal weights): {', '.join(g['members'])}.", ""]

    # ---- Table 2: legacy vs v2
    md += ["## 2. Before vs after (matched architectures)", "",
           "| Architecture (legacy name → v2 name) | Legacy test acc % (reported, best seed) | Legacy mean of 2 seeds % | v2 test acc % (mean ± std) | Δ mean (pp) | Legacy macro-F1 | v2 macro-F1 (mean) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    rows2 = []
    for lname, vname in LEGACY_TO_V2.items():
        r = s[s.model == vname].iloc[0]
        lr = legacy["individual_models_test_results"][lname]
        lm = leg_mean.loc[lname, "mean"]
        rows2.append((vname, lm, r["test_accuracy_mean"], r["test_accuracy_std"]))
        md.append(f"| {lname} → {vname} | {lr['test_accuracy']*100:.2f} | {lm*100:.2f} | "
                  f"{r['test_accuracy_mean']*100:.2f} ± {r['test_accuracy_std']*100:.2f} | "
                  f"{(r['test_accuracy_mean']-lm)*100:+.2f} | {lr['f1_macro']:.4f} | {r['test_f1_macro_mean']:.4f} |")
    le = legacy["heterogeneous_ensemble"]
    md.append(f"| Ensemble (legacy: fixed 0.4/0.3/0.3 weights → v2: validation-selected) | {le['test_accuracy']*100:.2f} | – | "
              f"{g['test']['accuracy']*100:.2f} | {(g['test']['accuracy']-le['test_accuracy'])*100:+.2f} | "
              f"{le['f1_macro']:.4f} | {g['test']['f1_macro']:.4f} |")
    md += ["", "Legacy CNN_BiLSTM already contained attention pooling, so it is matched with v2 CNN_BiLSTM_Attention; "
           "legacy TCN (a dilated temporal CNN) is matched with v2 CNN.", ""]

    # ---- Table 3: ablation
    abl = []
    for exp, label in ABLATIONS:
        ss = load_summary(exp)
        if ss is None:
            continue
        for mname in ["BiLSTM_Attention", "CNN_BiLSTM_Attention"]:
            r = ss[ss.model == mname]
            if len(r):
                r = r.iloc[0]
                abl.append({"step": label, "model": mname, "acc": r["test_accuracy_mean"], "acc_sd": r["test_accuracy_std"],
                            "f1": r["test_f1_macro_mean"], "f1_sd": r["test_f1_macro_std"], "val_f1": r["val_f1_mean"]})
    abl = pd.DataFrame(abl)
    if len(abl):
        md += ["## 3. Ablation — what each correction contributes", "",
               "Same architectures, same seeds, same split; one change added per row.", "",
               "| Step | Model | Test acc % | Test macro-F1 | Val macro-F1 |", "|---|---|---:|---:|---:|"]
        for _, r in abl.iterrows():
            md.append(f"| {r.step} | {r.model} | {r.acc*100:.2f} ± {r.acc_sd*100:.2f} | {r.f1:.4f} ± {r.f1_sd:.4f} | {r.val_f1:.4f} |")
        md.append("")

    # ---- error analysis pointers
    cat = pd.read_csv(V2 / "v2_main" / "ensemble_category_accuracy.csv")
    conf = pd.read_csv(V2 / "v2_main" / "ensemble_top_confusions.csv").head(10)
    md += ["## 4. Error analysis (final ensemble)", "", "Accuracy by semantic category (lowest first):", "",
           "| Category | Accuracy % | Test videos |", "|---|---:|---:|"]
    md += [f"| {r.category} | {r.accuracy*100:.1f} | {int(r.test_videos)} |" for r in cat.itertuples()]
    md += ["", "Most frequent confusions:", "", "| True sign | Predicted as | Count |", "|---|---|---:|"]
    md += [f"| {r.true} | {r.pred} | {r.count} |" for r in conf.itertuples()]
    (V2 / "PHASE1_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---------------- figures
    # Fig 1: v2 model comparison (single series, error bars = seed std)
    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor=SURFACE)
    style(ax)
    names = list(s.model) + ["Ensemble"]
    vals = list(s.test_accuracy_mean * 100) + [g["test"]["accuracy"] * 100]
    errs = list(s.test_accuracy_std * 100) + [0]
    x = np.arange(len(names))
    ax.bar(x, vals, width=0.6, color=[BLUE] * len(s) + [ORANGE], yerr=errs,
           error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    for xi, v, e in zip(x, vals, errs):
        ax.text(xi, v + e + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, [n.replace("_", "\n") for n in names])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Test accuracy (%)", color=INK2)
    ax.set_title("Phase 1 v2 — test accuracy by architecture (mean ± std over 3 seeds)", color=INK, fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(PLOTS / "v2_model_comparison.png", dpi=160); plt.close(fig)

    # Fig 2: legacy vs v2 grouped bars
    fig, ax = plt.subplots(figsize=(9, 4.4), facecolor=SURFACE)
    style(ax)
    x = np.arange(len(rows2)); w = 0.36
    ax.bar(x - w / 2 - 0.01, [r[1] * 100 for r in rows2], w, color=BLUE, label="Legacy pipeline (mean of 2 seeds)")
    ax.bar(x + w / 2 + 0.01, [r[2] * 100 for r in rows2], w, color=ORANGE, label="Corrected v2 (mean of 3 seeds)",
           yerr=[r[3] * 100 for r in rows2], error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    ax.set_xticks(x, [r[0].replace("_", "\n") for r in rows2])
    ax.set_ylim(0, 105); ax.set_ylabel("Test accuracy (%)", color=INK2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("Before vs after the Phase 1 corrections (matched architectures)", color=INK, fontsize=11, loc="left", pad=28)
    fig.tight_layout(); fig.savefig(PLOTS / "legacy_vs_v2.png", dpi=160); plt.close(fig)

    # Fig 3: ablation (one panel per architecture)
    if len(abl):
        mods = list(abl.model.unique())
        fig, axes = plt.subplots(1, len(mods), figsize=(5.2 * len(mods), 4.2), facecolor=SURFACE, sharey=True)
        axes = np.atleast_1d(axes)
        for ax, mname in zip(axes, mods):
            style(ax)
            d = abl[abl.model == mname]
            xs = np.arange(len(d))
            ax.bar(xs, d.acc * 100, 0.6, color=BLUE, yerr=d.acc_sd * 100,
                   error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
            for xi, v, e in zip(xs, d.acc * 100, d.acc_sd * 100):
                ax.text(xi, v + e + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
            ax.set_xticks(xs, [t.split()[0] for t in d.step])
            ax.set_title(mname, color=INK, fontsize=10, loc="left")
            ax.set_ylim(0, 105)
        axes[0].set_ylabel("Test accuracy (%)", color=INK2)
        fig.suptitle("Ablation: A0 original → A1 +features → A2 +augmentation → A3 +schedule", color=INK, fontsize=11, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(PLOTS / "ablation.png", dpi=160); plt.close(fig)

    # Fig 4: validation curves (small multiples, seed 42)
    runs = V2 / "v2_main" / "runs"
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), facecolor=SURFACE, sharex=True, sharey=True)
    for ax, mname in zip(axes.flat, s.model):
        style(ax)
        rj = runs / f"{mname}_s42.json"
        if rj.exists():
            h = pd.DataFrame(json.loads(rj.read_text())["history"])
            ax.plot(h.epoch, h.train_acc * 100, color=BLUE, lw=1.6, label="train (augmented)")
            ax.plot(h.epoch, h.val_acc * 100, color=ORANGE, lw=1.6, label="validation")
        ax.set_title(mname, fontsize=9, color=INK, loc="left")
        ax.set_ylim(0, 100)
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.supxlabel("Epoch", color=INK2); fig.supylabel("Accuracy (%)", color=INK2)
    fig.suptitle("Training vs validation accuracy (seed 42)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(PLOTS / "v2_training_curves.png", dpi=150); plt.close(fig)
    print("written:", V2 / "PHASE1_RESULTS.md", "and", PLOTS)


if __name__ == "__main__":
    main()
