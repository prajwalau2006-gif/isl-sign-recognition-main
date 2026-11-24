"""
Evaluate every v2 experiment on the locked test set and build the comparison
tables / plots.

Selection rules (all decided on VALIDATION data, declared before test is read):
  * per-model "selected seed"   = seed with the highest validation macro-F1
  * headline numbers            = mean +- std over all seeds (honest spread)
  * final single model          = model with the highest mean validation macro-F1
  * ensemble                    = greedy forward selection over the selected-seed
                                  models, equal-weight probability averaging,
                                  added only while VALIDATION macro-F1 improves
The test split is read exactly once per checkpoint, here.

Usage:
    python scripts/evaluate_v2.py                  # all experiments
    python scripts/evaluate_v2.py --experiments v2_main
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, f1_score, precision_score,
                             recall_score, top_k_accuracy_score)

from src import paths
from src.data.features_v2 import fill_short_gaps, make_feature_builder
from src.data.splits import class_list, encode_labels, load_manifest, load_raw_frames, load_raw_landmarks, load_split
from src.models.sequence_models import build_model

MODEL_ORDER = ["MLP", "CNN", "LSTM", "BiLSTM", "LSTM_Attention", "BiLSTM_Attention",
               "CNN_LSTM", "CNN_BiLSTM", "CNN_BiLSTM_Attention"]


def metrics(y, probs, num_classes):
    pred = probs.argmax(1)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "top5_accuracy": float(top_k_accuracy_score(y, probs, k=5, labels=np.arange(num_classes))),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }


def load_ckpt_model(path: Path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    fb = make_feature_builder(ck["feature_set"]).to(device)
    fb.load_state_dict(ck["feature_builder_state"])
    model = build_model(ck["model_name"], ck["input_dim"], ck["num_classes"], **ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval(); fb.eval()
    return ck, fb, model


@torch.no_grad()
def predict(fb, model, raw, idx, bs=256):
    out = []
    for i in range(0, len(idx), bs):
        out.append(torch.softmax(model(fb(raw[idx[i:i + bs]])), 1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def latency_ms(fb, model, raw_one, device, reps=50):
    """Single-sequence latency (batch=1), the setting that matters for live webcam use."""
    for _ in range(5):
        model(fb(raw_one))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        model(fb(raw_one))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def evaluate_experiment(exp: str, data: dict, device) -> pd.DataFrame | None:
    ck_dir = paths.PROJECT_ROOT / "checkpoints" / "v2" / exp
    if not ck_dir.exists():
        return None
    pred_dir = ck_dir / "preds"
    pred_dir.mkdir(exist_ok=True)
    rows = []
    raw_cache = {}
    for ck_path in sorted(ck_dir.glob("*.pth")):
        ck, fb, model = load_ckpt_model(ck_path, device)
        key = (ck["feature_set"], ck["fill_gaps"], ck["max_gap"])
        if key not in raw_cache:
            base = load_raw_frames(ck["feature_set"]) if ck["feature_set"] == "v3" else data["raw_np"]
            r = fill_short_gaps(base, ck["max_gap"]) if ck["fill_gaps"] else base
            raw_cache[key] = torch.from_numpy(r).to(device)
        raw = raw_cache[key]
        vp = predict(fb, model, raw, data["idx"]["val"])
        tp = predict(fb, model, raw, data["idx"]["test"])
        np.savez_compressed(pred_dir / f"{ck_path.stem}.npz", val=vp.astype(np.float16), test=tp.astype(np.float16))
        vm = metrics(data["y"][data["idx"]["val"]], vp, data["C"])
        tm = metrics(data["y"][data["idx"]["test"]], tp, data["C"])
        one = raw[data["idx"]["test"][:1]]
        lat_gpu = latency_ms(fb, model, one, device)
        cpu = torch.device("cpu")
        lat_cpu = latency_ms(fb.to(cpu), model.to(cpu), one.to(cpu), cpu, reps=20)
        run_json = paths.PROJECT_ROOT / "reports" / "v2" / exp / "runs" / f"{ck_path.stem}.json"
        rj = json.loads(run_json.read_text()) if run_json.exists() else {}
        rows.append({"experiment": exp, "model": ck["model_name"], "seed": ck["seed"],
                     "params": rj.get("params"), "best_epoch": ck["best_epoch"],
                     "epochs_run": rj.get("epochs_run"), "train_time_sec": rj.get("train_time_sec"),
                     "final_train_acc": rj.get("final_train_acc"),
                     **{f"val_{k}": v for k, v in vm.items()}, **{f"test_{k}": v for k, v in tm.items()},
                     "latency_ms_gpu_b1": lat_gpu, "latency_ms_cpu_b1": lat_cpu})
        print(f"  {exp:28s} {ck['model_name']:22s} s{ck['seed']:<5d} val f1 {vm['f1_macro']:.4f} | "
              f"test acc {tm['accuracy']*100:.2f}% f1 {tm['f1_macro']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(paths.reports_dir("v2", exp) / "per_run_metrics.csv", index=False)
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for m, g in df.groupby("model"):
        sel = g.sort_values("val_f1_macro", ascending=False).iloc[0]
        row = {"model": m, "seeds": len(g), "params": int(g["params"].iloc[0]) if g["params"].notna().all() else None,
               "mean_best_epoch": g["best_epoch"].mean(),
               "val_f1_mean": g["val_f1_macro"].mean(), "val_acc_mean": g["val_accuracy"].mean()}
        for k in ["accuracy", "top5_accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]:
            row[f"test_{k}_mean"] = g[f"test_{k}"].mean()
            row[f"test_{k}_std"] = g[f"test_{k}"].std(ddof=0)
        row.update({"selected_seed": int(sel["seed"]), "selected_test_accuracy": sel["test_accuracy"],
                    "selected_test_f1_macro": sel["test_f1_macro"],
                    "latency_ms_cpu_b1": g["latency_ms_cpu_b1"].mean(),
                    "latency_ms_gpu_b1": g["latency_ms_gpu_b1"].mean(),
                    "train_gap": (g["final_train_acc"] - g["test_accuracy"]).mean()
                    if g["final_train_acc"].notna().all() else None})
        out.append(row)
    s = pd.DataFrame(out)
    s["order"] = s["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return s.sort_values("order").drop(columns="order").reset_index(drop=True)


def ensemble(exp: str, df: pd.DataFrame, data: dict, max_members: int = 5) -> dict:
    pred_dir = paths.PROJECT_ROOT / "checkpoints" / "v2" / exp / "preds"
    yv, yt = data["y"][data["idx"]["val"]], data["y"][data["idx"]["test"]]
    cands = {}
    for m, g in df.groupby("model"):
        s = int(g.sort_values("val_f1_macro", ascending=False).iloc[0]["seed"])
        z = np.load(pred_dir / f"{m}_s{s}.npz")
        cands[f"{m}_s{s}"] = (z["val"].astype(np.float32), z["test"].astype(np.float32))
    chosen, best_f1 = [], -1.0
    while len(chosen) < max_members:
        trial = None
        for k in cands:
            if k in chosen:
                continue
            p = np.mean([cands[c][0] for c in chosen + [k]], axis=0)
            f = f1_score(yv, p.argmax(1), average="macro")
            if trial is None or f > trial[1]:
                trial = (k, f)
        if trial is None or trial[1] <= best_f1 + 1e-4:
            break
        chosen.append(trial[0]); best_f1 = trial[1]
    pv = np.mean([cands[c][0] for c in chosen], axis=0)
    pt = np.mean([cands[c][1] for c in chosen], axis=0)

    # Seed ensemble of the single best model (by mean val F1) - also pre-declared.
    s = summarise(df)
    best_model = s.sort_values("val_f1_mean", ascending=False).iloc[0]["model"]
    seed_files = sorted(pred_dir.glob(f"{best_model}_s*.npz"))
    sv = np.mean([np.load(f)["val"].astype(np.float32) for f in seed_files], 0)
    st = np.mean([np.load(f)["test"].astype(np.float32) for f in seed_files], 0)
    return {
        "greedy_ensemble": {"members": chosen, "val": metrics(yv, pv, data["C"]), "test": metrics(yt, pt, data["C"])},
        "best_model_seed_ensemble": {"model": best_model, "seeds": len(seed_files),
                                     "val": metrics(yv, sv, data["C"]), "test": metrics(yt, st, data["C"])},
        "_test_probs": pt, "_best_model": best_model,
    }


def fmt_pm(m, s, pct=True):
    return f"{m*100:.2f} ± {s*100:.2f}" if pct else f"{m:.4f} ± {s:.4f}"


def write_main_report(summary: pd.DataFrame, ens: dict, out: Path):
    lines = ["| Model | Params | Test Acc % (mean ± std over seeds) | Top-5 % | Macro P | Macro R | Macro F1 | Weighted F1 | Val F1 | CPU ms / seq |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r['model']} | {int(r['params']):,} | {fmt_pm(r['test_accuracy_mean'], r['test_accuracy_std'])} | "
                     f"{r['test_top5_accuracy_mean']*100:.2f} | {r['test_precision_macro_mean']:.4f} | "
                     f"{r['test_recall_macro_mean']:.4f} | {fmt_pm(r['test_f1_macro_mean'], r['test_f1_macro_std'], False)} | "
                     f"{r['test_f1_weighted_mean']:.4f} | {r['val_f1_mean']:.4f} | {r['latency_ms_cpu_b1']:.2f} |")
    g, se = ens["greedy_ensemble"], ens["best_model_seed_ensemble"]
    lines.append(f"| **Ensemble** ({' + '.join(g['members'])}) | – | **{g['test']['accuracy']*100:.2f}** | "
                 f"{g['test']['top5_accuracy']*100:.2f} | {g['test']['precision_macro']:.4f} | {g['test']['recall_macro']:.4f} | "
                 f"**{g['test']['f1_macro']:.4f}** | {g['test']['f1_weighted']:.4f} | {g['val']['f1_macro']:.4f} | – |")
    lines.append(f"| Seed ensemble of {se['model']} ({se['seeds']} seeds) | – | {se['test']['accuracy']*100:.2f} | "
                 f"{se['test']['top5_accuracy']*100:.2f} | {se['test']['precision_macro']:.4f} | {se['test']['recall_macro']:.4f} | "
                 f"{se['test']['f1_macro']:.4f} | {se['test']['f1_weighted']:.4f} | {se['val']['f1_macro']:.4f} | – |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)

    manifest = load_manifest()
    classes = class_list(manifest)
    y = encode_labels(manifest, classes)
    data = {"raw_np": load_raw_landmarks(), "y": y, "idx": load_split(manifest, y), "C": len(classes)}

    exps = a.experiments or sorted(p.name for p in (paths.PROJECT_ROOT / "checkpoints" / "v2").iterdir() if p.is_dir())
    results = {}
    for exp in exps:
        print(f"== {exp}")
        df = evaluate_experiment(exp, data, device)
        if df is None or df.empty:
            continue
        s = summarise(df)
        s.to_csv(paths.reports_dir("v2", exp) / "model_summary.csv", index=False)
        ens = ensemble(exp, df, data)
        rep = {k: v for k, v in ens.items() if not k.startswith("_")}
        rep["models"] = s.to_dict(orient="records")
        (paths.reports_dir("v2", exp) / "test_metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        write_main_report(s, ens, paths.reports_dir("v2", exp) / "comparison_table.md")
        results[exp] = (df, s, ens)
        if exp == "v2_main":
            # Per-class report + top confusions for the final ensemble (for error analysis docs).
            yt = y[data["idx"]["test"]]
            pt = ens["_test_probs"].argmax(1)
            rep_df = pd.DataFrame(classification_report(yt, pt, labels=np.arange(len(classes)), target_names=classes,
                                                        output_dict=True, zero_division=0)).T
            rep_df.to_csv(paths.reports_dir("v2", exp) / "ensemble_per_class_report.csv")
            conf = pd.DataFrame({"true": [classes[i] for i in yt], "pred": [classes[i] for i in pt]})
            conf = conf[conf.true != conf.pred].value_counts().reset_index(name="count").head(25)
            conf.to_csv(paths.reports_dir("v2", exp) / "ensemble_top_confusions.csv", index=False)
            cat = manifest.iloc[data["idx"]["test"]]["category"].to_numpy()
            pd.DataFrame({"category": cat, "correct": yt == pt}).groupby("category")["correct"].agg(["mean", "count"]) \
                .rename(columns={"mean": "accuracy", "count": "test_videos"}).sort_values("accuracy") \
                .to_csv(paths.reports_dir("v2", exp) / "ensemble_category_accuracy.csv")
    print("evaluation complete:", ", ".join(results))


if __name__ == "__main__":
    main()
