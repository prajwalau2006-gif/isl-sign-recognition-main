"""
Populate local MLflow SQLite tracking store (`experiments/mlflow.db`) from the committed
evaluation results (`reports/v2/`, `reports/phase2/`).

Cross-platform (Windows / macOS / Linux): uses SQLite backend (recommended by MLflow 3.x),
requires no raw videos or checkpoints, and completes in ~1 second.

Usage:
    python scripts/setup_mlflow.py           # populate experiments/mlflow.db
    python scripts/setup_mlflow.py --ui      # populate + launch MLflow UI on http://127.0.0.1:5001
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "experiments" / "mlflow.db"


def _float(val, default=None):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def populate(force: bool = False):
    try:
        import mlflow
    except ImportError:
        raise SystemExit(
            'MLflow is not installed. Run: pip install "mlflow>=3.0"'
        )

    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if force and DB_PATH.exists():
        DB_PATH.unlink()

    tracking_uri = f"sqlite:///{DB_PATH.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)

    # 1. Phase 1 v2 & v3 Main Benchmarks + Ablations
    for exp_dir_name, exp_name in [
        ("v3_main", "Phase1_v3_BodyRelative_262Words"),
        ("v2_main", "Phase1_v2_HandsOnly_262Words"),
        ("ablation_A0_legacy", "Phase1_Ablation_A0_Legacy"),
        ("ablation_A1_features", "Phase1_Ablation_A1_Features"),
        ("ablation_A2_features_aug", "Phase1_Ablation_A2_Features_Aug"),
    ]:
        exp_path = ROOT / "reports" / "v2" / exp_dir_name
        summary_csv = exp_path / "model_summary.csv"
        test_json = exp_path / "test_metrics.json"
        if not summary_csv.exists():
            continue

        mlflow.set_experiment(exp_name)
        existing_runs = set()
        exp = mlflow.get_experiment_by_name(exp_name)
        if exp:
            df_runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
            if not df_runs.empty and "tags.mlflow.runName" in df_runs.columns:
                existing_runs = set(df_runs["tags.mlflow.runName"].dropna().tolist())

        with open(summary_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                run_name = f"{row['model']}_mean3seeds"
                if run_name in existing_runs:
                    continue
                with mlflow.start_run(run_name=run_name):
                    mlflow.set_tag("pipeline", exp_dir_name)
                    mlflow.log_params({
                        "model": row["model"],
                        "seeds": row.get("seeds", "3"),
                        "params": row.get("params", ""),
                        "selected_seed": row.get("selected_seed", ""),
                    })
                    metrics = {}
                    for k in [
                        "val_f1_mean", "val_acc_mean",
                        "test_accuracy_mean", "test_accuracy_std",
                        "test_top5_accuracy_mean", "test_f1_macro_mean",
                        "test_precision_macro_mean", "test_recall_macro_mean",
                        "selected_test_accuracy", "selected_test_f1_macro",
                        "latency_ms_cpu_b1", "latency_ms_gpu_b1", "train_gap",
                    ]:
                        v = _float(row.get(k))
                        if v is not None:
                            metrics[k] = v
                    mlflow.log_metrics(metrics)

        if test_json.exists():
            data = json.loads(test_json.read_text(encoding="utf-8"))
            ens = data.get("greedy_ensemble")
            if ens and "Greedy_Ensemble" not in existing_runs:
                with mlflow.start_run(run_name="Greedy_Ensemble"):
                    mlflow.set_tag("pipeline", exp_dir_name)
                    mlflow.log_param("members", ", ".join(ens.get("members", [])))
                    for split_name in ("val", "test"):
                        for mk, mv in ens.get(split_name, {}).items():
                            v = _float(mv)
                            if v is not None:
                                mlflow.log_metric(f"{split_name}_{mk}", v)

    # 2. Phase 2 Evaluation Runs
    p2_dir = ROOT / "reports" / "phase2"
    if p2_dir.exists():
        mlflow.set_experiment("Phase2_Live_RealTime_Evaluation")
        exp = mlflow.get_experiment_by_name("Phase2_Live_RealTime_Evaluation")
        existing_runs = set()
        if exp:
            df_runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
            if not df_runs.empty and "tags.mlflow.runName" in df_runs.columns:
                existing_runs = set(df_runs["tags.mlflow.runName"].dropna().tolist())

        fs_p = p2_dir / "fewshot_openset_v3.json"
        if fs_p.exists() and "v3_fewshot_and_openset" not in existing_runs:
            fs = json.loads(fs_p.read_text(encoding="utf-8")).get("summary", {})
            with mlflow.start_run(run_name="v3_fewshot_and_openset"):
                for k, v in fs.items():
                    if isinstance(v, dict) and "mean" in v:
                        mlflow.log_metric(f"{k}_mean", float(v["mean"]))

        se_p = p2_dir / "stream_eval_v3.json"
        if se_p.exists() and "v3_continuous_streams" not in existing_runs:
            se = json.loads(se_p.read_text(encoding="utf-8")).get("test", {})
            with mlflow.start_run(run_name="v3_continuous_streams"):
                for mode_name, vals in se.items():
                    for mk, mv in vals.items():
                        v = _float(mv)
                        if v is not None:
                            mlflow.log_metric(f"{mode_name}_{mk}", v)

        ns_p = p2_dir / "newsigner_eval_v3.json"
        if ns_p.exists() and "v3_newsigner_eval" not in existing_runs:
            ns = json.loads(ns_p.read_text(encoding="utf-8")).get("summary", {})
            with mlflow.start_run(run_name="v3_newsigner_eval"):
                for k, v in ns.items():
                    fv = _float(v)
                    if fv is not None:
                        mlflow.log_metric(k, fv)

    return tracking_uri


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild sqlite store from scratch")
    ap.add_argument("--ui", action="store_true", help="launch MLflow UI after populating")
    ap.add_argument("--port", type=int, default=5001)
    a = ap.parse_args()
    uri = populate(force=a.force)
    print(f"MLflow SQLite store ready at: {DB_PATH}")
    if a.ui:
        cmd = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", uri, "--host", "127.0.0.1", "--port", str(a.port)]
        print("Launching:", " ".join(cmd))
        subprocess.run(cmd, cwd=ROOT)
    else:
        print(f"Launch UI with:\n  python -m mlflow ui --backend-store-uri sqlite:///experiments/mlflow.db --port {a.port}")


if __name__ == "__main__":
    main()
