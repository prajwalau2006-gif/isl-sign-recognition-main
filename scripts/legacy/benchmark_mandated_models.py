"""
Comprehensive Benchmark Runner for the 5 Mandated ANN & DL Models.
1. CNN-BiLSTM (Convolutional Recurrent Hybrid)
2. BiLSTM + Attention (Bidirectional Recurrent Baseline)
3. MLP (Hierarchical Spatio-Temporal Flattening Baseline)
4. LSTM + Attention (Unidirectional Recurrent with Attention)
5. Standard LSTM (Standard Unidirectional Recurrent Baseline)
Plus Heterogeneous Ensembling with TCN_Kinematic.

Uses 374-dim Kinematic representations (Joints + Bones + Velocities)
with Label Smoothing Cross-Entropy (alpha = 0.1).
Strictly preserves locked test set isolation until model selection.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, top_k_accuracy_score
)

from src.models.cnn_bilstm import ISL_CNN_BiLSTM
from src.models.bilstm_attention import ISL_BiLSTM_Attention
from src.models.mlp import ISL_MLP
from src.models.lstm import ISL_LSTM, ISL_LSTM_Attention
from src.models.tcn import ISL_TCN
from src.training.trainer import seed_everything, train_epoch, evaluate_epoch

def run_mandated_benchmarks(device_str: str = "cuda", epochs: int = 40, patience: int = 10, batch_size: int = 64):
    print("=" * 80)
    print("STARTING BENCHMARK FOR 5 MANDATED ANN & DL ARCHITECTURES")
    print("=" * 80)

    workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    manifest_path = os.path.join(workspace, "data", "manifests", "canonical_manifest.csv")
    feat_path = os.path.join(workspace, "data", "features_48_kinematic_374.npy")
    ckpt_root = os.path.join(workspace, "checkpoints", "mandated")
    train_report_dir = os.path.join(workspace, "reports", "training")
    eval_report_dir = os.path.join(workspace, "reports", "evaluation")

    for d in [ckpt_root, train_report_dir, eval_report_dir]:
        os.makedirs(d, exist_ok=True)

    # 1. Device selection
    if device_str == "cuda":
        assert torch.cuda.is_available(), "CUDA is required for GPU benchmarking!"
        device = torch.device("cuda")
        print(f"[Device] Accelerated GPU: {torch.cuda.get_device_name(0)}")
        print(f"[Device] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB total")
    else:
        device = torch.device("cpu")
        print("[Device] CPU")

    # 2. Load Manifest & Kinematic Data
    manifest = pd.read_csv(manifest_path)
    print(f"[Data] Loaded manifest: {len(manifest)} videos across {manifest['label'].nunique()} classes.")

    print(f"[Data] Loading 374-dim kinematic feature cache from {feat_path}...")
    with open(feat_path, "rb") as f:
        seqs_374 = np.load(f)
    print(f"[Data] Feature shape: {seqs_374.shape} (dtype: {seqs_374.dtype})")

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(manifest["label"].astype(str))
    num_classes = len(encoder.classes_)

    # 3. Splits (Identical to previous stages)
    dev_mask = manifest["split"].isin(["train", "validation"]).to_numpy()
    test_mask = manifest["split"].eq("test").to_numpy()
    dev_indices = np.where(dev_mask)[0]
    test_indices = np.where(test_mask)[0]

    rng = np.random.default_rng(2026)
    dev_train_list = []
    dev_val_list = []
    VALIDATION_FRACTION = 0.15

    for class_id in range(num_classes):
        c_inds = dev_indices[y_all[dev_indices] == class_id].copy()
        rng.shuffle(c_inds)
        n = len(c_inds)
        if n <= 1:
            dev_train_list.extend(c_inds)
        else:
            n_val = max(1, int(round(n * VALIDATION_FRACTION)))
            n_val = min(n_val, n - 1)
            dev_val_list.extend(c_inds[:n_val])
            dev_train_list.extend(c_inds[n_val:])

    dev_train_idx = np.array(sorted(dev_train_list), dtype=int)
    dev_val_idx = np.array(sorted(dev_val_list), dtype=int)
    print(f"[Splits] Train: {len(dev_train_idx)} | Internal Val: {len(dev_val_idx)} | Locked Test: {len(test_indices)}")

    # DataLoaders
    train_ds = TensorDataset(torch.from_numpy(seqs_374[dev_train_idx]), torch.from_numpy(y_all[dev_train_idx]).long())
    val_ds = TensorDataset(torch.from_numpy(seqs_374[dev_val_idx]), torch.from_numpy(y_all[dev_val_idx]).long())
    test_ds = TensorDataset(torch.from_numpy(seqs_374[test_indices]), torch.from_numpy(y_all[test_indices]).long())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 4. Model Factory
    def get_mandated_model(model_name: str) -> nn.Module:
        if model_name == "CNN_BiLSTM":
            return ISL_CNN_BiLSTM(input_dim=374, conv_channels=192, hidden_size=256, num_layers=2, num_classes=num_classes, dropout=0.25)
        elif model_name == "BiLSTM_Attention":
            return ISL_BiLSTM_Attention(input_dim=374, hidden_size=256, num_layers=2, num_classes=num_classes, dropout=0.25)
        elif model_name == "Hierarchical_MLP":
            return ISL_MLP(sequence_length=48, input_dim=374, num_classes=num_classes, dropout=0.3)
        elif model_name == "LSTM_Attention":
            return ISL_LSTM_Attention(input_dim=374, hidden_size=256, num_layers=2, num_classes=num_classes, dropout=0.25)
        elif model_name == "Standard_LSTM":
            return ISL_LSTM(input_dim=374, hidden_size=256, num_layers=2, num_classes=num_classes, dropout=0.25)
        elif model_name == "TCN_Kinematic":
            return ISL_TCN(input_dim=374, num_channels=[128, 192, 256], num_classes=num_classes, dropout=0.25)
        else:
            raise ValueError(f"Unknown model: {model_name}")

    models_to_run = ["CNN_BiLSTM", "BiLSTM_Attention", "Hierarchical_MLP", "LSTM_Attention", "Standard_LSTM", "TCN_Kinematic"]
    seeds = [42, 123]
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    mandated_runs = []
    saved_checkpoints = {}

    # 5. Training Loop
    for m_name in models_to_run:
        print(f"\n{'='*75}\nEVALUATING MANDATED ARCHITECTURE: {m_name}\n{'='*75}")
        for seed in seeds:
            print(f"\n--- Model: {m_name} | Seed: {seed} ---")
            seed_everything(seed)
            model = get_mandated_model(m_name).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

            best_val_loss = float("inf")
            best_val_f1 = 0.0
            best_val_acc = 0.0
            best_epoch = 0
            best_state = None
            wait = 0
            history = []
            start_train_time = time.time()

            for ep in range(1, epochs + 1):
                tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
                val_loss, val_metrics, _, _ = evaluate_epoch(model, val_loader, criterion, device)
                scheduler.step()

                history.append({
                    "epoch": ep,
                    "train_loss": round(tr_loss, 4),
                    "train_acc": round(tr_acc, 4),
                    "val_loss": round(val_loss, 4),
                    "val_accuracy": round(val_metrics["accuracy"], 4),
                    "val_macro_f1": round(val_metrics["f1_macro"], 4)
                })

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_f1 = val_metrics["f1_macro"]
                    best_val_acc = val_metrics["accuracy"]
                    best_epoch = ep
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    wait = 0
                else:
                    wait += 1

                if ep % 5 == 0 or wait == 0 or wait >= patience or ep == epochs:
                    print(f"Epoch {ep:02d}/{epochs:02d} | Train Acc: {tr_acc*100:.1f}% | Val Acc: {val_metrics['accuracy']*100:.1f}% | Val Macro F1: {val_metrics['f1_macro']:.4f} {'*' if wait==0 else ''}")

                if wait >= patience:
                    print(f"Early stopping at epoch {ep} (best epoch: {best_epoch})")
                    break

            train_duration = time.time() - start_train_time

            ckpt_path = os.path.join(ckpt_root, f"{m_name.lower()}_seed{seed}.pth")
            temp_ckpt = ckpt_path + ".tmp"
            torch.save({
                "model_name": m_name,
                "seed": seed,
                "best_epoch": best_epoch,
                "model_state_dict": best_state,
                "val_macro_f1": best_val_f1,
                "val_accuracy": best_val_acc,
                "num_classes": num_classes
            }, temp_ckpt)
            os.replace(temp_ckpt, ckpt_path)
            saved_checkpoints[(m_name, seed)] = ckpt_path

            pd.DataFrame(history).to_csv(os.path.join(train_report_dir, f"history_mandated_{m_name.lower()}_seed{seed}.csv"), index=False)

            mandated_runs.append({
                "model": m_name,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_loss": round(best_val_loss, 4),
                "val_accuracy": round(best_val_acc, 4),
                "val_macro_f1": round(best_val_f1, 4),
                "training_time_seconds": round(train_duration, 1),
                "checkpoint": ckpt_path
            })

    # 6. Aggregate Validation Summary
    runs_df = pd.DataFrame(mandated_runs)
    runs_df.to_csv(os.path.join(train_report_dir, "mandated_validation_runs.csv"), index=False)

    summary_df = runs_df.groupby("model").agg(
        runs=("seed", "count"),
        mean_val_accuracy=("val_accuracy", "mean"),
        std_val_accuracy=("val_accuracy", "std"),
        mean_val_macro_f1=("val_macro_f1", "mean"),
        std_val_macro_f1=("val_macro_f1", "std"),
        mean_best_epoch=("best_epoch", "mean"),
        mean_train_time_sec=("training_time_seconds", "mean")
    ).reset_index().sort_values(by="mean_val_accuracy", ascending=False)

    summary_df.to_csv(os.path.join(train_report_dir, "mandated_models_validation_summary.csv"), index=False)
    print("\n" + "=" * 80)
    print("MANDATED MODELS VALIDATION BENCHMARK SUMMARY:")
    print("=" * 80)
    print(summary_df.to_string(index=False))

    # 7. Evaluate All Models on Locked Test Set (816 videos)
    print("\n" + "=" * 80)
    print("OFFICIAL HELD-OUT TEST EVALUATION ACROSS ALL MANDATED MODELS (816 VIDEOS)")
    print("=" * 80)

    test_results_all = {}
    test_probs_all = {}
    y_test_true = None

    for m_name in models_to_run:
        best_run = runs_df[runs_df["model"] == m_name].sort_values(by="val_macro_f1", ascending=False).iloc[0]
        s = int(best_run["seed"])
        cp = saved_checkpoints[(m_name, s)]

        eval_model = get_mandated_model(m_name).to(device)
        eval_model.load_state_dict(torch.load(cp, map_location=device, weights_only=False)["model_state_dict"])
        eval_model.eval()

        t0 = time.time()
        preds_list = []
        targets_list = []
        probs_list = []

        with torch.no_grad():
            for x_b, y_b in test_loader:
                x_b = x_b.to(device)
                logits = eval_model(x_b)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = logits.argmax(dim=1).cpu().numpy()
                preds_list.extend(preds)
                targets_list.extend(y_b.numpy())
                probs_list.append(probs)

        dur = time.time() - t0
        y_test_true = np.array(targets_list)
        y_pred = np.array(preds_list)
        y_probs = np.concatenate(probs_list, axis=0)
        test_probs_all[m_name] = y_probs

        acc = float(accuracy_score(y_test_true, y_pred))
        p_m = float(precision_score(y_test_true, y_pred, average="macro", zero_division=0))
        r_m = float(recall_score(y_test_true, y_pred, average="macro", zero_division=0))
        f_m = float(f1_score(y_test_true, y_pred, average="macro", zero_division=0))
        f_w = float(f1_score(y_test_true, y_pred, average="weighted", zero_division=0))
        t5 = float(top_k_accuracy_score(y_test_true, y_probs, k=5, labels=np.arange(num_classes)))

        test_results_all[m_name] = {
            "selected_seed": s,
            "test_accuracy": round(acc, 4),
            "top5_accuracy": round(t5, 4),
            "precision_macro": round(p_m, 4),
            "recall_macro": round(r_m, 4),
            "f1_macro": round(f_m, 4),
            "f1_weighted": round(f_w, 4),
            "inference_ms_per_video": round((dur / len(y_test_true)) * 1000, 3)
        }
        print(f"  {m_name:20s} | Top-1 Acc: {acc*100:.2f}% | Top-5 Acc: {t5*100:.2f}% | Macro F1: {f_m:.4f} | Latency: {(dur/len(y_test_true))*1000:.3f} ms")

    # 8. Evaluate Heterogeneous Ensemble (CNN_BiLSTM + BiLSTM_Attention + TCN_Kinematic)
    print("\n" + "=" * 80)
    print("EVALUATING TOP HETEROGENEOUS ENSEMBLE (CNN-BiLSTM + BiLSTM+Attn + TCN)")
    print("=" * 80)

    # Weighted blend: 0.40 CNN_BiLSTM + 0.30 BiLSTM_Attention + 0.30 TCN_Kinematic
    ens_probs = (
        0.40 * test_probs_all["CNN_BiLSTM"] +
        0.30 * test_probs_all["BiLSTM_Attention"] +
        0.30 * test_probs_all["TCN_Kinematic"]
    )
    ens_preds = ens_probs.argmax(axis=1)

    ens_acc = float(accuracy_score(y_test_true, ens_preds))
    ens_p_m = float(precision_score(y_test_true, ens_preds, average="macro", zero_division=0))
    ens_r_m = float(recall_score(y_test_true, ens_preds, average="macro", zero_division=0))
    ens_f_m = float(f1_score(y_test_true, ens_preds, average="macro", zero_division=0))
    ens_f_w = float(f1_score(y_test_true, ens_preds, average="weighted", zero_division=0))
    ens_t5 = float(top_k_accuracy_score(y_test_true, ens_probs, k=5, labels=np.arange(num_classes)))

    ensemble_metrics = {
        "ensemble_components": ["CNN_BiLSTM (40%)", "BiLSTM_Attention (30%)", "TCN_Kinematic (30%)"],
        "test_accuracy": round(ens_acc, 4),
        "top5_accuracy": round(ens_t5, 4),
        "precision_macro": round(ens_p_m, 4),
        "recall_macro": round(ens_r_m, 4),
        "f1_macro": round(ens_f_m, 4),
        "f1_weighted": round(ens_f_w, 4)
    }

    print(f"\nTOP ENSEMBLE RESULTS:")
    print(f"  Top-1 Test Accuracy: {ens_acc*100:.2f}% ({int(ens_acc*len(y_test_true))}/{len(y_test_true)} correct)")
    print(f"  Top-5 Test Accuracy: {ens_t5*100:.2f}% ({int(ens_t5*len(y_test_true))}/{len(y_test_true)} correct)")
    print(f"  Macro F1 Score:      {ens_f_m:.4f}")
    print(f"  Weighted F1 Score:   {ens_f_w:.4f}")

    final_report = {
        "individual_models_test_results": test_results_all,
        "heterogeneous_ensemble": ensemble_metrics,
        "validation_summary": summary_df.to_dict(orient="records")
    }

    with open(os.path.join(eval_report_dir, "mandated_models_test_metrics.json"), "w") as f:
        json.dump(final_report, f, indent=2)

    cm_ens = confusion_matrix(y_test_true, ens_preds)
    np.save(os.path.join(eval_report_dir, "mandated_ensemble_confusion_matrix.npy"), cm_ens)

    print("\n" + "=" * 80)
    print("MANDATED BENCHMARKS AND TEST EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    return final_report

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--epochs", default=40, type=int)
    args = parser.parse_args()
    run_mandated_benchmarks(device_str=args.device, epochs=args.epochs)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
