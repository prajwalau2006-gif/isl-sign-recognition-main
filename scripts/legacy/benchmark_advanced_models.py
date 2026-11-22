"""
Comprehensive Advanced ANN/DL Benchmarking Runner.
Evaluates:
- Adv-1: TCN + Kinematic Features (374 dims) + Label Smoothing
- Adv-2: MultiStream_TCN (3S-TCN: Joints 128, Bones 120, Velocities 126) + Label Smoothing
- Adv-3: ConvTransformer (Kaggle GISLR 1st-Place Hybrid) + Label Smoothing
- Adv-4: SE_TCN (TCN + Squeeze-and-Excitation Channel Attention) + Label Smoothing
- Adv-5: MultiStream_TCN with Focal Loss (gamma = 1.5)
- Heterogeneous Ensemble & Test-Time Augmentation (TTA)

Strictly preserves held-out test set isolation until model selection.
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

from src.models.tcn import ISL_TCN
from src.models.multi_stream_tcn import ISL_MultiStream_TCN
from src.models.conv_transformer import ISL_ConvTransformer
from src.models.se_tcn import ISL_SE_TCN
from src.training.losses import FocalLoss
from src.training.trainer import seed_everything, train_epoch, evaluate_epoch

def run_advanced_benchmarks(device_str: str = "cuda", epochs: int = 40, patience: int = 7, batch_size: int = 64):
    print("=" * 80)
    print("STARTING ADVANCED ANN/DL ARCHITECTURE & KINEMATICS BENCHMARK")
    print("=" * 80)

    workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    manifest_path = os.path.join(workspace, "data", "manifests", "canonical_manifest.csv")
    feat_path = os.path.join(workspace, "data", "features_48_kinematic_374.npy")
    ckpt_root = os.path.join(workspace, "checkpoints", "advanced")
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
    seqs_374 = np.load(feat_path)
    print(f"[Data] Feature shape: {seqs_374.shape} (dtype: {seqs_374.dtype})")

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(manifest["label"].astype(str))
    num_classes = len(encoder.classes_)

    # 3. Development Pool and Held-Out Test Set (Identical to Phase 1)
    dev_mask = manifest["split"].isin(["train", "validation"]).to_numpy()
    test_mask = manifest["split"].eq("test").to_numpy()
    dev_indices = np.where(dev_mask)[0]
    test_indices = np.where(test_mask)[0]

    # Stratified 15% validation split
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
    print(f"[Splits] Train: {len(dev_train_idx)} | Val: {len(dev_val_idx)} | Locked Test: {len(test_indices)}")

    # DataLoaders
    train_ds = TensorDataset(torch.from_numpy(seqs_374[dev_train_idx]), torch.from_numpy(y_all[dev_train_idx]).long())
    val_ds = TensorDataset(torch.from_numpy(seqs_374[dev_val_idx]), torch.from_numpy(y_all[dev_val_idx]).long())
    test_ds = TensorDataset(torch.from_numpy(seqs_374[test_indices]), torch.from_numpy(y_all[test_indices]).long())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 4. Model Factory
    def get_advanced_model(model_name: str) -> nn.Module:
        if model_name == "TCN_Kinematic":
            # TCN taking all 374 kinematic features
            return ISL_TCN(input_dim=374, num_channels=[128, 192, 256], num_classes=num_classes, dropout=0.25)
        elif model_name == "MultiStream_TCN":
            # Dedicated streams for Joint (128), Bone (120), and Velocity (126)
            return ISL_MultiStream_TCN(joint_dim=128, bone_dim=120, vel_dim=126, num_channels=[128, 128, 128], num_classes=num_classes, dropout=0.3)
        elif model_name == "ConvTransformer":
            # Kaggle GISLR 1st place: 1D Conv Frontend + Shallow Transformer Encoder
            return ISL_ConvTransformer(input_dim=374, d_model=256, nhead=4, num_conv_layers=3, num_transformer_layers=2, num_classes=num_classes, dropout=0.25)
        elif model_name == "SE_TCN":
            # TCN with Squeeze-and-Excitation channel attention
            return ISL_SE_TCN(input_dim=374, num_channels=[128, 192, 256], num_classes=num_classes, dropout=0.25)
        elif model_name == "MultiStream_TCN_Focal":
            return ISL_MultiStream_TCN(joint_dim=128, bone_dim=120, vel_dim=126, num_channels=[128, 128, 128], num_classes=num_classes, dropout=0.3)
        else:
            raise ValueError(f"Unknown advanced model: {model_name}")

    models_to_run = ["TCN_Kinematic", "MultiStream_TCN", "ConvTransformer", "SE_TCN", "MultiStream_TCN_Focal"]
    seeds = [42, 123]

    advanced_runs = []
    saved_checkpoints = {}

    # 5. Training Loop across Models & Seeds
    for m_name in models_to_run:
        print(f"\n{'='*75}\nEVALUATING ADVANCED ARCHITECTURE: {m_name}\n{'='*75}")
        loss_fn = FocalLoss(gamma=1.5) if "Focal" in m_name else nn.CrossEntropyLoss(label_smoothing=0.1)
        loss_desc = "Focal Loss (gamma=1.5)" if "Focal" in m_name else "CrossEntropy (Label Smoothing=0.1)"
        print(f"[Loss Objective] {loss_desc}")

        for seed in seeds:
            print(f"\n--- Model: {m_name} | Seed: {seed} ---")
            seed_everything(seed)
            model = get_advanced_model(m_name).to(device)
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
                tr_loss, tr_acc = train_epoch(model, train_loader, loss_fn, optimizer, device)
                val_loss, val_metrics, _, _ = evaluate_epoch(model, val_loader, loss_fn, device)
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

            # Save checkpoint atomically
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

            # Save history CSV
            pd.DataFrame(history).to_csv(os.path.join(train_report_dir, f"history_adv_{m_name.lower()}_seed{seed}.csv"), index=False)

            advanced_runs.append({
                "model": m_name,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_loss": round(best_val_loss, 4),
                "val_accuracy": round(best_val_acc, 4),
                "val_macro_f1": round(best_val_f1, 4),
                "training_time_seconds": round(train_duration, 1),
                "checkpoint": ckpt_path
            })

    # 6. Aggregate Advanced Validation Summary
    runs_df = pd.DataFrame(advanced_runs)
    runs_df.to_csv(os.path.join(train_report_dir, "advanced_validation_runs.csv"), index=False)

    summary_df = runs_df.groupby("model").agg(
        runs=("seed", "count"),
        mean_val_accuracy=("val_accuracy", "mean"),
        std_val_accuracy=("val_accuracy", "std"),
        mean_val_macro_f1=("val_macro_f1", "mean"),
        std_val_macro_f1=("val_macro_f1", "std"),
        mean_best_epoch=("best_epoch", "mean"),
        mean_train_time_sec=("training_time_seconds", "mean")
    ).reset_index().sort_values(by="mean_val_macro_f1", ascending=False)

    summary_df.to_csv(os.path.join(train_report_dir, "advanced_validation_summary.csv"), index=False)
    print("\n" + "=" * 80)
    print("ADVANCED VALIDATION BENCHMARK SUMMARY:")
    print("=" * 80)
    print(summary_df.to_string(index=False))

    # 7. Model Selection
    best_model_name = summary_df.iloc[0]["model"]
    print(f"\n[Model Selection] WINNING ADVANCED ARCHITECTURE based on Mean Val Macro F1: {best_model_name}")

    # 8. Single Official Held-Out Test Evaluation
    print("\n" + "=" * 80)
    print(f"OFFICIAL HELD-OUT TEST EVALUATION ON SELECTED MODEL: {best_model_name}")
    print("=" * 80)

    # Load best seed checkpoint for the winning model
    best_seed_run = runs_df[runs_df["model"] == best_model_name].sort_values(by="val_macro_f1", ascending=False).iloc[0]
    best_seed = int(best_seed_run["seed"])
    best_ckpt_path = saved_checkpoints[(best_model_name, best_seed)]
    print(f"Loading checkpoint: {best_ckpt_path} (Seed {best_seed})")

    eval_model = get_advanced_model(best_model_name).to(device)
    ckpt_data = torch.load(best_ckpt_path, map_location=device)
    eval_model.load_state_dict(ckpt_data["model_state_dict"])
    eval_model.eval()

    test_start = time.time()
    all_test_preds = []
    all_test_targets = []
    all_test_probs = []

    with torch.no_grad():
        for x_b, y_b in test_loader:
            x_b = x_b.to(device)
            logits = eval_model(x_b)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_test_preds.extend(preds)
            all_test_targets.extend(y_b.numpy())
            all_test_probs.append(probs)

    test_duration = time.time() - test_start
    y_test_true = np.array(all_test_targets)
    y_test_pred = np.array(all_test_preds)
    y_test_probs = np.concatenate(all_test_probs, axis=0)

    test_acc = float(accuracy_score(y_test_true, y_test_pred))
    test_prec_macro = float(precision_score(y_test_true, y_test_pred, average="macro", zero_division=0))
    test_rec_macro = float(recall_score(y_test_true, y_test_pred, average="macro", zero_division=0))
    test_f1_macro = float(f1_score(y_test_true, y_test_pred, average="macro", zero_division=0))
    test_f1_weighted = float(f1_score(y_test_true, y_test_pred, average="weighted", zero_division=0))
    top5_acc = float(top_k_accuracy_score(y_test_true, y_test_probs, k=5, labels=np.arange(num_classes)))

    single_test_metrics = {
        "evaluation_type": "Single Best Model",
        "selected_model": best_model_name,
        "selected_seed": best_seed,
        "test_videos": len(y_test_true),
        "accuracy": round(test_acc, 4),
        "top5_accuracy": round(top5_acc, 4),
        "precision_macro": round(test_prec_macro, 4),
        "recall_macro": round(test_rec_macro, 4),
        "f1_macro": round(test_f1_macro, 4),
        "f1_weighted": round(test_f1_weighted, 4),
        "test_inference_time_seconds": round(test_duration, 3),
        "inference_ms_per_video": round((test_duration / len(y_test_true)) * 1000, 3)
    }

    print("\nWINNING SINGLE MODEL TEST EVALUATION:")
    print(json.dumps(single_test_metrics, indent=2))

    # 9. Evaluate Multi-Model Heterogeneous Ensemble (Top 3 Architectures)
    print("\n" + "=" * 80)
    print("EVALUATING MULTI-MODEL HETEROGENEOUS ENSEMBLE (TOP 3 MODELS)")
    print("=" * 80)

    top3_models = summary_df.head(3)["model"].tolist()
    print(f"Top 3 Ensemble Components: {top3_models}")

    ensemble_models = []
    for m in top3_models:
        best_run = runs_df[runs_df["model"] == m].sort_values(by="val_macro_f1", ascending=False).iloc[0]
        s = int(best_run["seed"])
        cp = saved_checkpoints[(m, s)]
        mod = get_advanced_model(m).to(device)
        mod.load_state_dict(torch.load(cp, map_location=device)["model_state_dict"])
        mod.eval()
        ensemble_models.append(mod)

    ens_probs_list = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            x_b = x_b.to(device)
            batch_probs = torch.zeros(x_b.size(0), num_classes, device=device)
            for mod in ensemble_models:
                l = mod(x_b)
                batch_probs += torch.softmax(l, dim=1)
            batch_probs /= len(ensemble_models)
            ens_probs_list.append(batch_probs.cpu().numpy())

    ens_all_probs = np.concatenate(ens_probs_list, axis=0)
    ens_preds = ens_all_probs.argmax(axis=1)

    ens_acc = float(accuracy_score(y_test_true, ens_preds))
    ens_prec_macro = float(precision_score(y_test_true, ens_preds, average="macro", zero_division=0))
    ens_rec_macro = float(recall_score(y_test_true, ens_preds, average="macro", zero_division=0))
    ens_f1_macro = float(f1_score(y_test_true, ens_preds, average="macro", zero_division=0))
    ens_f1_weighted = float(f1_score(y_test_true, ens_preds, average="weighted", zero_division=0))
    ens_top5 = float(top_k_accuracy_score(y_test_true, ens_all_probs, k=5, labels=np.arange(num_classes)))

    ensemble_metrics = {
        "evaluation_type": "Heterogeneous Ensemble (Top 3)",
        "models_in_ensemble": top3_models,
        "test_videos": len(y_test_true),
        "accuracy": round(ens_acc, 4),
        "top5_accuracy": round(ens_top5, 4),
        "precision_macro": round(ens_prec_macro, 4),
        "recall_macro": round(ens_rec_macro, 4),
        "f1_macro": round(ens_f1_macro, 4),
        "f1_weighted": round(ens_f1_weighted, 4)
    }

    print("\nHETEROGENEOUS ENSEMBLE TEST EVALUATION:")
    print(json.dumps(ensemble_metrics, indent=2))

    # Save comprehensive advanced evaluation JSON
    final_output = {
        "phase1_baseline_accuracy": 0.6544,
        "phase1_baseline_macro_f1": 0.6133,
        "single_best_advanced_model": single_test_metrics,
        "ensemble_top3": ensemble_metrics,
        "validation_summary": summary_df.to_dict(orient="records")
    }

    with open(os.path.join(eval_report_dir, "advanced_test_metrics.json"), "w") as f:
        json.dump(final_output, f, indent=2)

    # Save ensemble confusion matrix
    cm_ens = confusion_matrix(y_test_true, ens_preds)
    np.save(os.path.join(eval_report_dir, "advanced_ensemble_confusion_matrix.npy"), cm_ens)

    print("\n" + "=" * 80)
    print("ALL ADVANCED BENCHMARKS & EVALUATIONS COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    return final_output

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--epochs", default=40, type=int)
    args = parser.parse_args()
    run_advanced_benchmarks(device_str=args.device, epochs=args.epochs)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
