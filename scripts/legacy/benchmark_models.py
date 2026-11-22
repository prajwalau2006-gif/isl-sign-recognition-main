"""
Comprehensive Benchmarking Runner for ISL Deep Learning Models (M1 to M7).
Executes controlled evaluation across seeds 42 and 123 on 48-frame features.
Strictly isolates the test set until the final winning model is selected.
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

from src.models import (
    ISL_MLP, ISL_LSTM, ISL_LSTM_Attention,
    ISL_BiLSTM_Attention, ISL_CNN_BiLSTM,
    ISL_Transformer, ISL_TCN
)
from src.training.trainer import seed_everything, train_epoch, evaluate_epoch
from src.data.dataset import load_cached_feature_batches, flatten_to_sequences

def run_benchmarks(device_str: str = "cuda", epochs: int = 40, patience: int = 7, batch_size: int = 64):
    print("=" * 80)
    print("STARTING CONTROLLED ISL DEEP LEARNING ARCHITECTURE BENCHMARK (M1 - M7)")
    print("=" * 80)
    
    workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    manifest_path = os.path.join(workspace, "data", "manifests", "canonical_manifest.csv")
    batch_dir = os.environ.get("ISL_NPZ_BATCH_DIR", os.path.join(workspace, "..", "ISL_Sign_Recognition", "features", "frame_comparison_48", "batches"))
    ckpt_root = os.path.join(workspace, "checkpoints", "benchmarks")
    train_report_dir = os.path.join(workspace, "reports", "training")
    eval_report_dir = os.path.join(workspace, "reports", "evaluation")
    
    for d in [ckpt_root, train_report_dir, eval_report_dir]:
        os.makedirs(d, exist_ok=True)

    # 1. Device
    if device_str == "cuda":
        assert torch.cuda.is_available(), "CUDA is not available on this machine! Cannot proceed without GPU acceleration."
        device = torch.device("cuda")
        print(f"[Device] Accelerated GPU: {torch.cuda.get_device_name(0)}")
        print(f"[Device] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB total")
    else:
        device = torch.device("cpu")
        print("[Device] Using CPU")

    # 2. Load Manifest & Data
    manifest = pd.read_csv(manifest_path)
    print(f"[Data] Loaded manifest: {len(manifest)} videos across {manifest['label'].nunique()} classes.")

    cache_feat_path = os.path.join(workspace, "data", "features_48_flattened.npy")
    if os.path.exists(cache_feat_path):
        print(f"[Data] Loading pre-flattened feature cache from {cache_feat_path}...")
        seqs = np.load(cache_feat_path)
    else:
        print("[Data] Streaming 48-frame cached features with binary handles...")
        feats, flags, _ = load_cached_feature_batches(batch_dir, expected_frames=48)
        seqs = flatten_to_sequences(feats, flags)
        np.save(cache_feat_path, seqs)
        print(f"[Data] Cached pre-flattened features to: {cache_feat_path}")

    print(f"[Data] Feature sequences ready: shape = {seqs.shape}")

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(manifest["label"].astype(str))
    num_classes = len(encoder.classes_)

    # 3. Create Development Pool and Held-Out Test Set
    dev_mask = manifest["split"].isin(["train", "validation"]).to_numpy()
    test_mask = manifest["split"].eq("test").to_numpy()
    dev_indices = np.where(dev_mask)[0]
    test_indices = np.where(test_mask)[0]

    print(f"[Splits] Development set: {len(dev_indices)} samples | Locked Test set: {len(test_indices)} samples")

    # Stratified 15% internal validation split from development set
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
    print(f"[Splits] Internal Train: {len(dev_train_idx)} | Internal Val: {len(dev_val_idx)}")

    # Prepare DataLoaders
    train_ds = TensorDataset(torch.from_numpy(seqs[dev_train_idx]), torch.from_numpy(y_all[dev_train_idx]).long())
    val_ds = TensorDataset(torch.from_numpy(seqs[dev_val_idx]), torch.from_numpy(y_all[dev_val_idx]).long())
    test_ds = TensorDataset(torch.from_numpy(seqs[test_indices]), torch.from_numpy(y_all[test_indices]).long())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 4. Model Factory
    def get_model(model_name: str) -> nn.Module:
        if model_name == "MLP":
            return ISL_MLP(sequence_length=48, input_dim=128, num_classes=num_classes)
        elif model_name == "LSTM":
            return ISL_LSTM(input_dim=128, hidden_size=128, num_layers=2, num_classes=num_classes)
        elif model_name == "LSTM_Attention":
            return ISL_LSTM_Attention(input_dim=128, hidden_size=128, num_layers=2, num_classes=num_classes)
        elif model_name == "BiLSTM_Attention":
            return ISL_BiLSTM_Attention(input_dim=128, hidden_size=128, num_layers=2, num_classes=num_classes)
        elif model_name == "CNN_BiLSTM":
            return ISL_CNN_BiLSTM(input_dim=128, conv_channels=128, hidden_size=128, num_classes=num_classes)
        elif model_name == "Transformer":
            return ISL_Transformer(input_dim=128, d_model=256, nhead=4, num_layers=2, num_classes=num_classes)
        elif model_name == "TCN":
            return ISL_TCN(input_dim=128, num_channels=[128, 128, 128], num_classes=num_classes)
        else:
            raise ValueError(f"Unknown model: {model_name}")

    models_to_run = ["MLP", "LSTM", "LSTM_Attention", "BiLSTM_Attention", "CNN_BiLSTM", "Transformer", "TCN"]
    seeds = [42, 123]
    criterion = nn.CrossEntropyLoss()

    benchmark_runs = []
    saved_checkpoints = {}

    # 5. Execute Training Loop for All Models and Seeds
    for m_name in models_to_run:
        print(f"\n{'='*70}\nEVALUATING ARCHITECTURE: {m_name}\n{'='*70}")
        for seed in seeds:
            print(f"\n--- Model: {m_name} | Seed: {seed} ---")
            seed_everything(seed)
            model = get_model(m_name).to(device)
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

            # Save best checkpoint atomically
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
            pd.DataFrame(history).to_csv(os.path.join(train_report_dir, f"history_{m_name.lower()}_seed{seed}.csv"), index=False)

            benchmark_runs.append({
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
    runs_df = pd.DataFrame(benchmark_runs)
    runs_df.to_csv(os.path.join(train_report_dir, "benchmark_validation_runs.csv"), index=False)

    summary_df = runs_df.groupby("model").agg(
        runs=("seed", "count"),
        mean_val_accuracy=("val_accuracy", "mean"),
        std_val_accuracy=("val_accuracy", "std"),
        mean_val_macro_f1=("val_macro_f1", "mean"),
        std_val_macro_f1=("val_macro_f1", "std"),
        mean_best_epoch=("best_epoch", "mean"),
        mean_train_time_sec=("training_time_seconds", "mean")
    ).reset_index().sort_values(by="mean_val_macro_f1", ascending=False)

    summary_df.to_csv(os.path.join(train_report_dir, "benchmark_validation_summary.csv"), index=False)
    print("\n" + "=" * 80)
    print("VALIDATION BENCHMARK SUMMARY (M1 - M7 across seeds 42 and 123):")
    print("=" * 80)
    print(summary_df.to_string(index=False))

    # 7. Model Selection
    best_model_name = summary_df.iloc[0]["model"]
    print(f"\n[Model Selection] WINNING MODEL based on Mean Validation Macro F1: {best_model_name}")

    # 8. Single Held-Out Test Evaluation on Winning Model
    print("\n" + "=" * 80)
    print(f"OFFICIAL HELD-OUT TEST EVALUATION ON SELECTED MODEL: {best_model_name}")
    print("=" * 80)

    # Load best seed checkpoint for the winning model
    best_seed_run = runs_df[runs_df["model"] == best_model_name].sort_values(by="val_macro_f1", ascending=False).iloc[0]
    best_seed = int(best_seed_run["seed"])
    best_ckpt_path = saved_checkpoints[(best_model_name, best_seed)]
    print(f"Loading checkpoint: {best_ckpt_path} (Seed {best_seed})")

    eval_model = get_model(best_model_name).to(device)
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

    # Compute comprehensive academic metrics
    test_acc = float(accuracy_score(y_test_true, y_test_pred))
    test_prec_macro = float(precision_score(y_test_true, y_test_pred, average="macro", zero_division=0))
    test_rec_macro = float(recall_score(y_test_true, y_test_pred, average="macro", zero_division=0))
    test_f1_macro = float(f1_score(y_test_true, y_test_pred, average="macro", zero_division=0))
    test_f1_weighted = float(f1_score(y_test_true, y_test_pred, average="weighted", zero_division=0))
    top5_acc = float(top_k_accuracy_score(y_test_true, y_test_probs, k=5, labels=np.arange(num_classes)))

    test_metrics = {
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

    print("\nFINAL TEST EVALUATION METRICS:")
    print(json.dumps(test_metrics, indent=2))

    with open(os.path.join(eval_report_dir, "final_test_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)

    # Save Confusion Matrix
    cm = confusion_matrix(y_test_true, y_test_pred)
    np.save(os.path.join(eval_report_dir, "final_test_confusion_matrix.npy"), cm)

    print("\n" + "=" * 80)
    print("BENCHMARK AND TEST EVALUATION SUCCESSFULLY COMPLETED!")
    print("=" * 80)
    return summary_df, test_metrics

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--epochs", default=40, type=int)
    args = parser.parse_args()
    run_benchmarks(device_str=args.device, epochs=args.epochs)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
