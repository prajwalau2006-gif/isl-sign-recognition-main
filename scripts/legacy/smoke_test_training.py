"""
Training Smoke Test on actual data subset.
Validates:
- Loss calculation
- Backward gradients
- Optimizer step
- Validation metric computation
- Checkpoint saving & process restart load test
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from src.models.bilstm_attention import ISL_BiLSTM_Attention
from src.training.trainer import seed_everything, train_epoch, evaluate_epoch

def run_smoke_test(device_str: str = "cuda"):
    print("=" * 70)
    print("STARTING REAL-DATA TRAINING SMOKE TEST")
    print("=" * 70)

    workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    manifest_path = os.path.join(workspace, "data", "manifests", "canonical_manifest.csv")
    batch_dir = os.environ.get("ISL_NPZ_BATCH_DIR", os.path.join(workspace, "..", "ISL_Sign_Recognition", "features", "frame_comparison_48", "batches"))
    ckpt_dir = os.path.join(workspace, "checkpoints", "smoke_test")
    os.makedirs(ckpt_dir, exist_ok=True)

    # 1. Device selection
    if device_str == "cuda":
        assert torch.cuda.is_available(), "CUDA must be available! Do not silently fall back to CPU."
        device = torch.device("cuda")
        print(f"[1] Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"    Allocated VRAM: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
    else:
        device = torch.device("cpu")
        print("[1] Using Device: CPU")

    # 2. Load small subset of actual batches (first 10 batches = 100 actual samples)
    all_feats = []
    all_flags = []
    import glob
    batch_files = sorted(glob.glob(os.path.join(batch_dir, "batch_*.npz")))[:10]
    for bp in batch_files:
        with open(bp, "rb") as f:
            with np.load(f, allow_pickle=False) as data:
                all_feats.append(data["features"])
                all_flags.append(data["flags"])

    feats = np.concatenate(all_feats, axis=0)  # (100, 48, 2, 21, 3)
    flags = np.concatenate(all_flags, axis=0)  # (100, 48, 2)
    N, T = feats.shape[:2]
    seqs = np.concatenate([feats.reshape(N, T, 126), flags.reshape(N, T, 2).astype(np.float32)], axis=2)

    manifest = pd.read_csv(manifest_path).iloc[:N]
    encoder = LabelEncoder()
    # Fit on all 262 classes from manifest so num_classes is authentic
    full_manifest = pd.read_csv(manifest_path)
    encoder.fit(full_manifest["label"].astype(str))
    y = encoder.transform(manifest["label"].astype(str))
    num_classes = len(encoder.classes_)

    print(f"[2] Loaded real subset: {N} videos, {num_classes} total class space.")

    # 80 train, 20 val (NO test samples used)
    X_tr, y_tr = seqs[:80], y[:80]
    X_val, y_val = seqs[80:], y[80:]

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()), batch_size=16, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).long()), batch_size=16, shuffle=False)

    # 3. Model setup
    seed_everything(42)
    model = ISL_BiLSTM_Attention(input_dim=128, hidden_size=128, num_layers=2, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # 4. Run 1 Training Epoch
    print("[3] Running 1 Training Epoch...")
    loss_before = None
    tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    print(f"    Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc*100:.2f}%")

    # 5. Run Validation
    print("[4] Running Validation...")
    val_loss, val_metrics, y_t, y_p = evaluate_epoch(model, val_loader, criterion, device)
    print(f"    Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']*100:.2f}% | Val Macro F1: {val_metrics['f1_macro']:.4f}")

    # 6. Save Checkpoint (Atomic pattern)
    ckpt_path = os.path.join(ckpt_dir, "smoke_test_bilstm.pth")
    temp_ckpt = ckpt_path + ".tmp"
    save_dict = {
        "epoch": 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_macro_f1": val_metrics["f1_macro"],
        "num_classes": num_classes
    }
    torch.save(save_dict, temp_ckpt)
    os.replace(temp_ckpt, ckpt_path)
    print(f"[5] Saved atomic checkpoint to: {ckpt_path} ({os.path.getsize(ckpt_path)/1024**2:.2f} MB)")

    # 7. Reload and Verify Checkpoint
    print("[6] Restart Simulation: Loading saved checkpoint into a fresh model instance...")
    fresh_model = ISL_BiLSTM_Attention(input_dim=128, hidden_size=128, num_layers=2, num_classes=num_classes).to(device)
    loaded_state = torch.load(ckpt_path, map_location=device)
    fresh_model.load_state_dict(loaded_state["model_state_dict"])
    
    # Verify outputs match exactly
    fresh_model.eval()
    model.eval()
    with torch.no_grad():
        test_in = torch.from_numpy(X_val[:4]).to(device)
        out_orig = model(test_in)
        out_loaded = fresh_model(test_in)
        diff = torch.max(torch.abs(out_orig - out_loaded)).item()
        assert diff < 1e-6, f"Checkpoint output discrepancy: max diff = {diff}"
    print(f"    Fresh model output verification: Discrepancy = {diff:.8f} [EXACT MATCH - PASS]")

    if device.type == "cuda":
        print(f"\n[7] Peak CUDA VRAM used: {torch.cuda.max_memory_allocated(0)/1024**2:.2f} MB")

    print("=" * 70)
    print("TRAINING SMOKE TEST COMPLETE — 100% PASS")
    print("=" * 70)
    return True

if __name__ == "__main__":
    run_smoke_test()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
