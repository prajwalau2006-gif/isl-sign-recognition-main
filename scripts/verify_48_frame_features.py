"""
Rigorous verification script for 48-frame NPZ feature batches.
Uses explicit binary file handling (with open(..., 'rb')) to ensure safe
streaming over Google Drive virtual filesystem on Windows without Errno 22.
"""
import os
import glob
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import LabelEncoder

def verify_48_frame_features():
    print("=" * 70)
    print("STARTING 48-FRAME FEATURE INTEGRITY & DATALOADER VERIFICATION")
    print("=" * 70)
    
    start_time = time.time()
    workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    manifest_path = os.path.join(workspace, "data", "manifests", "canonical_manifest.csv")
    batch_dir = os.environ.get("ISL_NPZ_BATCH_DIR", os.path.join(workspace, "..", "ISL_Sign_Recognition", "features", "frame_comparison_48", "batches"))
    report_dir = os.path.join(workspace, "reports", "features")
    os.makedirs(report_dir, exist_ok=True)
    
    # 1. Load canonical manifest
    assert os.path.exists(manifest_path), f"Manifest missing: {manifest_path}"
    manifest = pd.read_csv(manifest_path)
    expected_count = len(manifest)
    print(f"[1] Loaded canonical manifest: {expected_count} rows, {manifest['label'].nunique()} classes.")
    
    # 2. Check batch files
    batch_files = sorted(glob.glob(os.path.join(batch_dir, "batch_*.npz")))
    assert len(batch_files) > 0, f"No batch_*.npz found in {batch_dir}"
    print(f"[2] Found {len(batch_files)} batch files in feature cache directory.")
    
    # 3. Stream all batches with explicit binary context
    all_feats = []
    all_flags = []
    all_indices = []
    metadata_rows = []
    
    print("[3] Reading and verifying each batch with explicit binary context...", flush=True)
    for b_idx, bp in enumerate(batch_files):
        with open(bp, "rb") as f:
            with np.load(f, allow_pickle=False) as data:
                feats = data["features"]
                flags = data["flags"]
                indices = data["indices"]
                md = json.loads(str(data["metadata"].item()))
                
                # Check shapes and dtypes per batch
                assert feats.shape[1:] == (48, 2, 21, 3), f"Batch {b_idx} wrong feature shape: {feats.shape}"
                assert feats.dtype == np.float32, f"Batch {b_idx} wrong feature dtype: {feats.dtype}"
                assert flags.shape[1:] == (48, 2), f"Batch {b_idx} wrong flag shape: {flags.shape}"
                assert flags.dtype == np.uint8, f"Batch {b_idx} wrong flag dtype: {flags.dtype}"
                assert len(indices) == len(feats) == len(flags) == len(md), f"Batch {b_idx} count mismatch"
                
                # Check for NaNs or Infs
                assert np.isfinite(feats).all(), f"Batch {b_idx} has non-finite feature values!"
                assert np.isin(flags, [0, 1]).all(), f"Batch {b_idx} has invalid flag values!"
                
                all_feats.append(feats)
                all_flags.append(flags)
                all_indices.extend(indices.tolist())
                metadata_rows.extend(md)
        
        if (b_idx + 1) % 50 == 0 or (b_idx + 1) == len(batch_files):
            print(f"    Verified {b_idx + 1}/{len(batch_files)} batches...", flush=True)
            
    # Concatenate full dataset
    feats_arr = np.concatenate(all_feats, axis=0)
    flags_arr = np.concatenate(all_flags, axis=0)
    indices_arr = np.array(all_indices, dtype=np.int32)
    meta_df = pd.DataFrame(metadata_rows)
    
    print("\n[4] Complete Dataset Verification Results:")
    print(f"    Total samples loaded: {len(feats_arr):,} (Expected: {expected_count:,})")
    assert len(feats_arr) == expected_count, f"Total samples mismatch: {len(feats_arr)} != {expected_count}"
    
    print(f"    Feature tensor shape: {feats_arr.shape}")
    print(f"    Feature tensor dtype: {feats_arr.dtype}")
    print(f"    Flag tensor shape: {flags_arr.shape}")
    print(f"    Flag tensor dtype: {flags_arr.dtype}")
    print(f"    NaN count in features: {np.isnan(feats_arr).sum()}")
    print(f"    Inf count in features: {np.isinf(feats_arr).sum()}")
    
    # 4. Check index alignment
    assert np.array_equal(indices_arr, np.arange(expected_count)), "Indices are not strictly sequential 0..4256!"
    print("    Index check: Strictly sequential 0 to 4256 [PASS]")
    
    # 5. Check 1-to-1 mapping with canonical manifest
    manifest_paths = manifest["video_path"].tolist()
    meta_paths = meta_df["video_path"].tolist()
    path_matches = sum(p1 == p2 for p1, p2 in zip(manifest_paths, meta_paths))
    assert path_matches == expected_count, f"Path mismatch between manifest and features: {path_matches}/{expected_count}"
    print(f"    Manifest video_path matching: {path_matches}/{expected_count} [100% MATCH]")
    
    # 6. Verify Split Assignments
    train_mask = (manifest["split"] == "train").to_numpy()
    val_mask = (manifest["split"] == "validation").to_numpy()
    test_mask = (manifest["split"] == "test").to_numpy()
    
    print("\n[5] Split Integrity Check:")
    print(f"    Training samples:   {train_mask.sum():,} (Expected: 3,101)")
    print(f"    Validation samples: {val_mask.sum():,} (Expected: 340)")
    print(f"    Testing samples:    {test_mask.sum():,} (Expected: 816)")
    assert train_mask.sum() == 3101, "Train count mismatch"
    assert val_mask.sum() == 340, "Validation count mismatch"
    assert test_mask.sum() == 816, "Test count mismatch"
    print("    Split counts verified: [PASS]")
    
    # 7. Build Flat Sequences (N, 48, 128)
    N, T = feats_arr.shape[:2]
    coords_flat = feats_arr.reshape(N, T, 126)
    sequences = np.concatenate([coords_flat, flags_arr.reshape(N, T, 2).astype(np.float32)], axis=2)
    print(f"\n[6] Flattened sequence shape: {sequences.shape} (dtype: {sequences.dtype})")
    assert sequences.shape == (expected_count, 48, 128)
    
    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(manifest["label"].astype(str))
    num_classes = len(encoder.classes_)
    assert num_classes == 262, f"Expected 262 classes, found {num_classes}"
    print(f"    Classes encoded: {num_classes} distinct sign glosses.")
    
    # 8. Real DataLoader Test (Training Split)
    print("\n[7] Real DataLoader Batch Generation Test:")
    X_train = sequences[train_mask]
    y_train = y_encoded[train_mask]
    
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, drop_last=False)
    
    first_batch = next(iter(train_loader))
    x_b, y_b = first_batch
    print(f"    DataLoader yielded batch successfully!")
    print(f"    x_batch shape: {x_b.shape} (dtype: {x_b.dtype})")
    print(f"    y_batch shape: {y_b.shape} (dtype: {y_b.dtype})")
    print(f"    y_batch range: [{y_b.min().item()}, {y_b.max().item()}]")
    assert x_b.shape == (64, 48, 128)
    assert y_b.shape == (64,)
    assert 0 <= y_b.min() and y_b.max() < 262
    assert torch.isfinite(x_b).all()
    print("    DataLoader test: [PASS]")
    
    # 9. Save verification summary report
    elapsed = time.time() - start_time
    report = {
        "status": "PASSED",
        "verification_time_seconds": round(elapsed, 2),
        "total_samples": int(expected_count),
        "total_classes": int(num_classes),
        "feature_tensor_shape": list(feats_arr.shape),
        "sequence_tensor_shape": list(sequences.shape),
        "feature_dtype": str(feats_arr.dtype),
        "flags_dtype": str(flags_arr.dtype),
        "nan_count": int(np.isnan(feats_arr).sum()),
        "inf_count": int(np.isinf(feats_arr).sum()),
        "manifest_path_matches": int(path_matches),
        "splits": {
            "train": int(train_mask.sum()),
            "validation": int(val_mask.sum()),
            "test": int(test_mask.sum())
        },
        "dataloader_batch_shape": list(x_b.shape),
        "dataloader_target_shape": list(y_b.shape)
    }
    
    out_json = os.path.join(report_dir, "feature_verification_48.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[8] Verification JSON saved to: {out_json}")
    print("=" * 70)
    print(f"48-FRAME FEATURE VERIFICATION COMPLETE IN {elapsed:.1f}s — 100% PASS")
    print("=" * 70)
    return True

if __name__ == "__main__":
    verify_48_frame_features()
