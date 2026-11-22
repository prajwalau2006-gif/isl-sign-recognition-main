"""
Phase 1 integrity audit: re-checks the ORIGINAL pipeline end to end and
records every finding as machine-readable evidence.

    python scripts/audit_phase1_integrity.py            # fast checks (~1 min, GPU optional)
    python scripts/audit_phase1_integrity.py --check-npz  # also re-read the 426 Drive NPZ batches

Output: reports/audit/phase1_integrity_audit.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from src import paths
from src.data.features_v2 import LegacyFeatureBuilder374, fill_short_gaps
from src.data.splits import class_list, encode_labels, load_manifest, load_raw_landmarks, load_split


def legacy_models(C):
    from src.models.bilstm_attention import ISL_BiLSTM_Attention
    from src.models.cnn_bilstm import ISL_CNN_BiLSTM
    from src.models.lstm import ISL_LSTM, ISL_LSTM_Attention
    from src.models.mlp import ISL_MLP
    from src.models.tcn import ISL_TCN
    return {
        "CNN_BiLSTM": lambda: ISL_CNN_BiLSTM(input_dim=374, conv_channels=192, hidden_size=256, num_layers=2, num_classes=C, dropout=0.25),
        "BiLSTM_Attention": lambda: ISL_BiLSTM_Attention(input_dim=374, hidden_size=256, num_layers=2, num_classes=C, dropout=0.25),
        "Hierarchical_MLP": lambda: ISL_MLP(sequence_length=48, input_dim=374, num_classes=C, dropout=0.3),
        "LSTM_Attention": lambda: ISL_LSTM_Attention(input_dim=374, hidden_size=256, num_layers=2, num_classes=C, dropout=0.25),
        "Standard_LSTM": lambda: ISL_LSTM(input_dim=374, hidden_size=256, num_layers=2, num_classes=C, dropout=0.25),
        "TCN_Kinematic": lambda: ISL_TCN(input_dim=374, num_channels=[128, 192, 256], num_classes=C, dropout=0.25),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-npz", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R = {}

    # 1. Manifest
    m = load_manifest()
    classes = class_list(m)
    y = encode_labels(m, classes)
    idx = load_split(m, y)
    R["manifest"] = {"videos": len(m), "classes": len(classes), "categories": int(m["category"].nunique()),
                     "manifest_splits": m["split"].value_counts().to_dict(),
                     "v2_splits": {k: int(len(v)) for k, v in idx.items()},
                     "metadata_label_conflicts_flagged": int(m["metadata_label_conflict"].sum()),
                     "dev_videos_per_class": {"min": int(m[m.split != "test"].label.value_counts().min()),
                                              "median": float(m[m.split != "test"].label.value_counts().median()),
                                              "max": int(m[m.split != "test"].label.value_counts().max())},
                     "all_test_classes_seen_in_training": bool(set(y[idx["test"]]) <= set(y[idx["train"]]))}

    # 2. Landmark cache vs NPZ batches (optional, slow on Drive)
    raw = load_raw_landmarks()
    if a.check_npz:
        files = sorted(glob.glob(str(paths.npz_batch_dir() / "batch_*.npz")))
        feats, flags, md = [], [], []
        for fp in files:
            with open(fp, "rb") as f, np.load(f, allow_pickle=False) as z:
                feats.append(z["features"]); flags.append(z["flags"]); md += json.loads(str(z["metadata"].item()))
        F = np.concatenate(feats); G = np.concatenate(flags)
        rebuilt = np.concatenate([F.reshape(len(F), 48, 126), G.reshape(len(G), 48, 2).astype(np.float32)], 2)
        R["npz_vs_cache"] = {"batches": len(files), "identical": bool(np.array_equal(rebuilt, raw)),
                             "paths_match_manifest": int(sum(p == q["video_path"] for p, q in zip(m["video_path"], md)))}

    # 3. Legacy 374-D cache is a pure function of the landmark cache
    legacy = np.load(paths.legacy_kinematic_cache_path())
    rebuilt374 = LegacyFeatureBuilder374()(torch.from_numpy(raw)).numpy()
    R["legacy_374_cache"] = {"shape": list(legacy.shape), "matches_rebuild_from_landmarks": bool(np.allclose(legacy, rebuilt374)),
                             "standardised": False,
                             "joint_coords_range": [float(legacy[..., :126].min()), float(legacy[..., :126].max())],
                             "max_abs_velocity": float(np.abs(legacy[..., 248:]).max()),
                             "velocity_p99_9": float(np.percentile(np.abs(legacy[..., 248:]), 99.9))}

    # 4. Hand detection coverage and gap filling
    pres = raw[..., 126:]
    filled = fill_short_gaps(raw, 6)[..., 126:]
    R["hand_detection"] = {"frames_with_any_hand_pct": float((pres.sum(-1) > 0).mean() * 100),
                           "hand_slots_present_pct": float(pres.mean() * 100),
                           "videos_without_any_hand": int(((pres.sum(-1) > 0).sum(1) == 0).sum()),
                           "hand_slots_recovered_by_gap_fill_pct": float((filled.sum() - pres.sum()) / pres.sum() * 100)}

    # 5. Leakage: duplicates across splits
    hashes = np.array([hashlib.md5(raw[i].tobytes()).hexdigest() for i in range(len(raw))])
    split = np.empty(len(m), object)
    for k, v in idx.items():
        split[v] = k
    dup = pd.DataFrame({"h": hashes, "s": split})
    cross = dup.groupby("h")["s"].nunique()
    fn = m["video_path"].str.split("/").str[-1]
    same_name_pairs, near = 0, 0
    for _, g in pd.DataFrame({"fn": fn, "s": split}).groupby("fn"):
        if "test" in set(g.s) and len(set(g.s)) > 1:
            for i in g.index[g.s == "test"]:
                for j in g.index[g.s != "test"]:
                    same_name_pairs += 1
                    near += int(np.abs(raw[i] - raw[j]).mean() < 1e-3)
    R["leakage"] = {"identical_sequences_across_splits": int((cross > 1).sum()),
                    "test_train_pairs_sharing_camera_filename": same_name_pairs,
                    "of_which_near_identical": near,
                    "note": "MVI_xxxx filenames repeat across class folders (camera counter); landmark sequences differ, "
                            "so they are different recordings. Signer IDs are not available in INCLUDE metadata, "
                            "so a signer-independent split cannot be verified."}

    # 6. Legacy checkpoints reproduce the reported numbers? (i.e. not hard-coded)
    rep = json.loads((paths.PROJECT_ROOT / "reports" / "evaluation" / "mandated_models_test_metrics.json").read_text())
    reported = rep["individual_models_test_results"]
    te = idx["test"]
    xt = torch.from_numpy(legacy[te]).to(dev)
    probs, rows = {}, []
    for name, fac in legacy_models(len(classes)).items():
        for s in (42, 123):
            p = paths.PROJECT_ROOT / "checkpoints" / "mandated" / f"{name.lower()}_seed{s}.pth"
            if not p.exists():
                continue
            ck = torch.load(p, map_location=dev, weights_only=False)
            mod = fac().to(dev); mod.load_state_dict(ck["model_state_dict"]); mod.eval()
            with torch.no_grad():
                pr = torch.softmax(mod(xt), 1).cpu().numpy()
            probs[(name, s)] = pr
            rows.append({"model": name, "seed": s, "best_epoch": ck["best_epoch"],
                         "test_acc_recomputed": float(accuracy_score(y[te], pr.argmax(1))),
                         "reported": reported[name]["test_accuracy"] if reported[name]["selected_seed"] == s else None})
    R["legacy_checkpoint_reproduction"] = rows
    R["legacy_numbers_reproduce"] = all(abs(r["test_acc_recomputed"] - r["reported"]) < 6e-5
                                        for r in rows if r["reported"] is not None)

    # 7. Legacy ensemble: fixed 0.40/0.30/0.30 weights, members not chosen on validation
    if all(k in probs for k in [("CNN_BiLSTM", 42), ("BiLSTM_Attention", 123), ("TCN_Kinematic", 123)]):
        grid = []
        for wa in np.arange(0, 1.01, 0.1):
            for wb in np.arange(0, 1.01 - wa, 0.1):
                e = wa * probs[("CNN_BiLSTM", 42)] + wb * probs[("BiLSTM_Attention", 123)] + (1 - wa - wb) * probs[("TCN_Kinematic", 123)]
                grid.append((round(float(accuracy_score(y[te], e.argmax(1))), 4), round(wa, 1), round(wb, 1)))
        grid.sort(reverse=True)
        R["legacy_ensemble"] = {"weights_used": [0.4, 0.3, 0.3], "selected_on": "nothing (hard-coded in script)",
                                "members_by_validation_rank": "includes TCN (5th of 6 by validation F1) but not "
                                                              "the 2 best validation models (LSTM_Attention, Standard_LSTM)",
                                "test_acc_best_grid_weighting": grid[0][0], "grid_size": len(grid),
                                "rank_of_used_weights_on_test": next(i for i, g in enumerate(grid) if g[1:] == (0.4, 0.3))}

    # 8. Under-training / over-fitting evidence from legacy histories
    hist = {}
    for fp in sorted((paths.PROJECT_ROOT / "reports" / "training").glob("history_mandated_*_seed*.csv")):
        h = pd.read_csv(fp)
        best = int(h.loc[h["val_loss"].idxmin(), "epoch"])
        hist[fp.stem.replace("history_mandated_", "")] = {"epochs": int(h.epoch.max()), "best_epoch": best,
                                                           "final_train_acc": float(h.train_acc.iloc[-1]),
                                                           "final_val_acc": float(h.val_accuracy.iloc[-1])}
    R["legacy_training_dynamics"] = {"runs": hist,
                                     "runs_with_best_epoch_in_last_5": sum(v["best_epoch"] > v["epochs"] - 5 for v in hist.values()),
                                     "total_runs": len(hist)}

    out = paths.reports_dir("audit") / "phase1_integrity_audit.json"
    out.write_text(json.dumps(R, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in R.items() if k != "legacy_training_dynamics"}, indent=2, default=str))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
