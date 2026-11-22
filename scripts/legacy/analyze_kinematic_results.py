"""
Analyzes test predictions, category breakdowns, and confusion matrix for TCN_Kinematic.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import json
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from src.models.tcn import ISL_TCN

workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
manifest_path = os.path.join(workspace, "data", "manifests", "canonical_manifest.csv")
seq_path = os.path.join(workspace, "data", "features_48_kinematic_374.npy")
ckpt_path = os.path.join(workspace, "checkpoints", "advanced", "tcn_kinematic_seed123.pth")
eval_dir = os.path.join(workspace, "reports", "evaluation")

manifest = pd.read_csv(manifest_path)
seqs = np.load(seq_path)

encoder = LabelEncoder()
y_all = encoder.fit_transform(manifest["label"].astype(str))
classes = encoder.classes_

test_mask = manifest["split"].eq("test").to_numpy()
test_indices = np.where(test_mask)[0]
test_manifest = manifest.iloc[test_indices].copy().reset_index(drop=True)

X_test = torch.from_numpy(seqs[test_indices])
y_test = y_all[test_indices]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ISL_TCN(input_dim=374, num_channels=[128, 192, 256], num_classes=len(classes), dropout=0.25).to(device)
state = torch.load(ckpt_path, map_location=device)
model.load_state_dict(state["model_state_dict"])
model.eval()

with torch.no_grad():
    logits = model(X_test.to(device))
    preds = logits.argmax(dim=1).cpu().numpy()
    probs = torch.softmax(logits, dim=1).cpu().numpy()

test_manifest["pred_class_id"] = preds
test_manifest["pred_label"] = encoder.inverse_transform(preds)
test_manifest["correct"] = (test_manifest["label"] == test_manifest["pred_label"])

# Category Breakdown
cat_df = test_manifest.groupby("category").agg(
    total_test_videos=("correct", "count"),
    correct_predictions=("correct", "sum")
).reset_index()
cat_df["kinematic_accuracy"] = (cat_df["correct_predictions"] / cat_df["total_test_videos"]).round(4)

# Load previous Phase 1 category results to compare
phase1_cat_path = os.path.join(eval_dir, "category_test_performance.csv")
if os.path.exists(phase1_cat_path):
    p1_df = pd.read_csv(phase1_cat_path)[["category", "category_accuracy"]].rename(columns={"category_accuracy": "phase1_accuracy"})
    cat_df = pd.merge(cat_df, p1_df, on="category", how="left")
    cat_df["absolute_gain"] = (cat_df["kinematic_accuracy"] - cat_df["phase1_accuracy"]).round(4)

cat_df = cat_df.sort_values(by="kinematic_accuracy", ascending=False)
cat_df.to_csv(os.path.join(eval_dir, "kinematic_category_comparison.csv"), index=False)

print("=" * 70)
print("CATEGORY-LEVEL COMPARISON: PHASE 1 vs. ADVANCED KINEMATIC TCN")
print("=" * 70)
print(cat_df.to_string(index=False))

# Per-class results
class_df = test_manifest.groupby("label").agg(
    total_test_samples=("correct", "count"),
    correct_samples=("correct", "sum")
).reset_index()
class_df["accuracy"] = (class_df["correct_samples"] / class_df["total_test_samples"]).round(4)
class_df = class_df.sort_values(by=["accuracy", "total_test_samples"], ascending=[False, False])
class_df.to_csv(os.path.join(eval_dir, "kinematic_per_class_results.csv"), index=False)

# Confused pairs
misclassified = test_manifest[~test_manifest["correct"]]
confusion_pairs = misclassified.groupby(["label", "pred_label"]).size().reset_index(name="count")
confusion_pairs = confusion_pairs.sort_values(by="count", ascending=False).head(15)

summary = {
    "total_test_videos": len(test_manifest),
    "total_correct": int(test_manifest["correct"].sum()),
    "accuracy": round(float(test_manifest["correct"].mean()), 4),
    "top_performing_classes": class_df.head(10).to_dict(orient="records"),
    "most_challenging_classes": class_df.tail(10).to_dict(orient="records"),
    "category_comparison": cat_df.to_dict(orient="records"),
    "top_confused_pairs": confusion_pairs.to_dict(orient="records")
}

with open(os.path.join(eval_dir, "kinematic_test_analysis.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nAnalysis completed and saved to kinematic_category_comparison.csv!")
