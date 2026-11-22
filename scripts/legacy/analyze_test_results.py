"""
Analyzes test predictions, per-class metrics, confusion pairs, and category breakdowns.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import json
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
manifest_path = os.path.join(workspace, "data", "manifests", "canonical_manifest.csv")
seq_path = os.path.join(workspace, "data", "features_48_flattened.npy")
ckpt_path = os.path.join(workspace, "checkpoints", "benchmarks", "tcn_seed42.pth")
eval_dir = os.path.join(workspace, "reports", "evaluation")
os.makedirs(eval_dir, exist_ok=True)

# 1. Load manifest and sequences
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

# 2. Load model
from src.models.tcn import ISL_TCN
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ISL_TCN(input_dim=128, num_channels=[128, 128, 128], num_classes=len(classes)).to(device)
state = torch.load(ckpt_path, map_location=device)
model.load_state_dict(state["model_state_dict"])
model.eval()

# 3. Predict
with torch.no_grad():
    logits = model(X_test.to(device))
    preds = logits.argmax(dim=1).cpu().numpy()
    probs = torch.softmax(logits, dim=1).cpu().numpy()

test_manifest["pred_class_id"] = preds
test_manifest["pred_label"] = encoder.inverse_transform(preds)
test_manifest["correct"] = (test_manifest["label"] == test_manifest["pred_label"])

# 4. Per-Class Analysis
class_df = test_manifest.groupby("label").agg(
    total_test_samples=("correct", "count"),
    correct_samples=("correct", "sum")
).reset_index()
class_df["accuracy"] = class_df["correct_samples"] / class_df["total_test_samples"]
class_df = class_df.sort_values(by=["accuracy", "total_test_samples"], ascending=[False, False])
class_df.to_csv(os.path.join(eval_dir, "per_class_test_results.csv"), index=False)

top_10 = class_df.head(10).to_dict(orient="records")
bottom_10 = class_df.tail(10).to_dict(orient="records")

# 5. Category-Level Breakdown
cat_df = test_manifest.groupby("category").agg(
    total_test_videos=("correct", "count"),
    correct_predictions=("correct", "sum")
).reset_index()
cat_df["category_accuracy"] = (cat_df["correct_predictions"] / cat_df["total_test_videos"]).round(4)
cat_df = cat_df.sort_values(by="category_accuracy", ascending=False)
cat_df.to_csv(os.path.join(eval_dir, "category_test_performance.csv"), index=False)

# 6. Top Confused Sign Pairs
misclassified = test_manifest[~test_manifest["correct"]]
confusion_pairs = misclassified.groupby(["label", "pred_label"]).size().reset_index(name="count")
confusion_pairs = confusion_pairs.sort_values(by="count", ascending=False).head(15)

summary = {
    "total_test_videos": len(test_manifest),
    "total_correct": int(test_manifest["correct"].sum()),
    "overall_accuracy": round(float(test_manifest["correct"].mean()), 4),
    "top_performing_classes": top_10,
    "most_challenging_classes": bottom_10,
    "category_performance": cat_df.to_dict(orient="records"),
    "top_confused_pairs": confusion_pairs.to_dict(orient="records")
}

with open(os.path.join(eval_dir, "test_error_analysis.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("Error analysis completed successfully!")
print(f"Overall Test Accuracy: {summary['overall_accuracy']*100:.2f}% ({summary['total_correct']}/{summary['total_test_videos']})")
print("\nTop 5 Categories by Accuracy:")
for c in cat_df.head(5).itertuples():
    print(f"  - {c.category}: {c.category_accuracy*100:.1f}% ({c.correct_predictions}/{c.total_test_videos})")
