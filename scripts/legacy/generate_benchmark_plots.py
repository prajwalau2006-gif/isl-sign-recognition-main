"""
Generates publication-quality benchmark plots and figures for Phase 1 report.
"""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
train_dir = os.path.join(workspace, "reports", "training")
eval_dir = os.path.join(workspace, "reports", "evaluation")
plot_dir = os.path.join(workspace, "reports", "plots")
os.makedirs(plot_dir, exist_ok=True)

models = ["MLP", "LSTM", "LSTM_Attention", "BiLSTM_Attention", "CNN_BiLSTM", "Transformer", "TCN"]
colors = {
    "MLP": "#7f7f7f",
    "LSTM": "#d62728",
    "LSTM_Attention": "#ff7f0e",
    "BiLSTM_Attention": "#9467bd",
    "CNN_BiLSTM": "#1f77b4",
    "Transformer": "#8c564b",
    "TCN": "#2ca02c"
}

# 1. Validation Accuracy Curves (Seed 42)
plt.figure(figsize=(10, 6), dpi=300)
for m in models:
    hp = os.path.join(train_dir, f"history_{m.lower()}_seed42.csv")
    if os.path.exists(hp):
        df = pd.read_csv(hp)
        lw = 2.5 if m == "TCN" else 1.6
        ls = "-" if m in ["TCN", "CNN_BiLSTM", "BiLSTM_Attention"] else "--"
        plt.plot(df["epoch"], df["val_accuracy"] * 100, label=f"{m} (Max: {df['val_accuracy'].max()*100:.1f}%)",
                 color=colors.get(m, "#333333"), linewidth=lw, linestyle=ls)

plt.title("Validation Accuracy Across Epochs (M1 - M7 Architectures, Seed 42)", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Epoch", fontsize=11, fontweight='bold')
plt.ylabel("Validation Accuracy (%)", fontsize=11, fontweight='bold')
plt.ylim(0, 75)
plt.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="lower right", fontsize=9.5)
plt.tight_layout()
p1 = os.path.join(plot_dir, "validation_accuracy_curves.png")
plt.savefig(p1)
plt.close()
print(f"Saved: {p1}")

# 2. Validation Loss Curves (Seed 42)
plt.figure(figsize=(10, 6), dpi=300)
for m in models:
    hp = os.path.join(train_dir, f"history_{m.lower()}_seed42.csv")
    if os.path.exists(hp):
        df = pd.read_csv(hp)
        lw = 2.5 if m == "TCN" else 1.6
        ls = "-" if m in ["TCN", "CNN_BiLSTM", "BiLSTM_Attention"] else "--"
        plt.plot(df["epoch"], df["val_loss"], label=f"{m} (Min Loss: {df['val_loss'].min():.2f})",
                 color=colors.get(m, "#333333"), linewidth=lw, linestyle=ls)

plt.title("Validation Cross-Entropy Loss Across Epochs (Seed 42)", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Epoch", fontsize=11, fontweight='bold')
plt.ylabel("Validation Loss", fontsize=11, fontweight='bold')
plt.ylim(1.0, 4.5)
plt.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper right", fontsize=9.5)
plt.tight_layout()
p2 = os.path.join(plot_dir, "validation_loss_curves.png")
plt.savefig(p2)
plt.close()
print(f"Saved: {p2}")

# 3. Model Benchmark Comparison Bar Chart (Mean +- Std Macro F1 & Acc)
summary_path = os.path.join(train_dir, "benchmark_validation_summary.csv")
if os.path.exists(summary_path):
    sdf = pd.read_csv(summary_path).sort_values(by="mean_val_macro_f1", ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    y_pos = np.arange(len(sdf))
    
    # Horizontal bar chart
    bars = ax.barh(y_pos, sdf["mean_val_macro_f1"] * 100, xerr=sdf["std_val_macro_f1"] * 100,
                   color=[colors.get(m, "#333333") for m in sdf["model"]],
                   capsize=5, height=0.6, edgecolor="#333333", alpha=0.9)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sdf["model"], fontsize=11, fontweight='bold')
    ax.set_xlabel("Mean Validation Macro F1 Score (%) [Seeds 42 & 123]", fontsize=11, fontweight='bold')
    ax.set_title("Architectural Comparison: Mean Validation Macro F1 Score (+- Std)", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlim(0, 75)
    
    # Add data labels
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 2.5, bar.get_y() + bar.get_height()/2, f"{w:.1f}%",
                va='center', ha='left', fontsize=10, fontweight='bold')
        
    plt.tight_layout()
    p3 = os.path.join(plot_dir, "architecture_macro_f1_comparison.png")
    plt.savefig(p3)
    plt.close()
    print(f"Saved: {p3}")

# 4. Final Test Performance Breakdown for TCN
test_metrics_path = os.path.join(eval_dir, "final_test_metrics.json")
if os.path.exists(test_metrics_path):
    with open(test_metrics_path) as f:
        tm = json.load(f)
        
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    metric_names = ["Top-1 Accuracy", "Top-5 Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"]
    metric_vals = [
        tm["accuracy"] * 100,
        tm["top5_accuracy"] * 100,
        tm["precision_macro"] * 100,
        tm["recall_macro"] * 100,
        tm["f1_macro"] * 100,
        tm["f1_weighted"] * 100
    ]
    bar_colors = ["#2ca02c", "#1f77b4", "#9467bd", "#ff7f0e", "#d62728", "#17becf"]
    
    bars = ax.bar(metric_names, metric_vals, color=bar_colors, edgecolor="#222222", width=0.55)
    ax.set_ylabel("Score (%)", fontsize=11, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.set_title("Held-Out Test Set Performance: Winning TCN Architecture (816 Test Videos)", fontsize=12, fontweight='bold', pad=12)
    plt.xticks(rotation=20, ha='right', fontsize=10, fontweight='bold')
    
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%",
                ha='center', va='bottom', fontsize=10, fontweight='bold')
        
    plt.tight_layout()
    p4 = os.path.join(plot_dir, "tcn_test_metrics_breakdown.png")
    plt.savefig(p4)
    plt.close()
    print(f"Saved: {p4}")

print("All benchmark plots generated successfully!")
