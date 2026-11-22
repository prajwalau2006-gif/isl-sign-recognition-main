"""
Generates publication plots comparing Phase 1 vs. Advanced Kinematic TCN.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
eval_dir = os.path.join(workspace, "reports", "evaluation")
plot_dir = os.path.join(workspace, "reports", "plots")
os.makedirs(plot_dir, exist_ok=True)

# 1. Category comparison grouped bar chart
cat_csv = os.path.join(eval_dir, "kinematic_category_comparison.csv")
if os.path.exists(cat_csv):
    df = pd.read_csv(cat_csv).sort_values(by="kinematic_accuracy", ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    y = np.arange(len(df))
    height = 0.38
    
    rects1 = ax.barh(y - height/2, df["phase1_accuracy"] * 100, height, label="Phase 1 Baseline TCN (65.44%)", color="#7f7f7f", alpha=0.85, edgecolor="#333333")
    rects2 = ax.barh(y + height/2, df["kinematic_accuracy"] * 100, height, label="Advanced Kinematic TCN (70.96%)", color="#2ca02c", alpha=0.9, edgecolor="#333333")
    
    ax.set_yticks(y)
    ax.set_yticklabels(df["category"], fontsize=10.5, fontweight='bold')
    ax.set_xlabel("Test Accuracy (%) across 816 Held-Out Videos", fontsize=11, fontweight='bold')
    ax.set_title("Per-Category Accuracy Comparison: Phase 1 Baseline vs. Advanced Kinematic TCN", fontsize=13, fontweight='bold', pad=14)
    ax.set_xlim(0, 100)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="lower right", fontsize=10.5)
    
    # Annotate absolute gains
    for i, row in enumerate(df.itertuples()):
        gain = row.absolute_gain * 100
        gain_str = f"+{gain:.1f}%" if gain > 0 else f"{gain:.1f}%"
        color = "#1b5e20" if gain > 0 else "#b71c1c"
        ax.text(max(row.kinematic_accuracy, row.phase1_accuracy) * 100 + 1.2, i, gain_str,
                va='center', ha='left', fontsize=9.5, fontweight='bold', color=color)
        
    plt.tight_layout()
    p1 = os.path.join(plot_dir, "phase1_vs_advanced_category_comparison.png")
    plt.savefig(p1)
    plt.close()
    print(f"Saved: {p1}")

# 2. Overall Evolution Progression Plot
fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
stages = ["Historical Colab Baseline\n(BiLSTM + Attn)", "Phase 1 Baseline\n(TCN 128-D)", "Advanced Kinematic\n(TCN 374-D + Label Smooth)"]
top1_acc = [50.49, 65.44, 70.96]
top5_acc = [None, 88.60, 93.01]

x = np.arange(len(stages))
width = 0.35

rects_top1 = ax.bar(x - width/2, top1_acc, width, label="Top-1 Accuracy (%)", color="#1f77b4", edgecolor="#222222")
rects_top5 = ax.bar(x + width/2, [v if v is not None else 0 for v in top5_acc], width, label="Top-5 Accuracy (%)", color="#2ca02c", edgecolor="#222222")

ax.set_ylabel("Held-Out Test Set Accuracy (%)", fontsize=11, fontweight='bold')
ax.set_title("Progression of ISL Recognition Accuracy Across Iterations (816 Test Videos)", fontsize=12, fontweight='bold', pad=12)
ax.set_xticks(x)
ax.set_xticklabels(stages, fontsize=10, fontweight='bold')
ax.set_ylim(0, 108)
ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper left", fontsize=10.5)

for bar in rects_top1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')

for bar in rects_top5:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
p2 = os.path.join(plot_dir, "accuracy_progression_summary.png")
plt.savefig(p2)
plt.close()
print(f"Saved: {p2}")

print("Kinematic comparison plots generated successfully!")
