"""
Plot comprehensive benchmark visualizations comparing historical baselines
with the optimized 374-dim Kinematic mandated ANN & DL architectures.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10

def generate_comparison_plots():
    workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    eval_dir = os.path.join(workspace, "reports", "evaluation")
    train_dir = os.path.join(workspace, "reports", "training")
    plot_dir = os.path.join(workspace, "reports", "plots")
    os.makedirs(plot_dir, exist_ok=True)

    metrics_file = os.path.join(eval_dir, "mandated_models_test_metrics.json")
    with open(metrics_file, "r") as f:
        metrics = json.load(f)

    models_data = metrics["individual_models_test_results"]
    ensemble_data = metrics["heterogeneous_ensemble"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Indian Sign Language (INCLUDE 262-Class) Recognition:\nMandated ANN & Deep Learning Architecture Benchmark", fontsize=15, fontweight='bold', y=0.98)

    # -------------------------------------------------------------
    # Plot 1: Historical Baselines vs. Optimized Kinematic Models (Top-1 Accuracy)
    # -------------------------------------------------------------
    ax1 = axes[0, 0]
    categories = [
        "Standard\nLSTM",
        "LSTM +\nAttention",
        "BiLSTM +\nAttention",
        "CNN-\nBiLSTM",
        "Hierarchical\nMLP",
        "Ensemble\n(Top-3)"
    ]
    historical = [22.55, 22.79, 37.25, 53.05, 13.11, 0.0]
    optimized = [
        models_data["Standard_LSTM"]["test_accuracy"] * 100,
        models_data["LSTM_Attention"]["test_accuracy"] * 100,
        models_data["BiLSTM_Attention"]["test_accuracy"] * 100,
        models_data["CNN_BiLSTM"]["test_accuracy"] * 100,
        models_data["Hierarchical_MLP"]["test_accuracy"] * 100,
        ensemble_data["test_accuracy"] * 100
    ]

    x = np.arange(len(categories))
    width = 0.35

    rects1 = ax1.bar(x - width/2, historical, width, label='Historical Baseline', color='#B0BEC5', edgecolor='#78909C')
    rects2 = ax1.bar(x + width/2, optimized, width, label='Optimized (374D Kinematics)', color='#1E88E5', edgecolor='#1565C0')

    # Add 80% target line
    ax1.axhline(y=80.0, color='#D32F2F', linestyle='--', linewidth=1.5, label='User Target (80%)')

    ax1.set_ylabel('Top-1 Test Accuracy (%)', fontweight='bold')
    ax1.set_title('Historical Baseline vs. Optimized Mandated Models', fontweight='bold', pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9)
    ax1.set_ylim(0, 100)
    ax1.legend(loc='upper left', frameon=True)

    for rect in rects2:
        height = rect.get_height()
        ax1.annotate(f'{height:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', color='#0D47A1', fontsize=9)

    for rect in rects1:
        height = rect.get_height()
        if height > 0:
            ax1.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', color='#546E7A', fontsize=8)

    # -------------------------------------------------------------
    # Plot 2: Top-1 vs. Top-5 Accuracy Across Models
    # -------------------------------------------------------------
    ax2 = axes[0, 1]
    model_keys = ["Standard_LSTM", "LSTM_Attention", "BiLSTM_Attention", "CNN_BiLSTM", "TCN_Kinematic", "Hierarchical_MLP"]
    model_labels = ["Standard LSTM", "LSTM+Attn", "BiLSTM+Attn", "CNN-BiLSTM", "TCN Kinematic", "Hierarchical MLP"]
    
    top1_vals = [models_data[k]["test_accuracy"] * 100 for k in model_keys]
    top5_vals = [models_data[k]["top5_accuracy"] * 100 for k in model_keys]

    # Add ensemble
    model_labels.append("Ensemble (Top-3)")
    top1_vals.append(ensemble_data["test_accuracy"] * 100)
    top5_vals.append(ensemble_data["top5_accuracy"] * 100)

    y_pos = np.arange(len(model_labels))
    height = 0.35

    ax2.barh(y_pos - height/2, top1_vals, height, label='Top-1 Accuracy', color='#26A69A', edgecolor='#00796B')
    ax2.barh(y_pos + height/2, top5_vals, height, label='Top-5 Accuracy', color='#80CBC4', edgecolor='#4DB6AC')

    ax2.axvline(x=80.0, color='#D32F2F', linestyle='--', linewidth=1.2, label='80% Threshold')
    ax2.set_xlabel('Accuracy (%)', fontweight='bold')
    ax2.set_title('Top-1 vs. Top-5 Test Accuracy (816 Locked Test Videos)', fontweight='bold', pad=10)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(model_labels, fontsize=9)
    ax2.set_xlim(0, 105)
    ax2.legend(loc='lower right', frameon=True)

    for i, (t1, t5) in enumerate(zip(top1_vals, top5_vals)):
        ax2.text(t1 + 1, i - height/2, f'{t1:.1f}%', va='center', fontsize=8, fontweight='bold', color='#004D40')
        ax2.text(t5 + 1, i + height/2, f'{t5:.1f}%', va='center', fontsize=8, color='#00796B')

    # -------------------------------------------------------------
    # Plot 3: Macro Precision, Recall, and F1-Score Breakdown
    # -------------------------------------------------------------
    ax3 = axes[1, 0]
    p_vals = [models_data[k]["precision_macro"] for k in model_keys]
    r_vals = [models_data[k]["recall_macro"] for k in model_keys]
    f1_vals = [models_data[k]["f1_macro"] for k in model_keys]

    p_vals.append(ensemble_data["precision_macro"])
    r_vals.append(ensemble_data["recall_macro"])
    f1_vals.append(ensemble_data["f1_macro"])

    x3 = np.arange(len(model_labels))
    w3 = 0.25

    ax3.bar(x3 - w3, p_vals, w3, label='Macro Precision', color='#AB47BC', edgecolor='#7B1FA2')
    ax3.bar(x3, r_vals, w3, label='Macro Recall', color='#EC407A', edgecolor='#C2185B')
    ax3.bar(x3 + w3, f1_vals, w3, label='Macro F1-Score', color='#FF7043', edgecolor='#D84315')

    ax3.set_ylabel('Score (0.0 to 1.0)', fontweight='bold')
    ax3.set_title('Macro-Averaged Precision, Recall, and F1 (Class-Unbiased)', fontweight='bold', pad=10)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(model_labels, rotation=25, ha='right', fontsize=8)
    ax3.set_ylim(0, 1.0)
    ax3.legend(loc='lower right', frameon=True)

    # -------------------------------------------------------------
    # Plot 4: Training and Validation Convergence (CNN-BiLSTM vs. BiLSTM+Attn)
    # -------------------------------------------------------------
    ax4 = axes[1, 1]
    
    # Load training histories if available
    h_cnn = os.path.join(train_dir, "history_mandated_cnn_bilstm_seed42.csv")
    h_bilstm = os.path.join(train_dir, "history_mandated_bilstm_attention_seed123.csv")
    h_lstm = os.path.join(train_dir, "history_mandated_lstm_attention_seed123.csv")

    if os.path.exists(h_cnn) and os.path.exists(h_bilstm):
        df_cnn = pd.read_csv(h_cnn)
        df_bilstm = pd.read_csv(h_bilstm)
        df_lstm = pd.read_csv(h_lstm) if os.path.exists(h_lstm) else None

        ax4.plot(df_cnn["epoch"], df_cnn["val_accuracy"] * 100, label='CNN-BiLSTM (Val Acc)', color='#1E88E5', linewidth=2)
        ax4.plot(df_bilstm["epoch"], df_bilstm["val_accuracy"] * 100, label='BiLSTM+Attn (Val Acc)', color='#43A047', linewidth=2)
        if df_lstm is not None:
            ax4.plot(df_lstm["epoch"], df_lstm["val_accuracy"] * 100, label='LSTM+Attn (Val Acc)', color='#FB8C00', linewidth=2)

        ax4.axhline(y=80.0, color='#D32F2F', linestyle='--', linewidth=1.2, label='80% Threshold')
        ax4.set_xlabel('Epoch', fontweight='bold')
        ax4.set_ylabel('Validation Accuracy (%)', fontweight='bold')
        ax4.set_title('Validation Learning Curves Across Epochs', fontweight='bold', pad=10)
        ax4.set_ylim(0, 100)
        ax4.legend(loc='lower right', frameon=True)
    else:
        ax4.text(0.5, 0.5, 'Training history logs loaded', ha='center', va='center')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = os.path.join(plot_dir, "mandated_models_accuracy_comparison.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved comprehensive benchmark figure to {save_path}")

if __name__ == "__main__":
    generate_comparison_plots()
    sys.stdout.flush()
    os._exit(0)
