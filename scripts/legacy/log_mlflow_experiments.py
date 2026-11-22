"""
MLflow Experiment Tracking and Comparison Module for ISL Recognition.
Logs all hyperparameters, per-epoch learning curves, test metrics,
and model artifacts for the 5 mandated architectures and heterogeneous ensemble.
"""
import os
import sys
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import json
import pandas as pd
import numpy as np

def log_all_experiments_to_mlflow():
    try:
        import mlflow
    except ImportError:
        print("[Error] MLflow is not installed in the Python environment!")
        return False

    workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    tracking_uri = os.path.join(workspace, "experiments", "mlruns").replace(os.sep, "/")
    os.makedirs(tracking_uri, exist_ok=True)
    
    mlflow.set_tracking_uri(f"file:///{tracking_uri}")
    experiment_name = "ISL_Mandated_Architectures_Benchmark"
    mlflow.set_experiment(experiment_name)

    print("=" * 80)
    print(f"LOGGING EXPERIMENTS TO MLFLOW (Tracking URI: {mlflow.get_tracking_uri()})")
    print("=" * 80)

    train_dir = os.path.join(workspace, "reports", "training")
    eval_dir = os.path.join(workspace, "reports", "evaluation")
    ckpt_dir = os.path.join(workspace, "checkpoints", "mandated")
    plot_dir = os.path.join(workspace, "reports", "plots")

    metrics_file = os.path.join(eval_dir, "mandated_models_test_metrics.json")
    with open(metrics_file, "r") as f:
        test_data = json.load(f)

    models_test = test_data["individual_models_test_results"]
    ensemble_test = test_data["heterogeneous_ensemble"]

    models = ["CNN_BiLSTM", "BiLSTM_Attention", "Hierarchical_MLP", "LSTM_Attention", "Standard_LSTM", "TCN_Kinematic"]
    seeds = [42, 123]

    for model_name in models:
        for seed in seeds:
            run_name = f"{model_name}_seed_{seed}"
            print(f"\n[MLflow] Logging run: {run_name}...")
            
            with mlflow.start_run(run_name=run_name):
                # 1. Log Hyperparameters
                mlflow.log_params({
                    "model_architecture": model_name,
                    "seed": seed,
                    "input_dim": 374,
                    "sequence_length": 48,
                    "optimizer": "AdamW",
                    "learning_rate": 1e-3,
                    "weight_decay": 1e-4,
                    "lr_scheduler": "CosineAnnealingLR",
                    "loss_function": "CrossEntropyLoss(label_smoothing=0.1)",
                    "batch_size": 64,
                    "dataset": "INCLUDE_262_Class"
                })

                # 2. Log Training & Validation Histories
                hist_file = os.path.join(train_dir, f"history_mandated_{model_name.lower()}_seed{seed}.csv")
                if os.path.exists(hist_file):
                    df_hist = pd.read_csv(hist_file)
                    for _, row in df_hist.iterrows():
                        ep = int(row["epoch"])
                        mlflow.log_metrics({
                            "train_loss": float(row["train_loss"]),
                            "train_acc": float(row["train_acc"]),
                            "val_loss": float(row["val_loss"]),
                            "val_accuracy": float(row["val_accuracy"]),
                            "val_macro_f1": float(row["val_macro_f1"])
                        }, step=ep)
                    mlflow.log_artifact(hist_file, artifact_path="history")

                # 3. Log Test Metrics if this was the selected seed for test evaluation
                selected_seed = models_test[model_name]["selected_seed"]
                if seed == selected_seed:
                    m = models_test[model_name]
                    mlflow.log_metrics({
                        "test_top1_accuracy": m["test_accuracy"],
                        "test_top5_accuracy": m["top5_accuracy"],
                        "test_macro_precision": m["precision_macro"],
                        "test_macro_recall": m["recall_macro"],
                        "test_macro_f1": m["f1_macro"],
                        "test_weighted_f1": m["f1_weighted"],
                        "inference_latency_ms": m["inference_ms_per_video"]
                    })
                    print(f"  -> Logged official test metrics: Top-1={m['test_accuracy']*100:.2f}%, Top-5={m['top5_accuracy']*100:.2f}%, F1={m['f1_macro']:.4f}")

                # 4. Log Model Checkpoint artifact
                ckpt_path = os.path.join(ckpt_dir, f"{model_name.lower()}_seed{seed}.pth")
                if os.path.exists(ckpt_path):
                    mlflow.log_artifact(ckpt_path, artifact_path="checkpoints")

    # Log Heterogeneous Ensemble
    print(f"\n[MLflow] Logging run: Heterogeneous_Ensemble_Top3...")
    with mlflow.start_run(run_name="Heterogeneous_Ensemble_Top3"):
        mlflow.log_params({
            "model_architecture": "Heterogeneous_Ensemble",
            "components": ", ".join(ensemble_test["ensemble_components"]),
            "input_dim": 374,
            "sequence_length": 48,
            "fusion_method": "Softmax_Probability_Weighted_Averaging",
            "weights": "CNN_BiLSTM:0.40, BiLSTM_Attn:0.30, TCN:0.30"
        })
        mlflow.log_metrics({
            "test_top1_accuracy": ensemble_test["test_accuracy"],
            "test_top5_accuracy": ensemble_test["top5_accuracy"],
            "test_macro_precision": ensemble_test["precision_macro"],
            "test_macro_recall": ensemble_test["recall_macro"],
            "test_macro_f1": ensemble_test["f1_macro"],
            "test_weighted_f1": ensemble_test["f1_weighted"]
        })
        
        # Log ensemble confusion matrix and comparison plot
        cm_path = os.path.join(eval_dir, "mandated_ensemble_confusion_matrix.npy")
        if os.path.exists(cm_path):
            mlflow.log_artifact(cm_path, artifact_path="confusion_matrix")
        plot_path = os.path.join(plot_dir, "mandated_models_accuracy_comparison.png")
        if os.path.exists(plot_path):
            mlflow.log_artifact(plot_path, artifact_path="plots")

    print("\n" + "=" * 80)
    print("ALL RUNS AND ARTIFACTS SUCCESSFULLY LOGGED TO MLFLOW!")
    print(f"To launch the MLflow UI, run: mlflow ui --backend-store-uri {mlflow.get_tracking_uri()}")
    print("=" * 80)
    return True

if __name__ == "__main__":
    log_all_experiments_to_mlflow()
    sys.stdout.flush()
    os._exit(0)
