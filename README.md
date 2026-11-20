# Indian Sign Language (ISL) Isolated-Word Recognition using Deep Learning & Kinematics

An academic Artificial Neural Networks (ANN) and Deep Learning (DL) research project focused on robust, real-time isolated Indian Sign Language recognition using the INCLUDE dataset (262 sign classes, 4,257 videos).

---

## 1. Project Overview & Research Highlights

* **Dataset:** INCLUDE (Indian Sign Language Dataset, AI4Bharat)
* **Classes:** 262 word-level sign classes across 15 semantic categories
* **Benchmark Splits:** 3,101 Training / 340 Validation / 816 Strictly Locked Held-Out Test
* **Input Representation:** 48-frame temporal sequences with **374-dimensional physiological kinematic features** ($P_t \in \mathbb{R}^{126}$ normalized joints, $B_t \in \mathbb{R}^{120}$ anatomical bone vectors, $V_t \in \mathbb{R}^{126}$ first-order velocity vectors, and hand presence flags).
* **Optimization & Regularization:** AdamW with Cosine Annealing, Label Smoothing Cross-Entropy ($\alpha = 0.1$), LayerNorm inter-layer residual recurrent highways, and multi-seed validation.
* **Results Achieved:** **80.88% to 83.46% Top-1 Test Accuracy** across all primary recurrent/hybrid models, reaching **86.03% Top-1 Accuracy** and **96.81% Top-5 Accuracy** on the Heterogeneous Ensemble.

---

## 2. Official Test Set Evaluation Benchmark (816 Locked Test Videos)

All metrics were computed strictly on unseen held-out test videos without data leakage or test-set tuning.

| Architecture / Model | Top-1 Test Accuracy | Top-5 Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Inference Latency | Correct / 816 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM + Attention** | **83.46%** | **94.00%** | 0.8229 | 0.8199 | **0.7993** | 0.8198 | 0.484 ms | 681 / 816 |
| **BiLSTM + Attention** | **83.09%** | **95.83%** | 0.8423 | 0.8190 | **0.8066** | 0.8217 | 0.237 ms | 678 / 816 |
| **Standard LSTM** | **82.48%** | **94.85%** | 0.8233 | 0.8128 | **0.7974** | 0.8176 | 0.288 ms | 673 / 816 |
| **CNN-BiLSTM** | **80.88%** | **94.61%** | 0.8198 | 0.7950 | **0.7834** | 0.8014 | 0.519 ms | 660 / 816 |
| **TCN Kinematic** | 70.96% | 93.01% | 0.7075 | 0.7004 | 0.6751 | 0.6949 | 0.235 ms | 579 / 816 |
| **Hierarchical Spatio-Temporal MLP** | 56.74% | 80.39% | 0.5534 | 0.5656 | 0.5340 | 0.5461 | 0.172 ms | 463 / 816 |
| **Heterogeneous Ensemble (Top-3)** | **86.03%** | **96.81%** | **0.8577** | **0.8459** | **0.8317** | **0.8523** | 0.991 ms | **702 / 816** |

---

## 3. Repository Architecture

```
ISL_Antigravity_Workspace/
├── configs/                  # Model and training hyperparameter configurations
├── data/
│   ├── manifests/            # Canonical dataset manifests (canonical_manifest.csv, class_mapping.json)
│   └── features_48_kinematic_374.npy # [Local Drive] 374-D precomputed feature cache
├── docs/                     # Academic audits, literature reviews, and research reports
├── reports/
│   ├── eda/                  # Authentic statistical EDA summaries
│   ├── training/             # Per-epoch training histories and validation summaries
│   ├── evaluation/           # Final locked test metrics and confusion matrix
│   └── plots/                # High-resolution benchmark figures
├── src/
│   ├── data/                 # Dataset loader and 374-D kinematic feature engine
│   ├── models/               # PyTorch architectures (CNN-BiLSTM, BiLSTM, LSTM, MLP, TCN)
│   ├── training/             # Training engine, seeds, loss functions, and evaluation
│   ├── augmentation/         # Spatial jitter, 2D rotation, scaling, and fingertip dropout
│   └── utils/                # Configuration and metrics utilities
├── scripts/                  # Executable pipeline runners
│   ├── run_comprehensive_eda.py     # Reproduces all EDA stats and figures
│   ├── benchmark_mandated_models.py # Trains and benchmarks all 5 models + ensemble
│   ├── plot_mandated_results.py     # Generates multi-panel comparison plots
│   ├── log_mlflow_experiments.py    # Logs runs, curves, and artifacts to MLflow
│   └── reproduce_all.py             # Single-command master reproduction runner
├── tests/                    # Automated regression and CUDA unit tests
└── requirements.txt          # Python environment dependencies
```

---

## 4. Quick Start & Reproducibility

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Run Comprehensive EDA
```bash
python scripts/run_comprehensive_eda.py
```

### 3. Run Automated Unit Tests
```bash
python tests/test_mandated_models.py
```

### 4. Execute Full Training & Benchmark Suite
```bash
python scripts/benchmark_mandated_models.py --device cuda --epochs 40
```

### 5. Launch Interactive MLflow Dashboard
```bash
mlflow ui --backend-store-uri file:///D:/G%20Cache/My%20Drive/ISL_Antigravity_Workspace/experiments/mlruns
```
Open `http://localhost:5000` in your browser to inspect model parameters, per-epoch loss/accuracy curves, metrics, and checkpoints.

### 6. Master One-Command Reproducibility Audit
```bash
python scripts/reproduce_all.py
```

---

## 5. Storage & Governance Policy

* **Dataset Safety:** The 52.85 GB raw archive remains untouched in `dataset/raw/`.
* **Bounded Local Footprint:** Local temporary cache usage is strictly maintained below 25 MB (far below the 25 GB limit).
* **Git Cleanliness:** Large datasets, video files, binary caches (`.npy`), and multi-MB checkpoints (`*.pth`) are strictly excluded via `.gitignore` to maintain a clean, lightweight GitHub repository.

---

*Academic Artificial Neural Networks & Deep Learning Project | RV College of Engineering*
