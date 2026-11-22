# Real-Time and Continuous Indian Sign Language Recognition

RV College of Engineering · Experiential Learning (III Semester) · Artificial Neural Networks & Deep Learning

Recognises **262 Indian Sign Language word signs** (INCLUDE dataset, AI4Bharat) from MediaPipe hand-landmark sequences, and compares the proposal's model families: **MLP, CNN, LSTM, BiLSTM, attention, CNN-LSTM, CNN-BiLSTM, CNN-BiLSTM+Attention**.

| Phase | Status |
|---|---|
| **Phase 1** — dataset → features → training → model comparison | ✅ Complete. Audited and corrected on 2026-11-22 (v2 pipeline) |
| **Phase 2** — real-time webcam recognition, continuous output, Streamlit dashboard | 📝 Proposed: [`docs/PHASE2_RESEARCH_OVERVIEW.md`](docs/PHASE2_RESEARCH_OVERVIEW.md) |

---

## Phase 1 results (corrected v2 pipeline, locked 816-video test set)

| Model | Test accuracy % (mean ± std, 3 seeds) | Macro-F1 | Before (legacy) |
|---|---:|---:|---:|
| MLP | 93.59 ± 0.15 | 0.935 | 56.9 |
| **CNN** (validation-chosen single model) | **94.65 ± 0.71** | **0.949** | 71.6 (TCN) |
| LSTM | 93.75 ± 0.46 | 0.936 | 83.3 |
| BiLSTM | 93.75 ± 1.11 | 0.941 | – |
| LSTM + Attention | 92.89 ± 0.46 | 0.931 | 82.9 |
| BiLSTM + Attention | 93.71 ± 0.65 | 0.938 | 82.2 |
| CNN-LSTM | 93.22 ± 0.67 | 0.931 | – |
| CNN-BiLSTM | 93.83 ± 0.31 | 0.943 | – |
| CNN-BiLSTM + Attention | 93.18 ± 0.32 | 0.928 | 78.4 |
| **Ensemble** (chosen on validation) | **95.34** | **0.956** | 86.0 (hand-picked weights) |

The biggest gain came from fixing the features (ablation: +9 to +20 pp on the same architecture). Results are on a random split; INCLUDE has no signer IDs, so accuracy on unseen signers is likely lower (measured in Phase 2).

![Before vs after](reports/v2/plots/legacy_vs_v2.png)

Full tables, ablation and error analysis: [`reports/v2/PHASE1_RESULTS.md`](reports/v2/PHASE1_RESULTS.md).
What was wrong with the original pipeline and what changed: [`docs/PHASE1_AUDIT_AND_CORRECTIONS.md`](docs/PHASE1_AUDIT_AND_CORRECTIONS.md).

---

## Quick start

```powershell
# 1. Environment (Python 3.10+; tested on 3.14.2 + CUDA 12.6)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 2. Data (two verified copies; pick one)
#    A) copy data/features_48_flattened.npy from the shared Drive folder into data/, then:
python scripts/verify_data.py
#    B) or download the private GitHub Release "data-v1" (needs `gh auth login`):
python scripts/fetch_data.py

# 3. Check, then reproduce
python -m pytest tests -q
python scripts/reproduce_all.py --quick     # ~2 min sanity run
python scripts/reproduce_all.py             # full Phase 1 v2 (~2-3 h on an RTX 2050)
```

Step-by-step guide for teammates: [`docs/REPRODUCIBILITY_GUIDE.md`](docs/REPRODUCIBILITY_GUIDE.md).

## Documentation

| Document | Contents |
|---|---|
| [`docs/PROJECT_END_TO_END.md`](docs/PROJECT_END_TO_END.md) | The whole project: problem, dataset, pipeline, features, models, training, results, limitations |
| [`docs/PHASE1_AUDIT_AND_CORRECTIONS.md`](docs/PHASE1_AUDIT_AND_CORRECTIONS.md) | Stage-by-stage audit of the original pipeline with evidence, and every correction |
| [`reports/v2/PHASE1_RESULTS.md`](reports/v2/PHASE1_RESULTS.md) | Comparison tables, before/after, ablation, error analysis |
| [`docs/REPRODUCIBILITY_GUIDE.md`](docs/REPRODUCIBILITY_GUIDE.md) | Environment, data access, commands, storage rules |
| [`docs/PHASE2_RESEARCH_OVERVIEW.md`](docs/PHASE2_RESEARCH_OVERVIEW.md) | Research and plan for real-time detection and the dashboard |
| `docs/DATASET_*.md`, `docs/FINAL_WORKFLOW_DECISION.md`, `docs/LITERATURE_REVIEW.md` | Dataset governance, design decisions, literature (Stage 0–3) |

## Repository layout

```
configs/phase1_v2.yaml   v2 hyper-parameters        src/data/features_v2.py   v2 feature engineering
data/manifests/          manifest + fixed split     src/augmentation/torch_aug.py  GPU augmentation
scripts/train_v2.py      resumable training         src/models/sequence_models.py  9-model zoo
scripts/evaluate_v2.py   locked-test evaluation     scripts/audit_phase1_integrity.py  audit
scripts/reproduce_all.py one-command pipeline       scripts/legacy/           original Stage-4 scripts
reports/v2/              results, histories, plots  tests/                    unit tests
```

## Data & storage policy

- Raw INCLUDE ZIPs (52.85 GB, `dataset/raw/`) and the previous project folder `ISL_Sign_Recognition/` are **read-only**.
- Training needs only the 105 MB landmark cache; no videos are decoded or extracted onto laptop disks.
- `*.npy`, `*.pth`, prediction caches and MLflow runs are git-ignored. Checkpoints are written atomically.

## Legacy (pre-audit) pipeline

The original Stage-4 benchmark (374-D kinematic features, 40 epochs, fixed-weight ensemble) is kept under `scripts/legacy/` and `reports/evaluation/` for traceability. Its reported numbers (single models 80.9–83.5 %, ensemble 86.0 %) are genuine and reproducible from its checkpoints. See the audit document for why it was replaced.
