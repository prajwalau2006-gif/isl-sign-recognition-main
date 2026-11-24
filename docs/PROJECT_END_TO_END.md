# Real-Time and Continuous Sign Language Recognition — End-to-End Project Documentation

RV College of Engineering · Experiential Learning, III Semester · ANN & DL
**Phase 1 status:** complete (audited and corrected, 2026-11-22) · **Phase 2:** implemented and evaluated (`docs/PHASE2_TECHNICAL_REPORT.md`)

---

## 1. Problem and objectives

People who do not know sign language cannot easily communicate with sign-language users. The project builds a deep-learning system that recognises Indian Sign Language (ISL) signs from video and converts them to text, and finally runs live from a webcam.

Objectives (from the proposal):
1. Extract spatial features from sign-language frames (CNN).
2. Model temporal movement (LSTM / BiLSTM).
3. Use attention to focus on informative frames.
4. Compare the models and integrate the best approach into a webcam-based recognition system *(Phase 2)*.

Phase 1 covers objectives 1–3 and the comparison part of objective 4: dataset → features → models → training → evaluation.

---

## 2. Dataset — INCLUDE (AI4Bharat)

| Property | Value |
|---|---|
| Source | INCLUDE, Sridhar et al., ACM Multimedia 2020 (AI4Bharat / IIT Madras) |
| Working benchmark | 4,257 videos · 262 word classes · 15 categories (Adjectives, Animals, Clothes, Colours, Days & Time, Electronics, Greetings, Home, Jobs, Means of Transportation, People, Places, Pronouns, Seasons, Society) |
| Differences from the official release | 33 metadata/folder label conflicts resolved to the folder label (flagged); 27 unassigned `Extra/` videos excluded (`docs/DATASET_GOVERNANCE.md`) |
| Clip length | ≈ 63 frames on average (≈ 2.5 s), range 39–123 |
| Videos per class (train+val) | min 3 · median 13 · max 17 → small-data, long-tail |
| Splits | **test 816 (locked)**, train 2,899, validation 542 (stratified 15 % of the development pool, seed 2026; `data/manifests/split_v2.csv`) |
| Storage | 44 raw ZIPs (52.85 GB) in `dataset/raw/` — read-only; extracted videos in `ISL_Sign_Recognition/dataset/extracted/` on Drive |

Signer IDs are not available, so the split is random rather than signer-independent (see Limitations).

---

## 3. Pipeline overview

```
INCLUDE videos (.MOV, Drive)
  │  MediaPipe HandLandmarker · 2 hands · conf 0.3 · 48 uniformly sampled frames
  │  full-frame detection, central-crop fallback · left/right slot by handedness
  ▼
Raw landmarks  (4257, 48, 2, 21, 3) + presence flags (4257, 48, 2)
  │  stored as 426 NPZ batches on Drive → data/features_48_flattened.npy (4257, 48, 128)
  ▼
Gap filling (interior hand-detection gaps ≤ 6 frames interpolated)
  ▼
[training only] GPU augmentation on raw landmarks
  rotation ±10° · scale 0.9–1.1 · shift ±5 % · jitter · temporal speed/offset · hand dropout
  ▼
FeatureBuilderV2 → 377-D per frame, z-scored with TRAIN-ONLY statistics
  ▼
Model zoo (9 architectures, identical width/head/dropout)
  ▼
Validation-based selection (macro-F1) → single locked test evaluation → ensemble (validation-chosen)
```

### 3.1 Why landmarks instead of pixel CNNs
The proposal's methodology describes CNN features from frames. A pixel-level 2-D/3-D CNN was evaluated and rejected (`docs/FINAL_WORKFLOW_DECISION.md`): with about 13 training videos per class it overfits badly, it does not fit comfortably in the 4 GB RTX 2050, and it would be too slow for real-time webcam use. Instead, MediaPipe gives 21 3-D keypoints per hand, which capture *hand shape, position and appearance* (the proposal's stated CNN goals) in a compact, background-independent form. The CNN models in the comparison then learn local spatio-temporal patterns over these per-frame feature vectors. Srivastava et al. (2024), cited in the proposal, use the same landmark approach for real-time ISL.

### 3.2 v2 features (377 dimensions per frame)

| Block | Dims | Meaning |
|---|---:|---|
| Wrist position (L, R) | 6 | Where each hand is, relative to the image centre |
| Handshape (L, R) | 120 | 20 joints relative to the wrist, divided by hand size (wrist→middle-finger base). Invariant to position and distance from the camera |
| Bone directions (L, R) | 120 | Unit vectors of the 20 bones per hand (finger orientation) |
| Wrist velocity (L, R) | 6 | Hand movement, only where the hand is present in both frames |
| Handshape velocity (L, R) | 120 | Finger articulation change, masked the same way |
| Inter-hand vector | 3 | Right wrist − left wrist (when both are visible) |
| Presence flags | 2 | Hand detected (L, R) |

Features of an absent hand are exactly 0 after standardisation. The fitted builder (means/stds) is saved inside every checkpoint and reused unchanged at inference.

### 3.3 Models

| Model | Frontend | Temporal encoder | Pooling |
|---|---|---|---|
| MLP (ANN baseline) | 2-layer per-frame MLP | – | mean + max |
| CNN | 4 residual 1-D conv blocks (k=5) | – | mean + max |
| LSTM | linear projection | 2-layer LSTM | last + mean |
| BiLSTM | linear projection | 2-layer BiLSTM | mean + max |
| LSTM + Attention | linear projection | 2-layer LSTM | additive attention |
| BiLSTM + Attention | linear projection | 2-layer BiLSTM | additive attention |
| CNN-LSTM | 2 conv blocks | 2-layer LSTM | last + mean |
| CNN-BiLSTM | 2 conv blocks | 2-layer BiLSTM | mean + max |
| CNN-BiLSTM + Attention (proposal's full model) | 2 conv blocks | 2-layer BiLSTM | additive attention |

All use hidden width 256, dropout 0.3, and a LayerNorm → Dropout → Linear(262) head.

### 3.4 Training protocol
AdamW (lr 1e-3, weight decay 0.05) · 5-epoch warmup then cosine decay to 1e-5 · up to 150 epochs · batch 64 · label-smoothing cross-entropy (0.1) · gradient clip 1.0 · early stopping (patience 40) on validation macro-F1 · seeds 42, 123, 2026 · all data held on the GPU (≈ 100 MB).

### 3.5 Evaluation protocol
- The test split is read only by `scripts/evaluate_v2.py`, after training, once per checkpoint.
- Reported: accuracy, top-5, macro precision/recall/F1, weighted F1, as mean ± std over 3 seeds, plus batch-1 latency.
- Ensemble: greedy forward selection of models on **validation** macro-F1 with equal weights, evaluated once on test.

---

## 4. Phase 1 history (what happened)

| Stage | What was done |
|---|---|
| Colab era (`ISL_Sign_Recognition/`) | Dataset inspection, label-conflict audit, MediaPipe extraction at 16/32/48 frames, first MLP/LSTM/BiLSTM models. Final Colab master evaluation (48 frames): 50.5 % test accuracy (`ISL_Sign_Recognition/audit/master_evaluation/final_test_metrics.csv`). |
| Antigravity workspace, Stages 0–4 (2026-11-20) | Canonical manifest, governance docs, a 374-D "kinematic" cache (joints + bones + velocity), 5 required models + TCN, MLflow logging. Reported 80.9–83.5 % single-model and 86.0 % ensemble test accuracy. |
| **Audit (2026-11-22)** | Full recheck (`docs/PHASE1_AUDIT_AND_CORRECTIONS.md`). Numbers were genuine (checkpoints reproduce them), but the features, augmentation, training length, ensemble selection and repository reproducibility were flawed. |
| **v2 correction (2026-11-22)** | New features, real augmentation, a proposal-aligned 9-model zoo, a longer validation-selected schedule, 3 seeds, an ablation study, a validation-chosen ensemble, and a fully reproducible repo. |

---

## 5. Results

All numbers are on the **locked 816-video test split**, read only after models, seeds and ensemble members were chosen on validation data. Full tables: `reports/v2/PHASE1_RESULTS.md`. Figures: `reports/v2/plots/`.

### Model comparison (corrected v2 pipeline, mean ± std over 3 seeds)

| Model | Test accuracy % | Macro-F1 | Top-5 % | CPU ms / sequence | Legacy test accuracy % (mean of 2 seeds) |
|---|---:|---:|---:|---:|---:|
| MLP (ANN baseline) | 93.59 ± 0.15 | 0.935 | 98.20 | 3.6 | 56.92 (Hierarchical MLP) |
| **CNN** | **94.65 ± 0.71** | **0.949** | 98.45 | 10.3 | 71.57 (TCN) |
| LSTM | 93.75 ± 0.46 | 0.936 | 97.92 | 11.1 | 83.33 |
| BiLSTM | 93.75 ± 1.11 | 0.941 | 98.16 | 14.2 | – |
| LSTM + Attention | 92.89 ± 0.46 | 0.931 | 97.96 | 12.4 | 82.90 |
| BiLSTM + Attention | 93.71 ± 0.65 | 0.938 | 98.04 | 15.2 | 82.17 |
| CNN-LSTM | 93.22 ± 0.67 | 0.931 | 98.04 | 15.0 | – |
| CNN-BiLSTM | 93.83 ± 0.31 | 0.943 | 98.24 | 17.5 | – |
| CNN-BiLSTM + Attention | 93.18 ± 0.32 | 0.928 | 98.04 | 19.6 | 78.43 (legacy "CNN_BiLSTM", had attention) |
| **Ensemble** (validation-selected: MLP + CNN-LSTM) | **95.34** | **0.956** | 98.41 | – | 86.03 (fixed 0.4/0.3/0.3 weights) |

### Ablation: what each correction contributed (same architectures, seeds, split)

| Step | BiLSTM + Attention | CNN-BiLSTM + Attention |
|---|---:|---:|
| A0 original pipeline (legacy 374-D features, no augmentation, 40 epochs) | 74.10 ± 1.80 | 83.05 ± 0.32 |
| A1 + corrected v2 features | 94.00 ± 0.17 | 92.20 ± 0.06 |
| A2 + training augmentation | 93.46 ± 0.35 | 92.69 ± 0.64 |
| A3 + longer schedule, weight decay, macro-F1 selection (final) | 93.71 ± 0.65 | 93.18 ± 0.32 |

### Key findings
1. **The feature correction is the decisive fix:** +19.9 pp (BiLSTM+Attention) and +9.2 pp (CNN-BiLSTM+Attention) with nothing else changed. Separating hand *position* from hand *shape*, removing velocity spikes, filling short gaps and standardising features turned a position-sensitive input into a representation that generalises.
2. **Augmentation and the longer schedule did not change test accuracy beyond seed noise** (−0.5 to +1.0 pp). They were kept because they improved *validation* macro-F1 for both models (A3 0.937 / 0.938 vs A1 0.930 / 0.917), the declared selection criterion, and because augmentation (rotation, scale, shift, dropped detections) targets the camera variation expected in the Phase 2 webcam setting. Whether it actually helps there is a hypothesis for Phase 2, not a measured result.
3. **With good features, architecture matters little on this isolated-sign task.** Eight of nine models fall within ±0.9 pp of each other; seed-to-seed spread is 0.15–1.1 pp, and one test video is 0.12 pp. The **CNN** has the best mean test accuracy (94.65 %) and the best mean validation F1, so it is the validation-chosen single model. The proposal's full CNN-BiLSTM+Attention reaches 93.2 %. Attention does not add accuracy here, though it remains useful in Phase 2 for showing which frames drove a prediction.
4. **Validation-selected ensemble: 95.34 %** test accuracy and 0.956 macro-F1 (legacy: 86.03 %, with hand-picked weights). A 3-seed ensemble of the CNN reaches 95.47 %.
5. **Every model is real-time capable:** 3.6–19.6 ms per 48-frame sequence on the CPU at batch size 1.
6. **Remaining errors** cluster in *Home* (84 %) and *Clothes* (85 %), and in visually or semantically close sign pairs (Dress↔Clothing, Good evening↔Good morning, Kitchen↔Bathroom).
7. **Caveat:** INCLUDE has no signer IDs, so the split is random, and repetitions by the same signer may sit in both train and test. Absolute accuracy is therefore likely optimistic for *unseen* signers. This affects the legacy and v2 numbers equally, and Phase 2 will measure new signers.

Note on the before/after rows: for MLP and CNN, the architecture also changed (legacy hierarchical MLP / causal TCN vs v2 models), so those deltas mix feature and architecture effects. The ablation above isolates the feature effect on fixed architectures.

### Reproducibility evidence
| Check | Result | Evidence |
|---|---|---|
| Drive NPZ batches → landmark cache | bit-identical (426 batches, 4,257 paths match) | `reports/audit/phase1_integrity_audit.json` |
| Repo extractor (`src/extraction/hand_landmarks.py`, MediaPipe 0.10.21) vs training landmarks, 24 videos (all 15 categories) | 98.5 % presence-flag agreement, median coordinate difference 6×10⁻⁵ (≈ 0.1 px); not bit-identical, probably due to the different OS / video decoder (Windows vs Colab Linux) | `reports/audit/landmark_parity.json` |
| Do trained models predict the same on re-extracted landmarks? | 98.3 % identical predictions (27 checkpoints × 24 videos) | `reports/audit/parity_prediction_check.json` |
| Same seed trained twice | bit-identical weights and validation curves | `reports/audit/determinism_check.json` |
| Data files | SHA-256 verified; two copies (shared Drive + private GitHub Release `data-v1`) | `data/manifests/data_checksums.json`, `scripts/verify_data.py`, `scripts/fetch_data.py` |
| Legacy checkpoints | reproduce the originally reported numbers exactly | audit JSON |


---

## 5b. Phase 2: real-time system (summary)

Phase 2 turns the Phase 1 models into **SignBridge**, a FastAPI + React web app:

* live webcam recognition in sign-by-sign or continuous mode;
* sentence and speech output, plus two-way conversation (text/speech → signs performed by a human avatar);
* few-shot **Teach a sign**, calibrated "not sure" rejection, explanations, signer guidance;
* video upload, insights and dictionary.

The full write-up is `docs/PHASE2_TECHNICAL_REPORT.md`; how to run it is `docs/PHASE2_USER_GUIDE.md`.

The live model is now **v3**: hand features relative to the signer's **body** (MediaPipe pose; origin at the shoulder midpoint, unit = shoulder width). The pose comes from the AI4Bharat keypoints on Drive, so no videos were re-extracted. All six retrained models improved by 1.5–2.6 pp: CNN 96.7 %, ensemble 96.45 %.

| Phase 2 evaluation (v3; v2 in brackets) | Result |
|---|---|
| Live bundle on INCLUDE test / accuracy on accepted signs | 96.4 % / 98.1 % (95.0 % / 97.4 %) |
| Continuous test streams, sign-by-sign mode with pauses | sign error rate 11.7 % (16.7 %) |
| Continuous test streams, sliding decoder, no pauses | sign error rate 12.9 % (15.4 %) |
| Teach a never-seen sign (1 / 3 / 5 examples, 50-way) | 82.9 / 92.0 / 93.9 % (77.8 / 89.3 / 92.1 %) |
| Unknown words from new signers rejected | 94.8 % (63.6 %) |
| Known words from new signers (CC BY web videos) | ≈ 0–1 % (4.8 %): does not generalise yet; see `docs/KNOWN_ISSUES_AND_SOLUTIONS.md` |

## 6. Reproducibility

See `docs/REPRODUCIBILITY_GUIDE.md`. In short:

```powershell
pip install -r requirements.txt            # after installing CUDA PyTorch
python -m pytest tests -q
python scripts/reproduce_all.py --quick    # 2-minute sanity run
python scripts/reproduce_all.py            # full retrain + evaluation + report
```

## 7. Repository map

```
configs/phase1_v2.yaml        all v2 hyper-parameters (read by train_v2.py)
data/manifests/               canonical_manifest.csv, split_v2.csv   (landmark .npy cache: Drive only)
src/paths.py                  relative path resolution (ISL_DATA_DIR override)
src/data/features_v2.py       gap filling, FeatureBuilderV2, legacy 374-D port
src/data/splits.py            manifest, labels, persisted split
src/augmentation/torch_aug.py GPU landmark augmentation
src/models/sequence_models.py v2 model zoo
src/models/*.py (others)      legacy architectures (kept for the audit)
scripts/train_v2.py           resumable trainer
scripts/evaluate_v2.py        locked-test evaluation + ensemble
scripts/build_phase1_report.py tables & figures
scripts/audit_phase1_integrity.py  scripted audit of the original pipeline
scripts/reproduce_all.py      one-command reproduction
scripts/legacy/               original Stage-4 scripts (paths fixed, superseded)
reports/v2/                   v2 results, per-run histories, plots
reports/audit/                audit evidence
docs/                         this document, audit, reproducibility, Phase 2 plan
tests/                        unit tests
```

## 8. Limitations

1. **No signer-independent evaluation inside INCLUDE.** INCLUDE metadata has no signer IDs. Phase 2 measured new signers on web videos: known-word accuracy collapses to about 0–5 % (v2 and v3), so the INCLUDE number reflects seen-signer performance. Causes and solutions: `docs/KNOWN_ISSUES_AND_SOLUTIONS.md`.
2. **No face landmarks.** v3 adds body pose (hands relative to the shoulders, nose and elbows), but facial expressions and mouthing are not modelled.
3. **Continuous recognition** is evaluated on concatenated isolated clips (Phase 2). Natural sentences from a new signer (ISLVT) are not yet recognised.
4. **Small data:** 3–17 training videos per class, so per-class metrics for rare classes are noisy.
5. **Landmark quality bound:** about 11 % of frames have no detected hand. Results depend on MediaPipe.

## 9. References
See the proposal deck reference list and `docs/RESEARCH_REFERENCES.md`, `docs/LITERATURE_REVIEW.md`.
