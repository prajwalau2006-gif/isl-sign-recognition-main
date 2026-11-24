# Phase 1 Audit & Corrections

**Date:** 2026-11-22 · **Scope:** full recheck of Phase 1, from the dataset to the model comparison, followed by corrections and retraining.
**Evidence:** `reports/audit/phase1_integrity_audit.json` (regenerate with `python scripts/audit_phase1_integrity.py --check-npz`).

---

## 1. Summary

| Question | Answer |
|---|---|
| Were the reported accuracies hard-coded or faked? | **No.** Reloading every saved checkpoint and re-running it on the 816 test videos reproduces each reported test accuracy exactly (e.g. LSTM+Attention 0.8346, BiLSTM+Attention 0.8309, CNN-BiLSTM 0.8088). |
| Was there train/test leakage? | **No direct leakage found.** No identical landmark sequences exist across splits. The 161 test↔train pairs that share a camera filename (`MVI_xxxx`) are different recordings. The test set was never used for training or early stopping. |
| Was the pipeline nonetheless flawed? | **Yes.** The features were un-normalised, the velocity features had artificial spikes, augmentation was never applied, every model was stopped while still improving, the ensemble was hand-picked with fixed weights, and the repository could not be reproduced by teammates (model code was git-ignored, absolute paths everywhere, and the "reproduce" script only re-printed a saved JSON). |
| Result of the corrections | See section 4 and `reports/v2/PHASE1_RESULTS.md`. |

---

## 2. What was checked, stage by stage

### 2.1 Dataset & manifest — ✅ sound
- 4,257 videos, 262 classes, 15 categories. Manifest splits are 3,101 / 340 / 816. Benchmark training re-splits train+validation into 2,899 / 542 (stratified, seed 2026), and the test split stays locked at 816.
- All 262 test classes appear in training. Development videos per class: min 3, median 13, max 17. This is a small-data, long-tail problem.
- 33 metadata/folder label conflicts were resolved in favour of the folder label and flagged (`metadata_label_conflict`).
- **Limitation (unfixable with available metadata):** INCLUDE ships no signer IDs, so we cannot verify whether the test split is *signer-independent*. Reported accuracy is therefore a random-split number. The literature (Sincan & Keles 2020, in the proposal) shows signer-independent accuracy is usually lower. Phase 2 will measure on new signers.

### 2.2 Landmark extraction — ✅ sound
- MediaPipe HandLandmarker, 2 hands, confidence 0.3, 48 uniformly sampled frames, full-frame detection with a central-crop fallback, and left/right slots from MediaPipe handedness. Source: Colab notebook `ISL_INCLUDE_Master_Evaluation.ipynb`, cell "RESUMABLE 32/48-FRAME EXTRACTION".
- **Verified:** the 426 Drive NPZ batches are **bit-identical** to `data/features_48_flattened.npy`, and all 4,257 NPZ `video_path` entries match the manifest row for row.
- Coverage: 89.1 % of frames contain at least one hand, 74.3 % of hand slots are filled, and every video has at least one hand-frame.

### 2.3 Feature engineering (legacy 374-D) — ❌ flawed
The legacy cache `features_48_kinematic_374.npy` = [raw joints 126 + flags 2 + bone vectors 120 + joint velocities 126]. It is confirmed to be an exact function of the landmark cache.

| # | Problem | Evidence | Why it matters |
|---|---|---|---|
| F1 | **No normalisation.** Joints are raw image coordinates in [−0.12, 1.06]. The README's "normalized joints" claim was inaccurate. | `legacy_374_cache.joint_coords_range` | The same handshape gets a different vector depending on where the signer stands and how far they are from the camera. This hurts generalisation, and would hurt the Phase 2 webcam even more. |
| F2 | **Velocity spikes.** Velocity was computed as P(t) − P(t−1) even when the hand was missing (coordinates = 0) in one of the two frames. | max abs velocity 1.06, 99.9th percentile 0.94 (a whole frame width per frame) | Each time MediaPipe drops or regains a hand, the model sees a fake "teleport". |
| F3 | **Short detection gaps left as zeros.** | Interpolating gaps of ≤ 6 frames recovers **+21.4 %** hand slots | 1–3-frame dropouts during fast motion look like the hand vanished. |
| F4 | **No feature scaling.** | `standardised: false` | Blocks with very different numeric ranges were fed to the network unscaled. |

### 2.4 Augmentation — ❌ never used
`src/augmentation/landmark_aug.py` existed, but the benchmark built plain `TensorDataset`s from the precomputed 374-D cache, so **no augmentation was ever applied**. Precomputing the derived features also made consistent augmentation impossible. Evidence of overfitting: final train accuracy reached 91–99.97 % against 57–83 % validation accuracy (gaps of 14–43 percentage points; for example Hierarchical MLP 99.9 % train vs 56.6 % val).

### 2.5 Training protocol — ❌ under-trained
- 40 epochs with cosine decay, and early stopping on validation loss with patience 10. **All 12 runs had their best epoch in the last 5 epochs** (36–40 of 40), so early stopping never triggered and the models were still improving.
- Weight decay was 1e-4 (very light for ~13 videos per class).
- Model selection used validation loss (affected by label smoothing), while the project's own workflow document specifies validation macro-F1.

### 2.6 Evaluation & reporting — ⚠️ partly flawed
- Per-model test numbers: correct and reproducible (see section 1).
- Only the best seed per model was reported, with no spread across seeds. For example, CNN-BiLSTM was 80.9 % on seed 42 but 76.0 % on seed 123.
- **Ensemble:** weights 0.40/0.30/0.30 were hard-coded and not chosen on validation. The members (CNN-BiLSTM, BiLSTM+Attn, TCN) were not the top-3 by validation, even though the README called it "Top-3". The README's ensemble claim was therefore not backed by a declared selection rule.
- The legacy `reproduce_all.py` did not reproduce anything. It loaded the saved metrics JSON and printed it.

### 2.7 Reproducibility — ❌ broken for teammates
- `.gitignore` contained an unanchored `models/` rule, which silently **excluded `src/models/` (all architecture code)** from git. A teammate cloning the repo could not run anything.
- 15 scripts hard-coded `D:\G Cache\My Drive\...` paths.
- `configs/*.yaml` were not read by any training script (stale values: input_dim 128, hidden 128…).
- No script existed to rebuild the feature cache from the Drive NPZ batches.

### 2.8 Proposal alignment — ⚠️ gaps
The proposal asks for a comparison of **CNN, CNN-LSTM, CNN-BiLSTM and Attention-based** models. The legacy suite had no plain CNN (the TCN is a CNN variant but was not presented as one), no CNN-LSTM, and its "CNN-BiLSTM" secretly contained attention pooling, so the attention effect could not be isolated.

---

## 3. Corrections made

| Area | Correction | Code |
|---|---|---|
| Features | **v2 features (377-D):** wrist position (where the hand is) · wrist-relative, hand-size-normalised joints (handshape) · unit bone directions · wrist and handshape velocities **masked unless the hand is present in both frames** · inter-hand vector · presence flags | `src/data/features_v2.py` |
| Features | Interior detection gaps ≤ 6 frames linearly interpolated before feature computation | `fill_short_gaps()` |
| Features | Per-feature z-score with statistics fitted on the **training split only**, stored inside every checkpoint (val/test/live inputs use identical scaling) | `FeatureBuilderV2` |
| Augmentation | Real, GPU-side augmentation on raw landmarks *before* features: rotation ±10°, scale 0.9–1.1, shift ±5 %, joint jitter, temporal speed/offset, random hand-dropout frames. No mirroring (it would swap the meaning of left- and right-hand signs). Training split only. | `src/augmentation/torch_aug.py` |
| Models | One controlled zoo with shared width, dropout and head, covering the proposal exactly: MLP, CNN, LSTM, BiLSTM, LSTM+Attention, BiLSTM+Attention, CNN-LSTM, CNN-BiLSTM, CNN-BiLSTM+Attention. Attention models can return per-frame weights (for the Phase 2 dashboard). All models work with batch size 1 (live inference). | `src/models/sequence_models.py` |
| Training | Up to 150 epochs, 5-epoch warmup + cosine, AdamW with weight decay 0.05, label smoothing 0.1, gradient clipping, early stopping (patience 40) on **validation macro-F1**, 3 seeds | `scripts/train_v2.py`, `configs/phase1_v2.yaml` |
| Splits | The exact original train/val/test split, now persisted to `data/manifests/split_v2.csv` and re-verified on every run (equivalence proven: an old checkpoint gives the identical validation F1 on it) | `src/data/splits.py` |
| Evaluation | Test read once per checkpoint. Mean ± std over seeds. Ensemble members chosen by greedy forward selection on **validation** only. Batch-1 CPU/GPU latency measured. | `scripts/evaluate_v2.py` |
| Evidence | Ablation adding one correction at a time (A0 legacy → A1 features → A2 augmentation → A3 schedule) | `scripts/reproduce_all.py` |
| Reproducibility | `.gitignore` fixed (`/models/`), central relative paths (`src/paths.py`, `ISL_DATA_DIR`), legacy scripts moved to `scripts/legacy/` with paths fixed, cache rebuild script, real one-command reproduction, 21 unit tests, pinned requirements | `src/paths.py`, `scripts/reproduce_all.py`, `tests/` |
| Audit | Every check above is scripted and re-runnable | `scripts/audit_phase1_integrity.py` |
| Extraction | Colab-only MediaPipe extractor ported into the repo with identical settings (MediaPipe 0.10.21, float16 v1 model, VIDEO mode, conf 0.3, crop fallback, slot policy); parity-tested against the training landmarks | `src/extraction/hand_landmarks.py`, `scripts/landmark_parity_test.py`, `scripts/parity_prediction_check.py` |
| Environments | Training env (Python 3.14, `requirements.txt`) + separate MediaPipe env (Python 3.12, exact lock `requirements-rt.txt`) created **outside** the Drive-synced folder (`D:\isl_envs\rt312`) so thousands of package files are not uploaded to Drive | `requirements*.txt` |
| Data distribution | SHA-256 checksums for all data files; two verified copies: shared Drive and a private GitHub Release `data-v1`; `.gitattributes` stops line-ending conversion from changing the CSVs | `scripts/verify_data.py`, `scripts/fetch_data.py`, `data/manifests/data_checksums.json` |
| Determinism | Same seed trained twice gives bit-identical weights (cuDNN deterministic) | `reports/audit/determinism_check.json` |
| Robust exits | Found and isolated a Windows bug: with PyTorch 2.14.1 + cuDNN 9.10, a process that trained cuDNN LSTMs crashes while *exiting* (status 0xC0000409), after all outputs are written. A 15-line repro crashes with cuDNN on and exits cleanly with cuDNN off; `os._exit` and `TerminateProcess` do not avoid it. This once stopped the ablation chain after A0, and also made a passing pytest run report failure. Fixes: `train_v2.py` writes an atomic `COMPLETE.json` marker; `reproduce_all.py` accepts that one exit status only when the step's marker was written during the step; the test step is judged from pytest's JUnit report (`reports/tests/junit.xml`), because the shutdown crash can also hit pytest after all tests have passed. cuDNN stays on, because turning it off would change the numerics and slow training. | `scripts/reproduce_all.py`, `scripts/train_v2.py` |

---

## 4. Results after correction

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

