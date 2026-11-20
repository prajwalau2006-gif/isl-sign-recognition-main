# PROJECT FILE AUDIT
## Indian Sign Language Recognition — ISL_Antigravity_Workspace
**Date:** 2026-11-20 | **Stage:** 0–1 | **Auditor:** Antigravity Deep Learning Engineer

---

## 1. WORKSPACE STRUCTURE

### Active Project Workspace
```
D:\G Cache\My Drive\ISL_Antigravity_Workspace\     ← NEW project root (this session)
    dataset\
        raw\        ← 44 ZIP archives (52.85 GB) — READ-ONLY
        extracted\  ← EMPTY (videos not yet extracted here)
```

### Pre-existing Project Storage in Google Drive
```
D:\G Cache\My Drive\ISL_Sign_Recognition\           ← Previous Colab project (PRESERVE)
    audit\                   ← Previous evaluation results, manifests, confusion matrices
    AI4Bharat_Experiments\   ← AI4Bharat format keypoints + 3 Keras models
    models\                  ← 16 PyTorch .pth checkpoints
    features\                ← Extracted NPZ feature batches (16, 32, 48 frames)
    dataset\
        raw\     ← Duplicate ZIP copies (same archives, different location)
        extracted\ ← ACTUAL EXTRACTED VIDEO FILES (source of previous work)

D:\G Cache\My Drive\ISL_Project_Inspection\         ← Code inspection artifacts
    complete_file_inventory.csv
    master_source_extraction\   ← Extracted Colab notebook source code
    final_implementation\       ← Implementation analysis

D:\G Cache\My Drive\ANN&DL\                          ← Course files
    ANN draft.docx              ← Previous project report (read)
    2411.04517v1.pdf            ← Research paper
    s41598-024-78319-0.pdf      ← Research paper (Springer Nature 2024)
    2020-AUTSL-Arxivpaper.pdf   ← AUTSL Turkish SL dataset paper
    Experiential_Learning_Phase-1_Template.pptx ← Assignment template
```

---

## 2. CRITICAL FINDING — EXTRACTED VIDEOS

> [!IMPORTANT]
> The extracted videos from the previous project are located at:
> `D:\G Cache\My Drive\ISL_Sign_Recognition\dataset\extracted\`
>
> The new workspace `extracted\` folder is **empty** because videos were never re-extracted there.
> The 44 ZIP archives in the new workspace `raw\` folder are the same archives as in `ISL_Sign_Recognition\dataset\raw\`.
> **No extraction is needed from scratch.** The existing extracted dataset can be referenced directly for the new project, subject to validation.

---

## 3. RAW DATASET ARCHIVE INVENTORY

| Archive Name | Size (GB) |
|---|---:|
| Adjectives_1of8.zip through 8of8.zip | 9.31 GB total |
| Animals_1of2.zip, 2of2.zip | 2.69 GB |
| Clothes_1of2.zip, 2of2.zip | 2.59 GB |
| Colours_1of2.zip, 2of2.zip | 2.53 GB |
| Days_and_Time_1of3.zip through 3of3.zip | 2.90 GB |
| Electronics_1of2.zip, 2of2.zip | 1.63 GB |
| Greetings_1of2.zip, 2of2.zip | 2.59 GB |
| Home_1of4.zip through 4of4.zip | 4.23 GB |
| Jobs_1of2.zip, 2of2.zip | 2.94 GB |
| Means_of_Transportation_1of2.zip, 2of2.zip | 3.22 GB |
| People_1of5.zip through 5of5.zip | 6.31 GB |
| Places_1of4.zip through 4of4.zip | 4.91 GB |
| Pronouns_1of2.zip, 2of2.zip | 2.20 GB |
| Seasons_1of1.zip | 1.17 GB |
| Society_1of3.zip through 3of3.zip | 3.63 GB |
| **TOTAL** | **52.85 GB** |

**ZIP count:** 44 archives | **Internal structure:** `Category/sign_name/MVI_XXXX.MOV`

---

## 4. PREVIOUSLY EXTRACTED DATA IN ISL_Sign_Recognition

The video files were previously extracted. The extraction manifest shows 4,284 entries covering the working dataset videos. Features in NPZ format already exist for 16, 32, and 48 frame configurations.

---

## 5. FILE-BY-FILE INVENTORY AND ASSESSMENT

### 5.1 Colab Notebook: ISL_Dataset_Inspection.ipynb
**Location:** `ISL_Sign_Recognition/` (Colab, source extracted to ISL_Project_Inspection)
**Status:** COMPLETE — Previously executed
**Purpose:** Complete ISL project pipeline — dataset audit, feature extraction, model training, evaluation

**What it does (239 cells, 237 code cells, 16,457 lines):**
- Mounts Google Drive
- Builds full dataset manifest from ZIP archives
- Resolves label conflicts (folder vs metadata labels)
- Implements MediaPipe Hand Landmarker extraction with crop fallback
- Implements handedness-aware slot assignment (Left=slot 0, Right=slot 1)
- Trains MLP, LSTM, LSTM+Attention, BiLSTM+Attention models
- Evaluates on held-out test set

**Key functions extracted:**
```
save_checkpoint(), transform_crop_landmarks(), detect_hands(), transform_landmarks()
assign_hand_slot(), landmark_distance(), resolve_video_path(), sample_frame_indices()
convert_landmarks(), detect_frame(), checkpoint_path(), checkpoint_is_valid()
save_checkpoint(), ISL_MLP, ISL_LSTM, ISL_Attention_LSTM, ISL_BiLSTM_Attention
```

**Architecture — ISL_BiLSTM_Attention:**
```python
LSTM(input=128, hidden=128, layers=2, bidirectional=True, dropout=0.3)
Attention: Linear(256→128) → Tanh → Linear(128→1) → Softmax
Classifier: Dropout(0.3) → Linear(256→262)
```

**Reusability:** HIGH — Core extraction logic, model definitions, and evaluation pipeline are production-quality and reusable.

**Issues identified:**
1. Colab-specific paths (`/content/gdrive/`) must be replaced with Windows Drive paths
2. Duplicate function definitions across cells (landmark_distance, detect_frame, etc.)
3. No modular Python files — everything in one monolithic notebook
4. No formal configuration system — hyperparameters scattered through cells
5. Missing Holistic/body pose landmarks (hands only)
6. No velocity/motion features
7. No formal augmentation pipeline
8. Training/validation split uses internal re-split (15% of train+val), not the original manifest validation split
9. No MLflow experiment tracking
10. `google.colab` imports will fail on Windows

---

### 5.2 Notebook: ISL_INCLUDE_Master_Evaluation.ipynb
**Status:** COMPLETE — Previously executed (10 cells, 8 code, 1,962 lines)
**Purpose:** Controlled 16/32/48-frame comparison + final 48-frame test evaluation

**Key functions:**
```
load_batch_records(), records_to_arrays(), make_sequence(), BiLSTMAttention
seed_everything(), train_one_run()
```

**Training configuration used:**
- BATCH_SIZE=64, EPOCHS=40, PATIENCE=7, LR=1e-3, WEIGHT_DECAY=1e-4
- VALIDATION_FRACTION=0.15, SEEDS=[42, 123]
- Early stopping on validation loss
- Gradient clipping at 1.0

**Reusability:** HIGH — `BiLSTMAttention`, `train_one_run()`, and `load_batch_records()` are clean and reusable.

---

### 5.3 Working Manifest: full_include_working_manifest.csv
**Location:** `ISL_Sign_Recognition/audit/`
**Status:** VERIFIED — 4,257 rows, confirmed in previous audit
**Columns:** `video_path, category, label, split, metadata_label_conflict`

**Verified split:**
| Split | Count |
|---|---:|
| train | 3,101 |
| validation | 340 |
| test | 816 |
| **Total** | **4,257** |

**Classes:** 262 | **Categories:** 15 | **Duplicate flags:** 33 rows with `metadata_label_conflict=True`

---

### 5.4 Model Checkpoints (ISL_Sign_Recognition/models/)
| Checkpoint | Size | Description |
|---|---|---|
| isl_mlp_baseline.pth | 4.77 MB | MLP baseline (13.11% test) |
| isl_lstm.pth | 1.15 MB | LSTM (22.55% test) |
| isl_lstm_attention.pth | 1.18 MB | LSTM+Attention (22.79% test) |
| isl_bilstm_attention.pth | 2.91 MB | BiLSTM+Attention (37.25% test — 16 frames only) |
| isl_bilstm_attention_weighted.pth | 2.91 MB | Class-weighted BiLSTM+Attention (35.66% test) |
| master_evaluation/bilstm_attention_16frames_seed42.pth | 2.91 MB | 16-frame, seed 42 |
| master_evaluation/bilstm_attention_16frames_seed123.pth | 2.91 MB | 16-frame, seed 123 |
| master_evaluation/bilstm_attention_32frames_seed42.pth | 2.91 MB | 32-frame, seed 42 |
| master_evaluation/bilstm_attention_32frames_seed123.pth | 2.91 MB | 32-frame, seed 123 |
| master_evaluation/bilstm_attention_48frames_seed42.pth | 2.91 MB | 48-frame, seed 42 |
| master_evaluation/bilstm_attention_48frames_seed123.pth | 2.91 MB | 48-frame, seed 123 |
| master_evaluation/FINAL_bilstm_attention_48frames.pth | 2.92 MB | **BEST MODEL — 50.49% test** |
| master_evaluation/bilstm_attention_48frames_aug_seed42.pth | 2.91 MB | With augmentation (seed 42) |
| master_evaluation/bilstm_attention_48frames_aug_seed123.pth | 2.91 MB | With augmentation (seed 123) |

**NOTE:** All 14 checkpoints are intact and can serve as reference baselines. Do NOT delete or overwrite.

---

### 5.5 Feature Batches (ISL_Sign_Recognition/features/)
- `improved_extraction/full_run/batches/`: 16-frame NPZ batches (all 4,257 videos) — VERIFIED
- `frame_comparison_32/batches/`: 32-frame NPZ batches — available
- `frame_comparison_48/batches/`: 48-frame NPZ batches — available

**Feature format per video:** `(n_frames, 2, 21, 3)` + flags `(n_frames, 2)`
- Axis 0: temporal frames (16/32/48)
- Axis 1: hand slot (0=Left, 1=Right)
- Axis 2: 21 MediaPipe Hand landmarks
- Axis 3: (x, y, z) coordinates

**Flattened sequence fed to model:** `(n_frames, 128)` = 126 coords + 2 hand-presence flags

---

### 5.6 AI4Bharat Experiments (ISL_Sign_Recognition/AI4Bharat_Experiments/)
**Status:** Previously run in Colab using AI4Bharat's pipeline
**Feature format:** JSON per video — BlazePose + MediaPipe Hands
  - Keys: `uid, label, pose_x, pose_y, hand1_x, hand1_y, hand2_x, hand2_y, n_frames`
  - Variable-length time axis (not fixed)
  - 2D coordinates only (no Z axis for pose)

**AI4Bharat results on our working benchmark (4,257 videos, 262 classes):**
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| LSTM | 8.25% | 5.16% | 7.51% | 5.25% |
| BiLSTM | 0.86% | 0.22% | 0.89% | 0.28% |
| CNN_LSTM | 10.47% | 7.41% | 9.98% | 7.56% |

> [!WARNING]
> These AI4Bharat results on our benchmark are significantly lower than our BiLSTM+Attention results (50.49%).
> This is consistent with AI4Bharat's own code being designed for their official split and configuration.
> These numbers should NOT be presented as the AI4Bharat paper's official results on INCLUDE.
> The original paper reports higher results on their own experimental setup.

---

### 5.7 Evaluation Results — VERIFIED ACTUAL RESULTS

**All models (16-frame, single run, early previous experiments):**
| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| MLP Baseline | 13.11% | 10.65% |
| LSTM | 22.55% | 18.23% |
| LSTM + Attention | 22.79% | 18.53% |
| BiLSTM + Attention | 37.25% | 33.33% |
| Class-weighted BiLSTM+Attention | 35.66% | — |

**Frame comparison (BiLSTM+Attention, 2 seeds each, internal validation):**
| Frames | Mean Val Accuracy | Std | Mean Val Macro F1 | Std |
|---|---:|---:|---:|---:|
| 16 | 29.52% | 0.52% | 25.49% | 0.23% |
| 32 | 41.05% | 0.65% | 37.08% | 1.07% |
| 48 | 44.74% | 1.17% | 40.90% | 1.49% |

**Final test evaluation (48-frame BiLSTM+Attention):**
| Metric | Value |
|---|---:|
| Test videos | 816 |
| Accuracy | 50.49% |
| Macro Precision | 47.71% |
| Macro Recall | 48.05% |
| Macro F1 | 44.61% |
| Weighted F1 | 48.11% |
| Correct predictions | 412/816 |
| Inference time | ~1.29 ms/video |

---

### 5.8 ANN Draft Report (ANN draft.docx)
**Status:** Read successfully | **Purpose:** Previous project report template for submission
**Key information confirmed from report:**
- Input feature: 128D per frame (126 landmark coords + 2 hand flags)
- Architecture: 2-layer BiLSTM (hidden=128) + learned temporal attention
- Training: AdamW, CrossEntropyLoss, BS=64, max 40 epochs, patience=7
- Seeds: 42 and 123
- 48-frame model selected as best

---

### 5.9 Research Papers in ANN&DL Folder

| File | DOI/Source | Content |
|---|---|---|
| 2411.04517v1.pdf | arXiv:2411.04517 | Sign language recognition (confirmed from metadata) |
| s41598-024-78319-0.pdf | DOI:10.1038/s41598-024-78319-0 | Springer Nature 2024 paper |
| 2020-AUTSL-Arxivpaper.pdf | AUTSL dataset paper | Turkish sign language benchmark |
| Min_Visual_Alignment...pdf | ICCV 2021 | Continuous SLR visual alignment |

---

## 6. SYSTEM ENVIRONMENT (VERIFIED)

| Component | Status |
|---|---|
| Python | 3.14.2 |
| PyTorch | 2.9.1+cpu (**CUDA NOT AVAILABLE in current build**) |
| NVIDIA Driver | 581.86 (CUDA 13.0 capable) |
| GPU | NVIDIA GeForce RTX 2050, 4096 MiB |
| RAM | 23.71 GB total, ~9.8 GB free |
| Disk D: | 149.44 GB used, 114.69 GB free |
| numpy | 2.4.0 |
| pandas | 2.3.3 |
| scikit-learn | 1.9.0 |
| matplotlib | 3.11.0 |
| tqdm | 4.67.1 |
| mediapipe | **NOT INSTALLED** |
| cv2 | **NOT INSTALLED** |
| seaborn | **NOT INSTALLED** |
| mlflow | **NOT INSTALLED** |

> [!CAUTION]
> PyTorch 2.9.1 is installed as CPU-only. The NVIDIA RTX 2050 (CUDA 13.0 driver) is present but
> PyTorch cannot use it. A CUDA-enabled PyTorch build must be installed before GPU training.

---

## 7. COMPONENTS REUSABILITY ASSESSMENT

| Component | Reusability | Action |
|---|---|---|
| `detect_frame()` with crop fallback | ✅ HIGH | Port to `src/feature_extraction/` as Python module |
| `extract_one_video()` | ✅ HIGH | Port with Windows path adaptation |
| `checkpoint_is_valid()` / batch saving | ✅ HIGH | Reuse for resumable extraction |
| `BiLSTMAttention` model | ✅ HIGH | Port to `src/models/bilstm_attention.py` |
| `train_one_run()` | ✅ HIGH | Refactor to config-driven training script |
| `load_batch_records()` | ✅ HIGH | Reuse for feature loading |
| `full_include_working_manifest.csv` | ✅ HIGH | Use as canonical manifest (verify first) |
| Feature batches (16/32/48 frame NPZ) | ✅ HIGH | Reuse — avoid re-extraction |
| Colab mounting code | ❌ OBSOLETE | Replace with Windows path config |
| `google.colab` imports | ❌ OBSOLETE | Remove entirely |
| Monolithic notebook structure | ❌ REDESIGN | Refactor into modular Python src/ |
| Hardcoded paths | ❌ REDESIGN | Move to configs/ |

---

## 8. KEY RISKS IDENTIFIED

1. **PyTorch CPU-only**: Training on 262 classes with 48 frames will be very slow on CPU. GPU build required.
2. **MediaPipe not installed**: Feature re-extraction currently impossible.
3. **Extracted videos**: Currently only accessible from previous project path (`ISL_Sign_Recognition/dataset/extracted/`), not from new workspace `extracted/` folder.
4. **Storage**: Previous feature batches exist in Drive. Re-extraction would be wasteful and storage-heavy.
5. **Split discrepancy**: The previous work used an internal 15% re-split of train+val. The new project should clarify whether to use the manifest's native validation split (340 videos) or the internal split.
6. **AI4Bharat results discrepancy**: AI4Bharat pipeline on our benchmark gave very low results (8–10% accuracy). This requires investigation before claiming comparison.

---
*Generated by Antigravity ISL Project Audit — Stage 0-1*
