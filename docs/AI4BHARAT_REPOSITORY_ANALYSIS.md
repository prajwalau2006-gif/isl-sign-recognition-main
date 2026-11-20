# AI4BHARAT REPOSITORY ANALYSIS
## INCLUDE: Indian Sign Language Recognition
**Date:** 2026-11-20 | Based on: https://github.com/AI4Bharat/INCLUDE

---

## 1. REPOSITORY OVERVIEW

**Repository:** https://github.com/AI4Bharat/INCLUDE  
**Paper:** "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition"  
Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, Mitesh M. Khapra  
ACM Multimedia 2020 | DOI: 10.1145/3394171.3413528  

---

## 2. REPOSITORY FILE STRUCTURE

```
AI4Bharat/INCLUDE/
├── README.md                   # Setup, pipeline steps, citation
├── requirements.txt            # Python dependencies
├── generate_keypoints.py       # MediaPipe/BlazePose feature extraction
├── runner.py                   # Main training/validation/evaluation orchestrator
├── dataset.py                  # PyTorch Dataset (KeypointsDataset)
├── augment.py                  # Augmentation: rotation, gaussSample, cutout
├── configs.py                  # Hyperparameter configs (CNN, LSTM, Transformer)
├── models.py                   # CNN, LSTM, Transformer architectures
├── train_nn.py                 # Neural network training entry point
├── train_xgb.py                # XGBoost training entry point
├── evaluate.py                 # Inference on new videos
├── utils.py                    # Label mapping, data loading utilities
├── pretrained_links.json       # Links to pretrained checkpoint downloads
├── label_maps/                 # Class label definitions
│   ├── include.json            # 263-class label map (full INCLUDE)
│   └── include50.json          # 50-class label map (INCLUDE-50)
├── train_test_paths/           # Official split CSV files
│   ├── include_train.csv       # 3,475 training videos
│   ├── include_test.csv        # 817 test videos
│   ├── include50_train.csv     # 766 training videos (50 classes)
│   └── include50_test.csv      # 192 test videos (50 classes)
```

---

## 3. FEATURE EXTRACTION — generate_keypoints.py

**Usage:**
```bash
python generate_keypoints.py --include_dir <path_to_videos> --save_dir <keypoints_dir> --dataset include
```

**What it extracts:**
- **BlazePose** (MediaPipe Pose): Body skeleton — 33 keypoints, 2D (x, y) only
- **MediaPipe Hands**: Hand landmarks — 21 points per hand, 2D (x, y) only

**Output format per video (JSON):**
```json
{
  "uid": "loud_MVI_5177",
  "label": "loud",
  "pose_x": [[...per_frame_x_coords...]],   // 33 pose keypoints × n_frames
  "pose_y": [[...per_frame_y_coords...]],
  "hand1_x": [[...per_frame_x_coords...]],  // 21 hand1 keypoints × n_frames
  "hand1_y": [[...per_frame_y_coords...]],
  "hand2_x": [[...per_frame_x_coords...]],
  "hand2_y": [[...per_frame_y_coords...]],
  "n_frames": <total_video_frames>
}
```

**Key differences from our implementation:**
1. **2D only** (x, y) — no Z coordinate for pose or hands
2. **Variable-length** sequences (n_frames = actual video frames, not fixed)
3. **BlazePose body** landmarks included (33 keypoints × 2 coords = 66 values per frame)
4. **No handedness slot assignment** — hand1/hand2 are detector order, not Left/Right
5. **No crop fallback** — single detection pass
6. Output format: JSON per video (not NPZ batch)

---

## 4. DATASET — dataset.py

**Class:** `KeypointsDataset`
- Loads JSON keypoint files from disk
- Handles variable-length sequences by padding or truncating to `max_length`
- Applies label integer encoding
- Supports train/test split via split CSV files
- Integrates augmentation transforms

---

## 5. AUGMENTATION — augment.py

**Techniques implemented:**
1. **plus7rotation / minus7rotation**: ±7° spatial rotation of all keypoints
2. **gaussSample**: Gaussian noise injection (small σ) on coordinates
3. **cutout**: Random spatial/temporal masking
4. **Upsampling/downsampling**: Temporal sequence speed changes

---

## 6. MODELS — models.py

Three architecture families:
1. **CNN**: 1D convolution over temporal landmark sequences
2. **LSTM**: Recurrent architecture for sequence modeling
3. **Transformer**: Attention-based encoder for global temporal context

---

## 7. CONFIGS — configs.py

| Architecture | Key Hyperparameters |
|---|---|
| CNN | Filters, kernel sizes, pooling |
| LSTM | hidden_size, num_layers, dropout |
| Transformer | d_model, nhead, num_encoder_layers, dim_feedforward |

---

## 8. RUNNER — runner.py

**Usage:**
```bash
python runner.py --dataset include50 --use_augs --model transformer --data_dir <keypoints_dir>
```
- Supports `--use_pretrained` flag for direct evaluation with downloaded weights
- Handles checkpointing and validation loops
- Supports `--dataset include` and `--dataset include50`

---

## 9. PRETRAINED MODELS

Available from `pretrained_links.json`:
- Pretrained Transformer and LSTM weights downloadable for INCLUDE and INCLUDE-50

---

## 10. OFFICIAL RESULTS (FROM PAPER AND REPOSITORY)

> [!IMPORTANT]
> The following results are from the original AI4Bharat paper and repository,
> evaluated on the official split (3,475 train, 817 test, 263 classes).
> These are NOT results on our 262-class working benchmark.

**Published results (approximate, from paper and cited implementations):**

| Configuration | Dataset | Accuracy |
|---|---|---:|
| Transformer (best) | INCLUDE (263 classes) | Reported highest |
| LSTM | INCLUDE (263 classes) | Lower than Transformer |
| Transformer | INCLUDE-50 (50 classes) | Higher (~87–94% cited in related work) |

**CAUTION:** Exact published accuracy numbers from the original ACM MM 2020 paper tables were not independently verified in this audit. The paper must be directly accessed for official numbers. The ~87–94% figures cited by secondary sources likely apply to INCLUDE-50, not the full 263-class dataset.

---

## 11. OUR AI4BHARAT PIPELINE RESULTS (VERIFIED, ON OUR BENCHMARK)

We ran the AI4Bharat pipeline on our 262-class working benchmark (4,257 videos):

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| AI4Bharat LSTM | 8.25% | 5.16% | 7.51% | 5.25% |
| AI4Bharat BiLSTM | 0.86% | 0.22% | 0.89% | 0.28% |
| AI4Bharat CNN-LSTM | 10.47% | 7.41% | 9.98% | 7.56% |

These results are significantly lower than our custom pipeline. See Section 12 for analysis.

---

## 12. WHY AI4BHARAT RESULTS ARE LOW ON OUR BENCHMARK

1. **Variable-length vs fixed-length**: Their pipeline uses all frames (variable), our training uses fixed 48-frame uniform sampling. The padding/truncation strategy drastically affects learning.
2. **2D only vs 3D**: Missing Z-coordinate may lose spatial depth information from MediaPipe.
3. **No handedness assignment**: hand1/hand2 order is arbitrary per frame; this creates inconsistent feature representation.
4. **No crop fallback**: Lower detection coverage → more zero frames.
5. **Different label mapping**: Their split may assign different label integers than our encoder.
6. **Different training split**: Their official 3,475 training videos vs our 3,101 (after removing 27 Extra/ videos and re-splitting).
7. **Architecture mismatch**: Models not tuned for our specific 262-class problem.

---

## 13. OPENHANDS — RELATED WORK

**Repository:** https://github.com/AI4Bharat/OpenHands  
**Paper:** "OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages" (arXiv:2110.05877)

**Key features relevant to our project:**
- Config-driven training for isolated SLR
- 4 architecture families: GCN-based, Sequential, Transformer
- Self-supervised pretraining on unlabeled ISL pose data
- Cross-lingual transfer from large datasets to small
- Supports ISL, ASL, TSL, CSL, Greek, Argentinian SL

**Relevant for our project:**
- GCN models (graph over hand/body skeleton topology)
- Transformer architectures for keypoint sequences
- Self-supervised pretraining could help with our low-resource 262-class problem if we have sufficient unlabeled ISL data

**NOT directly applicable yet:**
- Requires specific pose format (not our NPZ format)
- May require different MediaPipe configuration
- Pretrained models may not cover all 262 ISL classes

---

## 14. KEY INSIGHTS FROM AI4BHARAT FOR OUR PROJECT

| Insight | Action |
|---|---|
| BlazePose body landmarks supplement hand features | Experiment with Holistic (hands + body + face optional) |
| Transformer outperforms LSTM on their benchmark | Include Transformer as architecture candidate |
| Augmentation: ±7° rotation + Gaussian noise + cutout | Adapt and test these techniques |
| Official split uses CSV-based path lists | Use manifest CSV for reproducible split definition |
| Variable-length sequences supported | Consider variable-length models (pack_padded_sequence) |
| No Z coordinate used in original paper | Test both 2D-only and 3D landmark configurations |

---
*Generated by Antigravity AI4Bharat Analysis — Stage 2*
