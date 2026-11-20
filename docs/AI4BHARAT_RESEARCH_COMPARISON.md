# AI4BHARAT VS. PROPOSED WORKFLOW: RESEARCH COMPARISON
## Indian Sign Language (INCLUDE Dataset) Benchmarking
**Date:** 2026-11-20 | **Status:** Analytical Comparison & Architecture Evaluation

---

## 1. EXECUTIVE SUMMARY

This document presents a rigorous technical and methodological comparison between:
1. **The Official AI4Bharat INCLUDE Pipeline** (as published in ACM MM 2020 and implemented in [github.com/AI4Bharat/INCLUDE](https://github.com/AI4Bharat/INCLUDE) and OpenHands).
2. **The Previous Colab Pipeline** (developed in `ISL_Sign_Recognition`).
3. **The Proposed Phase 1 Evidence-Based Workflow** designed for the current project.

---

## 2. DIRECT ARCHITECTURAL & METHODOLOGICAL COMPARISON TABLE

| Feature / Dimension | Official AI4Bharat (INCLUDE Repo) | Previous Colab System (`ISL_Sign_Recognition`) | Proposed Phase 1 Workflow |
|---|---|---|---|
| **Target Dataset** | INCLUDE (263 classes, 4,292 videos) | INCLUDE Working Benchmark (262 classes, 4,257 videos) | INCLUDE Working Benchmark (262 classes, 4,257 videos, verified) |
| **Train / Val / Test Split** | 3,127 train / 348 val / 817 test (fixed `.txt` paths) | 3,101 train / 340 val / 816 test (re-split via 15% internal validation) | Canonical manifest: 3,101 train / 340 val / 816 test, strictly isolated test set |
| **Keypoint Extractor** | MediaPipe Hands + BlazePose (upper body only: 25 joints) | MediaPipe HandLandmarker (float16 task, up to 2 hands) | MediaPipe HandLandmarker + Crop Fallback (Primary), optional BlazePose upper body |
| **Landmark Count** | 25 body + 21 hand1 + 21 hand2 = 67 keypoints | 21 hand1 + 21 hand2 = 42 hand keypoints | 42 hand keypoints + 2 hand flags (128D) baseline; evaluate +25 pose keypoints |
| **Spatial Dimensions** | 2D: $(x, y)$ only | 3D: $(x, y, z)$ | 3D: $(x, y, z)$ with relative wrist normalization comparison |
| **Hand Assignment Policy** | Nearest to pose wrist via `swap_hands()`; unassigned = NaN | Fixed slots: Left=0, Right=1 via MediaPipe handedness score | Left=0, Right=1 with temporal handedness smoothing & ambiguous slot tracking |
| **Occlusion / Miss Handling** | Imputation: linear interpolation via pandas; zero fill if all NaN | Hybrid full-frame → central crop fallback ($0.175w$ to $0.825w$); zero fill | Hybrid crop fallback + forward fill/linear interpolation across temporal frames |
| **Coordinate Normalization** | Rescaled back to pixel coordinates ($1920 \times 1080$) | Normalized image coordinates $[0, 1]$ directly from MediaPipe | Normalized coordinates $[0, 1]$ + wrist-centered local coordinates ablation |
| **Temporal Frame Strategy** | Variable-length, zero-padded / truncated to 169 frames | Uniform temporal sampling: 16, 32, and 48 frames | Controlled uniform sampling (48 frames baseline, evaluate 32 and 64 frames) |
| **Feature Vector Dimension** | 134 dimensions per frame ($50 \text{ pose} + 42 \text{ hand1} + 42 \text{ hand2}$) | 128 dimensions per frame ($126 \text{ coords} + 2 \text{ flags}$) | 128 dimensions per frame (baseline) vs. 184 dimensions (+pose) |
| **Data Augmentation** | $\pm 7^\circ$ rotation, Gaussian noise (`gaussSample`), Cutout, Resampling | Tested coordinate jitter on 16 frames only (slight negative impact) | Controlled training-only spatial jitter, small affine rotation ($\pm 10^\circ$), temporal warping |
| **Primary DL Architectures** | BiLSTM (5 layers), Transformer (BERT layers), XGBoost | 2-layer BiLSTM + Temporal Attention, MLP, LSTM | BiLSTM + Temporal Attention, Transformer Encoder (SPOTER style), TCN |
| **Optimization & Schedule** | AdamW ($\text{lr}=10^{-4}$, weight decay 0.01), ReduceLROnPlateau | AdamW ($\text{lr}=10^{-3}$, weight decay $10^{-4}$), constant lr | AdamW ($\text{lr}=10^{-3}$, cosine annealing with warmup, gradient clip 1.0) |
| **Early Stopping** | Patience 15 epochs on validation accuracy | Patience 7 epochs on validation loss | Patience 10 epochs on validation macro F1 and validation loss |
| **Evaluation Metrics** | Top-1 Accuracy | Accuracy, Macro Precision, Recall, Macro F1, Weighted F1 | Top-1 & Top-5 Accuracy, Macro F1, Per-Class F1, Confusion Matrix, Latency |

---

## 3. WHY AI4BHARAT'S OFFICIAL CODE UNDERPERFORMED ON OUR BENCHMARK

When the AI4Bharat code was executed on our local 262-class benchmark, it yielded:
- **LSTM:** 8.25% test accuracy
- **BiLSTM:** 0.86% test accuracy
- **CNN-LSTM:** 10.47% test accuracy

Meanwhile, our 48-frame BiLSTM + Temporal Attention achieved **50.49%** test accuracy. The root causes of this disparity are:

1. **Pixel Coordinate Scaling vs. Normalized Coordinates:**
   AI4Bharat rescaled normalized MediaPipe coordinates back to $1920 \times 1080$ without batch normalization or standard feature scaling. This introduces extreme scale disparity between the $X$ and $Y$ coordinates and causes gradient instability for deep recurrent models.
2. **Excessive Sequence Padding (169 frames):**
   Most INCLUDE sign videos are 1.5 to 3 seconds long (approx. 45–90 frames at 30 fps). Padding to 169 frames leaves 50–70% of the temporal sequence as zeros, diluting recurrent hidden states and attention weights.
3. **5-Layer BiLSTM Overparameterization:**
   AI4Bharat's `LstmConfig` specifies 5 bidirectional layers with hidden size 256. With only ~11 training samples per class across 262 classes, a 5-layer BiLSTM severely overfits or suffers from vanishing gradients.
4. **Lack of Detection Fallback:**
   AI4Bharat used standard single-pass MediaPipe detection with 0.5 confidence threshold. On signs where hands move quickly or blur, hands were dropped completely (filled with NaNs or zeros). Our crop fallback increased detection coverage significantly to ~89.06%.

---

## 4. WHAT WE LEARN AND ADAPT FROM AI4BHARAT

Despite the above limitations of their standalone script defaults, several key principles from AI4Bharat are highly valuable:

1. **Wrist Swap Heuristic:** Using body pose wrist positions to verify left vs. right hand identity resolves ambiguous handedness when hands cross over each other.
2. **Data Augmentation Strategies:** Their Gaussian noise injection (`gaussSample`) with joint-specific standard deviations and small spatial rotations ($\pm 7^\circ$) are theoretically sound for landmark regularization.
3. **Transformer Global Attention:** Their exploration of BERT-style self-attention demonstrates that non-recurrent temporal attention is capable of learning long-range sign boundaries without sequential recurrence bottlenecks.
4. **OpenHands SOTA Architecture:** OpenHands' Spatio-Temporal Graph Convolutional Networks (ST-GCN / SL-GCN) achieve 93.5% on INCLUDE, proving that skeletal graph topology is the theoretical performance ceiling on this dataset.

---
*Generated by Antigravity DL Research Engineering*
