# FINAL WORKFLOW DECISION & PHASE 1 EXECUTION PLAN
## Indian Sign Language Recognition (262 Classes, INCLUDE Dataset)
**Date:** 2026-11-20 | **Status:** Pending Supervisor Approval (Stage 4 Gate)

---

## 1. STRATEGIC DECISIONS SUMMARY

### What We Learned from AI4Bharat:
1. **Pose Context Matters:** Hand shapes alone can be ambiguous when hands occupy similar configurations at different body locations. BlazePose upper body landmarks help resolve spatial positioning.
2. **Keypoint Jitter & Spatial Rotation are Effective:** Small Gaussian coordinate perturbation and $\pm 7^\circ$ to $\pm 10^\circ$ rotation provide strong regularizers against overfitting on small samples.
3. **Pixel Rescaling Harms Neural Sequence Models:** Rescaling coordinates to $1920 \times 1080$ pixel dimensions without normalization degrades gradient flow; coordinates must remain scale-normalized.

### What We Learned from Independent Research:
1. **SPOTER Architecture:** Lightweight Transformer encoders with sinusoidal or learned positional embeddings and self-attention over temporal frames achieve SOTA on low-resource sign recognition without recurrent bottlenecks.
2. **Temporal Convolutional Networks (TCNs):** Dilated 1D causal convolutions offer parallelizable training and large receptive fields, preventing the gradient decay often seen in deep LSTMs.
3. **Wrist-Referenced Relative Coordinates:** Expressing the 20 finger landmarks relative to the wrist (landmark 0) removes translation bias while preserving exact hand shape.

### What We Retain from the Previous Colab Implementation:
1. **Hybrid Crop Fallback:** The $0.175w$ to $0.825w$ central crop fallback on failed full-frame detections is retained. It provides proven 89.06% hand detection coverage.
2. **Fixed Hand Slot Assignment:** Left hand = slot 0, Right hand = slot 1 via MediaPipe handedness scores.
3. **Resumable Per-Video NPZ Checkpoints:** Atomic writing (`os.replace`) of individual video features ensures interruption-safe processing.
4. **Controlled Frame Sampling:** Uniform sampling of fixed temporal frames (16, 32, 48) avoids zero-padding artifacts.

### What We Reject and Why:
1. **❌ Reject Raw Pixel 3D-CNNs:** Video backbones (e.g., I3D, SlowFast) require massive compute, would violate our 25 GB local cache limit, and cannot train reliably on ~11 samples per class.
2. **❌ Reject AI4Bharat's Variable-Length 169-Frame Padding:** Excessive zero-padding causes severe degradation in recurrent hidden states.
3. **❌ Reject Monolithic Notebooks:** Code must reside in clean, modular, testable Python packages under `src/`.
4. **❌ Reject Unvalidated Augmentation:** No synthetic videos or unverified mirror transforms (which invert left/right hand linguistic semantics).

---

## 2. TARGET ARCHITECTURE SUITE FOR CONTROLLED COMPARISON

All models will be trained on the identical 262-class development split and evaluated on the identical validation set:

| Model ID | Architecture Name | Input Shape | Core Layers | Target Parameters |
|---|---|---|---|---|
| **M1** | MLP Baseline | $(T \times 128)$ flattened | Linear(512) → ReLU → Linear(256) → Linear(262) | ~1.2M |
| **M2** | Vanilla LSTM | $(T, 128)$ | 2-layer LSTM(hidden=128), last hidden state | ~350K |
| **M3** | LSTM + Temporal Attention | $(T, 128)$ | 2-layer LSTM(hidden=128) + learned additive attention | ~370K |
| **M4** | **BiLSTM + Temporal Attention (Baseline SOTA)** | $(T, 128)$ | 2-layer BiLSTM(hidden=128) + learned additive attention | ~750K |
| **M5** | 1D-CNN + BiLSTM + Attention | $(T, 128)$ | Conv1D(filters=128, k=3) → BiLSTM(128) + Attention | ~820K |
| **M6** | **Skeletal Transformer Encoder (SPOTER-style)** | $(T, 128)$ | Linear(128→256) + PosEmbed + 2–4 TransformerEncoder layers | ~800K–1.5M |
| **M7** | Temporal Convolutional Network (TCN) | $(T, 128)$ | Dilated Conv1D blocks (dilations 1, 2, 4, 8) + GlobalPool | ~500K |

---

## 3. END-TO-END DATA FLOW PIPELINE

```
Raw Archives (dataset/raw/ 44 ZIPs)
   │
   ▼
Extracted Videos (ISL_Sign_Recognition/dataset/extracted/ — 4,257 videos)
   │
   ▼
Feature Extraction (MediaPipe HandLandmarker + Crop Fallback)
   │── Output: (N, T=48, 2, 21, 3) landmarks + (N, T=48, 2) flags
   │── Flat representation: (N, T=48, 128) float32
   ▼
Feature Normalization (Raw [0,1] vs. Wrist-Relative Translation Invariance)
   │
   ▼
Controlled Data Augmentation (Training split ONLY, dynamic in DataLoader)
   ├── Coordinate Gaussian Jitter (sigma = 0.005)
   ├── Small Affine Rotation (+/- 7 degrees)
   └── Temporal Resampling / Frame Dropout (p=0.2)
   │
   ▼
ANN / DL Model Training (AdamW, Cosine Annealing, Grad Clip 1.0, Seeds 42 & 123)
   │
   ▼
Validation Selection (Model with highest Mean Validation Macro F1)
   │
   ▼
Final Evaluation on Held-Out Test Set (816 videos, single evaluation pass)
   │
   ▼
Comprehensive Evaluation Report, Confusion Matrix, Error Analysis & Handover
```

---

## 4. STORAGE & COMPUTE ESTIMATES

- **Feature Storage (48 frames, all 4,257 videos):** ~6.5 GB (stored permanently on Google Drive).
- **Temporary Local Cache:** Under 2.0 GB at all times (bounded processing chunks of 50–100 videos).
- **GPU VRAM:** All candidate models require < 1.5 GB VRAM at batch size 64, fitting comfortably within the 4.0 GB VRAM of the NVIDIA RTX 2050.

---

## 5. PHASE 1 APPROVAL GATE

> [!IMPORTANT]
> **Stage 4 Gate Status:** Awaiting supervisor confirmation.
> Upon user approval, Phase 1 execution will proceed to:
> 1. Setup CUDA-enabled PyTorch environment and verify GPU acceleration.
> 2. Build canonical dataset manifest and publish dataset governance report.
> 3. Verify extracted video availability and link feature pipelines.
> 4. Implement modular DL architectures in `src/models/`.
> 5. Execute controlled model training and comparative benchmarking.

---
*Approved Proposal for ISL ANN/DL Recognition Pipeline*
