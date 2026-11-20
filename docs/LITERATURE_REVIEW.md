# LITERATURE REVIEW
## ISL Recognition — Research Foundations and Key References
**Date:** 2026-11-20

---

## 1. PRIMARY DATASET PAPER

### INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition
**Authors:** Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, Mitesh M. Khapra  
**Venue:** ACM Multimedia 2020  
**DOI:** https://doi.org/10.1145/3394171.3413528  
**GitHub:** https://github.com/AI4Bharat/INCLUDE

**Key contributions:**
- First large-scale ISL recognition dataset with 263 word signs, 15 categories, ~4,287 videos
- Keypoint-based approach using BlazePose + MediaPipe Hands
- Evaluated CNN, LSTM, Transformer architectures
- Transformer achieved best results on INCLUDE dataset

---

## 2. SIGN LANGUAGE RECOGNITION — KEY ARCHITECTURES

### 2.1 SPOTER: Sign POse-based TransformER
**Authors:** Bohacek and Hruz  
**Venue:** WACV 2022 | arXiv:2210.00893  
**GitHub:** https://github.com/matyasbohacek/spoter

**Architecture:** Lightweight Transformer operating on pose skeleton sequences  
**Key innovation:** Pose normalization, sequential joint rotation augmentations  
**Results:**
- WLASL-100 (ASL, 100 classes): 63.18% top-1 accuracy
- WLASL-300: 43.78%
- LSA64 (Argentinian SL): 100%

**Relevance to our project:** Direct candidate for Transformer-based temporal modeling on landmark sequences. Pose normalization strategy is particularly valuable for our use case.

---

### 2.2 OpenHands: Pose-based Pretrained Models for Sign Language
**Authors:** AI4Bharat team  
**Venue:** ACL Findings 2022 | arXiv:2110.05877  
**GitHub:** https://github.com/AI4Bharat/OpenHands

**Key contributions:**
- Framework for isolated SLR across multiple sign languages
- Self-supervised pretraining on unlabeled ISL pose data
- Cross-lingual transfer from high-resource to low-resource sign languages
- Supports GCN, Sequential, Transformer architectures

**Relevance:** OpenHands provides pretrained representations that could benefit our low-resource 262-class ISL problem.

---

### 2.3 Temporal Convolutional Networks (TCN) for SLR
**Key idea:** Dilated causal convolutions for long-range temporal dependencies  
**Advantages over LSTM:** Parallelizable, no vanishing gradients, faster training  
**Relevance:** TCN is a strong candidate architecture for our fixed-length landmark sequences.

---

### 2.4 Graph Convolutional Networks for Skeleton SLR
**Key idea:** Model hand/body skeleton as a graph (joints as nodes, bones as edges)  
**Spatial-Temporal GCN (ST-GCN):** Processes both spatial (joint connectivity) and temporal dynamics  
**Relevance:** Hand skeleton has natural graph topology — 21 joints, known bone connections. Potential improvement over flat feature vectors.

---

## 3. DATA AUGMENTATION RESEARCH

### 3.1 Coordinate Jitter
**What:** Add Gaussian noise N(0, σ²) to (x, y, z) coordinates per frame  
**Why:** Simulates MediaPipe detection noise, prevents memorization of exact coordinates  
**Parameters:** σ ≈ 0.005–0.02 (normalized coordinates)  
**Risk:** Too large σ can destroy sign-discriminating features  

### 3.2 Spatial Rotation and Scaling
**What:** Rotate keypoints by θ ~ U(-15°, +15°), scale by s ~ U(0.9, 1.1)  
**Why:** Signer viewpoint invariance  
**Risk for mirroring:** Left-right flipping in ISL changes hand identity — do NOT use horizontal flip without handedness reversal  

### 3.3 Temporal Warping and Speed Perturbation
**What:** Stretch/compress time axis by factor s ~ U(0.8, 1.2)  
**Why:** Different signers execute signs at different speeds  
**Implementation:** Interpolate fixed-length sequence after warping  

### 3.4 AI4Bharat Augmentation (augment.py)
- ±7° rotation
- Gaussian noise (gaussSample)
- Spatial/temporal masking (cutout)
- Temporal upsampling/downsampling

---

## 4. FEATURE REPRESENTATION RESEARCH

### 4.1 Relative (Wrist-Referenced) Coordinates
**What:** Subtract wrist position from all 21 landmarks → translation-invariant  
**Research support:** Widely used in isolated SLR; removes dependency on absolute hand position in frame  
**Risk:** Removes information about where in frame the hand is — may hurt if location is discriminative  

### 4.2 Velocity and Acceleration Features
**What:** Finite difference δx_t = x_t - x_{t-1} appended to coordinate features  
**Research support:** Captures motion dynamics not visible from static landmark positions  
**Risk:** Amplifies detection noise; requires reliable detection across adjacent frames  

### 4.3 Hand + Body Pose (Holistic)
**What:** MediaPipe Holistic — 21 hand + 33 body pose + 468 face landmarks  
**Research support:** Body posture provides context for signs that look similar in hand shape  
**Risk:** 262-class dataset has ~11 samples/class; adding body/face features dramatically increases dimensionality and may cause overfitting  
**Recommendation:** Test body pose (33 × 2 coords) with hand features before adding face  

---

## 5. RESEARCH ON LOW-RESOURCE SIGN RECOGNITION

### 5.1 Key Challenge
Our dataset has an average of ~11.84 training samples per class. This is an extreme low-resource setting. Standard deep learning models will overfit severely.

### 5.2 Mitigation Strategies from Literature
1. **Heavy regularization**: Dropout, weight decay, early stopping
2. **Data augmentation**: 5×–12× effective dataset size through landmark transformations
3. **Pretrained representations**: Transfer from related tasks (OpenHands SSL)
4. **Simpler architectures**: BiLSTM outperforms Transformer in very low-resource settings
5. **Cross-lingual transfer**: Not applicable here (single language), but multi-class pretraining possible
6. **Label smoothing**: Prevents overconfident predictions
7. **Focal loss**: Down-weights easy examples, focuses training on hard ones

---

## 6. FRAME SAMPLING RESEARCH

### 6.1 Uniform Sampling
**What we used:** `np.linspace(0, N-1, T)` — equidistant frame selection  
**Advantages:** Simple, deterministic, reproducible  
**Disadvantages:** May miss rapid hand transitions; identical for fast and slow videos  

### 6.2 Motion-Aware Sampling
**What:** Select frames with highest inter-frame landmark displacement  
**Advantage:** Focuses on discriminative motion phases  
**Disadvantage:** Complex, non-deterministic, sensitive to detection noise  
**Recommendation:** Experiment with uniform (baseline) vs motion-aware after baseline is established  

### 6.3 Optimal Frame Count for Our Dataset
From our previous experiments (verified results):
- 16 frames: 29.52% val accuracy
- 32 frames: 41.05% val accuracy  
- 48 frames: 44.74% val accuracy (selected)
- Trend suggests 64 frames may further improve but risk of VRAM exhaustion on 4GB GPU

---

## 7. KEY PAPERS FOR CITATIONS

| Paper | Year | Venue | Key Contribution |
|---|---|---|---|
| INCLUDE Dataset | 2020 | ACM MM | Dataset + baseline models |
| SPOTER | 2022 | WACV | Lightweight Transformer for pose-based SLR |
| OpenHands | 2022 | ACL | Pretrained pose representations |
| AUTSL | 2020 | arXiv | Turkish SL benchmark (in ANN&DL folder) |
| Min Visual Alignment | 2021 | ICCV | Continuous SLR alignment (in ANN&DL folder) |
| MediaPipe Hands | 2020 | Google | 21-landmark hand detector |
| BiLSTM Attention SLR | 2022-2023 | Various | BiLSTM+Attention for sequential gesture recognition |

---
*Generated by Antigravity Literature Review — Stage 2*
