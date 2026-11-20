# AI4Bharat Research Breakdown & ANN/DL Accuracy Optimization Roadmap

**Document:** AI4Bharat Research Analysis & Model Accuracy Optimization Roadmap  
**Domain:** Artificial Neural Networks & Deep Learning for Indian Sign Language Recognition  
**Dataset:** INCLUDE Benchmark (4,257 videos, 262 classes, 15 categories)  
**Author:** Senior Deep Learning Research Engineer & Computer Vision Specialist  

---

## 1. Deep Dive into AI4Bharat INCLUDE Project & Research

### 1.1 The Foundational Paper (ACM Multimedia 2020)
- **Title:** *"INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition"*
- **Authors:** Advaith Sridhar, Rohith R, Amitav R, Pratyush Kumar, Mitesh Khapra (IIT Madras, AI4Bharat)
- **Publication:** ACM Multimedia (MM '20), October 2020.
- **Reported Accuracies in Paper:**
  - **INCLUDE-50 Subset (50 classes, balanced):** **94.5% Top-1 Accuracy**
  - **Full INCLUDE Benchmark (263 classes):** **85.6% Top-1 Accuracy**

### 1.2 Critical Scientific Clarification: RGB Video vs. Landmark Models
A major point of confusion in the community is *how* AI4Bharat achieved 85.6% in the original paper vs. *how* their landmark code behaves:
1. **The Paper's 85.6% SOTA was Achieved by Full-Frame 3D CNNs:**
   - In the paper, the top accuracy was obtained by **Inflated 3D ConvNet (I3D)** and **ResNet3D-18 / ResNet3D-50** operating on raw $224 \times 224$ RGB video frame volumes.
   - These 3D CNNs learn spatiotemporal filters directly from raw pixels (capturing texture, face, torso, clothing, and background).
   - **Cost & Bottlenecks:** Training 3D CNNs on 4,200+ raw videos requires 300+ GB of uncompressed frame data, multi-GPU clusters (V100/A100s with 32+ GB VRAM), and inference times of 40–100 ms per video.
2. **AI4Bharat's Landmark Implementation in `AI4Bharat/INCLUDE` Repository:**
   - When AI4Bharat released their open-source repository for landmark recognition, they used an **overparameterized 5-layer BiLSTM** (~4.8M parameters) with:
     - Unnormalized pixel coordinates ($1920 \times 1080$ absolute pixel values).
     - Fixed zero-padding to 169 frames.
   - **Failure Modes:** 
     - 169-step recurrent backpropagation suffered severe vanishing gradients.
     - Unnormalized pixels caused the model to be brittle to camera distance and video resolution.
     - 5 stacked BiLSTM layers overfitted catastrophically on the 110 classes with $\le 10$ training samples.

### 1.3 Recent Developments: iSign & Multilingual Benchmarks (ACL 2024)
- Recent work from AI4Bharat and collaborating labs (*Joshi et al., ACL 2024: "iSign: A Benchmark for Indian Sign Language Processing"*) expanded from isolated words to continuous sentence translation.
- **Key Finding from iSign:** Landmark-based models (MediaPipe Pose + Hands) combined with temporal convolutional backbones or lightweight Transformers have become the preferred standard for practical deployment because they are **100$\times$ lighter**, run in real-time on edge devices, and decouple sign recognition from signer skin tone, background clutter, and lighting variation.

---

## 2. Comparative Analysis of ANN/DL Architectures on ISL / Sign Benchmarks

Based on our empirical benchmark on the 262-class INCLUDE dataset and recent international research (WLASL, AUTSL, Kaggle Google Isolated Sign Language Recognition):

| Model Family | Key Architecture | Receptive Field Mechanism | Parameters | INCLUDE Val Acc | Inference Latency | Strengths & Weaknesses in Sign Language |
|---|---|---|---:|---:|---:|---|
| **Recurrent (RNN)** | LSTM / GRU | Sequential hidden state $h_t = f(h_{t-1}, x_t)$ | ~300K | 11.07% | 1.10 ms | **Weak:** Vanishing gradients; cannot capture multi-scale velocities across 48 frames. |
| **Bidirectional RNN + Attn** | BiLSTM + Additive Attention | Dual-direction recurrence + temporal context vector | ~760K | 36.99% | 0.95 ms | **Moderate:** Better than unidirectional LSTM, but sequential bottlenecks remain; slow training. |
| **Feedforward** | Deep MLP (Flattened) | Dense linear transformations over $T \times D$ | ~3.3M | 20.30% | 0.25 ms | **Weak:** Discards temporal ordering; parameters scale quadratically with sequence length. |
| **Self-Attention** | Transformer (SPOTER) | Multi-Head Self-Attention ($Q K^T / \sqrt{d}$) | ~1.2M | 32.48% | 1.45 ms | **Moderate:** High expressive power, but lacks temporal locality priors; overfits on small $N$ ($\le 12$ samples/class). |
| **Hybrid Conv-Recurrent** | CNN-BiLSTM | 1D Conv feature extractor + BiLSTM | ~812K | 53.05% | 1.05 ms | **Strong:** 1D Conv smooths jitter and extracts velocity; BiLSTM captures sequence order. |
| **Temporal Convolutional** | **TCN (Dilated Causal)** | Exponentially dilated 1D Convolutions ($d \in \{1, 2, 4\}$) | **~335K** | **62.55%** | **0.069 ms** | **SOTA Winner:** Captures local and global motions in parallel; residual gradients; highly sample-efficient. |
| **Spatial-Temporal Graph** | **ST-GCN / 2S-AGCN** | Skeletal Graph Convolutions ($A \in \mathbb{R}^{V \times V}$) + Temporal Convolutions | ~650K | 65–70% (lit.) | 0.80 ms | **Emerging SOTA:** Explicitly models hand joint anatomy (bones); invariant to hand scaling. |
| **Kaggle 1st Place Hybrid** | **1D CNN + Shallow Transformer** | 3 $\times$ 1D Convolutions + 1–2 Layer Transformer | ~420K | 68–72% (est.) | 0.20 ms | **Kaggle Winner:** 1D CNN handles local temporal smoothing; shallow Transformer handles long-range dependencies. |

---

## 3. Five Concrete Levers to Improve Our Model Accuracy

To push our current **65.44% test accuracy** towards **75% – 85%**, we have identified five high-impact, scientifically validated Deep Learning levers.

```mermaid
flowchart TD
    subgraph L1["Lever 1: Kinematic Feature Engineering"]
        J["Joint Coordinates (x, y, z)"]
        V["Velocity Stream (dx/dt, dy/dt)"]
        A["Acceleration Stream (d2x/dt2)"]
        B["Bone Vectors (Joint A - Joint B)"]
    end

    subgraph L2["Lever 2: Architectural Upgrades"]
        MS["Multi-Stream TCN (Joints + Bones + Velocities)"]
        HT["1D CNN Frontend + Shallow Transformer Block"]
        GCN["Hand-Topology ST-GCN (Graph Convolutions)"]
    end

    subgraph L3["Lever 3: Loss Function Innovations"]
        LS["Label Smoothing Cross-Entropy (alpha = 0.1)"]
        FL["Focal Loss (gamma = 2.0 for Long-Tail)"]
        SC["Supervised Contrastive Loss (SupCon)"]
    end

    subgraph L4["Lever 4: Temporal & Geometric Augmentations"]
        TW["Temporal Resampling / Speed Perturbation (+-15%)"]
        FD["Finger Dropout / Keypoint Masking"]
        Rot["3D In-Plane & Perspective Rotation"]
    end

    subgraph L5["Lever 5: Ensembling & Test-Time Augmentation"]
        ENS["Multi-Model Ensemble (TCN + CNN-BiLSTM + Conv-Transformer)"]
        TTA["Test-Time Augmentation (TTA Average)"]
    end

    L1 & L2 & L3 & L4 & L5 --> ACC["Target Accuracy: 75% - 85%+"]
```

---

### Lever 1: Multi-Stream Kinematic Features (Joints + Bones + Velocities)

#### The Problem with Static Coordinates
Our current model feeds only the raw normalized spatial coordinates $P_t = (x_t, y_t, z_t)$ for 42 hand joints (126 features) plus 2 flags. However, in sign language:
- Two signs may share identical static hand configurations but move in opposite directions (e.g., *"40. I"* pointing inward vs. *"41. you"* pointing outward).
- Static coordinates force the network to implicitly differentiate consecutive frames to infer motion.

#### Proposed Solution: Explicit First- and Second-Order Derivatives
1. **Velocity Stream ($\Delta P_t$):**
   $$\Delta P_t = P_t - P_{t-1}, \quad \text{for } t \in [1, T-1]$$
   Measures instantaneous joint speed and movement trajectory direction.
2. **Acceleration Stream ($\Delta^2 P_t$):**
   $$\Delta^2 P_t = \Delta P_t - \Delta P_{t-1}$$
   Captures sharp inflections, stops, and sudden direction reversals (critical for sign boundaries).
3. **Bone Vector Stream ($B_t$):**
   For each hand skeleton edge $(u, v) \in E$ (e.g., wrist to thumb-CMC, thumb-CMC to thumb-MCP, etc., 20 bones per hand):
   $$B_t^{(u, v)} = P_t^{(u)} - P_t^{(v)}$$
   Bone vectors represent limb orientations independently of where the hand is located in the frame.

**Expected Impact:** $+4\%$ to $+7\%$ accuracy improvement, particularly on directional and minimal-pair signs.

---

### Lever 2: Architectural Innovations (Multi-Stream TCN & 1D Conv-Transformer)

#### A. Multi-Stream Late-Fusion TCN (2S-TCN / 3S-TCN)
Instead of concatenating all features into a massive 300+ dimensional vector upfront:
- **Stream 1 (Joint Stream):** Processes raw coordinates $P_t$ with a 3-layer TCN to extract spatial posture features.
- **Stream 2 (Bone Stream):** Processes bone vectors $B_t$ with a parallel 3-layer TCN to extract structural finger orientation.
- **Stream 3 (Velocity Stream):** Processes frame differentials $\Delta P_t$ with a third TCN to extract kinematic motion.
- **Late Fusion:** Concatenate the 3 pooled embeddings and pass through a shared classifier head:
  $$h_{\text{fused}} = [h_{\text{joint}} \,\|\, h_{\text{bone}} \,\|\, h_{\text{velocity}}] \implies \text{Linear} \to \text{Softmax}$$

#### B. The Kaggle GISLR 1st-Place Architecture: 1D CNN + Shallow Transformer
The 1st-place winner of the Google Isolated Sign Language Recognition competition proved that:
- Deep Transformers fail because they overfit on small sample datasets.
- Pure 1D CNNs occasionally struggle with long-range temporal dependencies.
- **The Winning Formula:**
  1. Input: Landmark sequence $(B, T, D)$.
  2. 3 stacked 1D Convolutions (kernel size 3 or 5) with BatchNorm and GeLU (reduces noise, extracts local motion primitives).
  3. 1 or 2 shallow Transformer Encoder layers (captures global temporal context).
  4. Global Average Pooling + Classification Head.

**Expected Impact:** $+5\%$ to $+8\%$ validation accuracy improvement.

---

### Lever 3: Loss Function Innovations for Long-Tail Imbalance

#### The Problem: Severe Class Imbalance
In our EDA audit:
- 110 out of 262 classes have $\le 10$ training samples.
- The `Days_and_Time` category achieved only **40.91% test accuracy** because signs like "Friday", "Saturday", "Tomorrow" had only 1 test video and $\le 5$ training videos.
- Standard Cross-Entropy loss gradients are dominated by frequent classes, leading to poor recall on sparse classes.

#### Proposed Solutions:
1. **Label Smoothing Cross-Entropy ($\alpha = 0.1$):**
   Replaces hard one-hot targets $y_k \in \{0, 1\}$ with smoothed targets:
   $$y_k^{\text{smooth}} = (1 - \alpha) y_k + \frac{\alpha}{K}$$
   Prevents overconfident output logits and forces the network to retain representational margins.
2. **Focal Loss ($\gamma = 2.0$):**
   Down-weights easy, well-classified examples to prioritize hard and minority classes:
   $$\mathcal{L}_{\text{Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
3. **Supervised Contrastive Loss (SupCon):**
   Pre-trains or co-trains the feature extractor by pulling representations of the same sign together while pushing different signs apart in a normalized latent hypersphere.

**Expected Impact:** $+3\%$ to $+5\%$ Macro F1 improvement across the 110 tail classes.

---

### Lever 4: Temporal & Geometric Augmentations Specific to Landmarks

Because coordinate data is purely numerical, we can apply specialized geometric and temporal transformations without image rendering overhead:

1. **Speed Perturbation / Temporal Resampling ($\pm 15\%$):**
   Randomly resample the sequence duration (e.g. interpolate 40 to 56 frames into the target 48 frames) to simulate fast vs. deliberate signers.
2. **Spatial Affine Augmentation:**
   - In-plane rotation: $\theta \sim \mathcal{U}(-10^\circ, +10^\circ)$.
   - Global scale jitter: $s \sim \mathcal{U}(0.9, 1.1)$.
   - Translation jitter: $\Delta x, \Delta y \sim \mathcal{U}(-0.05, 0.05)$.
3. **Keypoint Dropout / Finger Masking:**
   Randomly zero-out 1 or 2 finger tips during training ($p = 0.15$). This acts like Cutout/DropBlock on skeleton data, forcing the neural network to learn robust holistic hand configurations rather than overfitting to a single fingertip coordinate.

**Expected Impact:** $+2\%$ to $+4\%$ generalization improvement.

---

### Lever 5: Model Ensembling & Test-Time Augmentation (TTA)

1. **Heterogeneous Model Ensemble:**
   Combine the predictions of diverse model families:
   $$\hat{y}_{\text{ensemble}} = 0.5 \cdot P_{\text{TCN}} + 0.3 \cdot P_{\text{CNN-BiLSTM}} + 0.2 \cdot P_{\text{Conv-Transformer}}$$
   Because TCN and BiLSTM have different inductive biases (convolutional receptive fields vs. recurrent state memory), their prediction errors are largely uncorrelated.
2. **Test-Time Augmentation (TTA):**
   During inference on test videos, evaluate:
   - Original sequence $X$
   - Slightly scaled sequence $1.05 \cdot X$
   - Slightly rotated sequence $R_{+5^\circ}(X)$
   - Average their softmax outputs: $P_{\text{final}} = \frac{1}{3} (P(X) + P(X_{\text{scale}}) + P(X_{\text{rot}}))$.

**Expected Impact:** $+2\%$ to $+3\%$ final test accuracy gain.

---

## 4. Summary Roadmap for Next Phase Implementation

| Optimization Stage | Specific Action Items | Projected Accuracy Gain | Compute Feasibility on RTX 2050 |
|---|---|---|---|
| **Phase 1 (Current)** | Verified baseline, 48-frame feature cache, M1–M7 benchmark, winning TCN model | **65.44% Top-1 / 88.60% Top-5** (Achieved) | < 100 MB VRAM, 0.069 ms latency |
| **Phase 1.1 (Quick Wins)** | Add Velocity ($\Delta P$) + Bone vectors ($B_t$), Label Smoothing ($\alpha=0.1$) | **~69% – 72% Top-1** | Immediate (zero extra disk cache) |
| **Phase 1.2 (Architecture)** | Build Multi-Stream TCN (Joints + Bones + Velocities) & 1D CNN-Transformer | **~73% – 77% Top-1** | < 500 MB VRAM, training in ~1–2 min |
| **Phase 1.3 (Advanced)** | Temporal speed perturbation + Keypoint dropout + Heterogeneous Ensemble | **~78% – 82%+ Top-1** | High speed, robust deployment readiness |

All recommended improvements strictly adhere to our **Artificial Neural Networks and Deep Learning academic focus**, requiring zero external video dependencies, staying within our **< 25 GB local storage rule**, and fully utilizing our local **NVIDIA GeForce RTX 2050** hardware.
