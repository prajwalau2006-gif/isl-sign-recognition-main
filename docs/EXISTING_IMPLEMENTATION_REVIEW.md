# EXISTING IMPLEMENTATION REVIEW
## Indian Sign Language Recognition — Code and Architecture Analysis
**Date:** 2026-11-20

---

## 1. OVERVIEW

The previous project was implemented entirely in Google Colab using Jupyter notebooks. Two primary notebooks exist:

| Notebook | Cells | Code Lines | Purpose |
|---|---:|---:|---|
| ISL_Dataset_Inspection.ipynb | 239 | 16,457 | Complete pipeline: EDA → Feature extraction → Model training |
| ISL_INCLUDE_Master_Evaluation.ipynb | 10 | 1,962 | Controlled frame comparison + final test evaluation |
| colab_training.ipynb | 142 | 6,051 | Earlier CNN-LSTM experiments |

---

## 2. FEATURE EXTRACTION PIPELINE

### 2.1 MediaPipe Configuration
```python
HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_ASSET)),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3
)
```
**Model asset:** `hand_landmarker/float16/1/hand_landmarker.task` (MediaPipe official)

### 2.2 Frame Sampling
```python
selected = np.linspace(0, total - 1, n_frames).round().astype(int)
```
Uniform temporal sampling — deterministic, reproducible.

### 2.3 Hybrid Detection (Crop Fallback)
1. First attempt: Full frame detection
2. If no hands found: Central crop (17.5%–82.5% horizontal width, full height)
3. Crop is scaled to 640px, landmarks are back-projected to original coordinates

```python
x1, x2 = int(0.175 * w), int(0.825 * w)
scale = min(640 / crop.shape[1], 640 / crop.shape[0])
# Back-projection: points[:,0] = x1/w + (x2-x1)/w * points[:,0]
```

### 2.4 Handedness Assignment
- Left hand → slot 0 | Right hand → slot 1
- If 2 hands detected with same label: classified as ambiguous (zeroed)
- If 1 hand detected with unknown label: classified as ambiguous

### 2.5 Feature Tensor Shape
```
Per video: (n_frames, 2, 21, 3)
- n_frames: 16, 32, or 48
- 2: hand slots (Left=0, Right=1)
- 21: MediaPipe hand landmarks
- 3: (x, y, z) coordinates

Flags: (n_frames, 2) — binary, 1 if hand detected

Flattened for model input: (n_frames, 128)
  = reshape((n_frames, 2×21×3)) + flags = 126 + 2 = 128
```

### 2.6 Storage Format
```python
np.savez_compressed(path,
    features=feat,  # float32
    flags=flag,     # uint8
    metadata=np.array(json.dumps(metadata))
)
```
Checkpoint integrity verified before batch assembly.

---

## 3. MODEL ARCHITECTURES (EXACT IMPLEMENTATIONS)

### 3.1 ISL_MLP (Baseline)
```python
class ISL_MLP(nn.Module):
    def __init__(self, input_dim=2048, num_classes=262):
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
```
**Note:** input_dim=2048 means 16 frames × 128 features, flattened.

### 3.2 ISL_LSTM
```python
class ISL_LSTM(nn.Module):
    def __init__(self):
        self.lstm = nn.LSTM(input_size=128, hidden_size=128, num_layers=2,
                            batch_first=True, dropout=0.3)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 262))
    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.classifier(hidden[-1])
```

### 3.3 ISL_Attention_LSTM
```python
class ISL_Attention_LSTM(nn.Module):
    def __init__(self):
        self.lstm = nn.LSTM(input_size=128, hidden_size=128, num_layers=2,
                            batch_first=True, dropout=0.3, bidirectional=False)
        self.attention = nn.Sequential(
            nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 262))
    def forward(self, x):
        seq_out, _ = self.lstm(x)
        weights = torch.softmax(self.attention(seq_out), dim=1)
        context = torch.sum(seq_out * weights, dim=1)
        return self.classifier(context)
```

### 3.4 ISL_BiLSTM_Attention (Best Model)
```python
class ISL_BiLSTM_Attention(nn.Module):
    def __init__(self):
        self.lstm = nn.LSTM(input_size=128, hidden_size=128, num_layers=2,
                            batch_first=True, dropout=0.3, bidirectional=True)
        self.attention = nn.Sequential(
            nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 262))
    def forward(self, x):
        seq_out, _ = self.lstm(x)
        weights = torch.softmax(self.attention(seq_out), dim=1)
        context = torch.sum(seq_out * weights, dim=1)
        return self.classifier(context)
```

**Parameter count:** ~2.9 MB checkpoint size ≈ approx. 750K parameters

---

## 4. TRAINING CONFIGURATION (VERIFIED FROM CODE)

```python
BATCH_SIZE = 64
EPOCHS = 40
PATIENCE = 7                    # Early stopping patience
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VALIDATION_FRACTION = 0.15     # Internal re-split
SEEDS = [42, 123]
NUM_WORKERS = 0
```

**Loss:** `nn.CrossEntropyLoss()` (uniform class weights)  
**Optimizer:** `AdamW(lr=1e-3, weight_decay=1e-4)`  
**Gradient clipping:** `clip_grad_norm_(1.0)`  
**Early stopping criterion:** Validation loss  
**Model selection criterion:** Mean validation macro-F1 across seeds  

---

## 5. VALIDATION SPLIT STRATEGY

The original manifest provides a 'validation' split (340 videos). However, the master evaluation notebook used an **internal re-split**:

```python
VALIDATION_FRACTION = 0.15
# Combined train+validation (3101+340=3441) samples
# 15% held out for internal validation, class-wise stratified
# Classes with single development sample: training only
```

This means the 'validation' split from the manifest was NOT used directly. The 816 test videos were always untouched.

> [!WARNING]
> The internal validation split (15% of 3,441 dev samples) is different from the manifest's official validation split (340 videos). Results on these two validation sets are NOT directly comparable.

---

## 6. DATA SEQUENCE CONSTRUCTION

```python
def make_sequence(feats, flags):
    # feats: (N, T, 2, 21, 3)
    # flags: (N, T, 2)
    sequence = np.concatenate([
        feats.reshape(N, T, 126),   # flatten landmarks
        flags.reshape(N, T, 2)       # hand presence
    ], axis=2)                       # → (N, T, 128)
    return sequence.astype(np.float32)
```

No normalization is applied — raw MediaPipe normalized coordinates used as-is.

---

## 7. STRENGTHS OF EXISTING IMPLEMENTATION

| Strength | Evidence |
|---|---|
| Resumable extraction with per-video checkpoints | checkpoint_is_valid(), atomic writes with os.replace() |
| Batch integrity verification | load_batch_records() with shape/dtype/metadata cross-check |
| Clean handedness slot assignment | Left=0, Right=1 with ambiguous case handling |
| Crop fallback for missed detections | detect_frame() with coordinate back-projection |
| Seed-controlled reproducibility | seed_everything() with 2 seeds |
| Test set strictly isolated | Never used in model selection |
| Split integrity assertions | Verified no overlap between splits |
| Gradient clipping | Prevents exploding gradients |

---

## 8. WEAKNESSES AND REDESIGN PRIORITIES

| Weakness | Severity | Action |
|---|---|---|
| Monolithic notebook — no modular Python src | HIGH | Refactor into src/ modules |
| Colab-specific paths hardcoded | HIGH | Config-driven path management |
| No MediaPipe Holistic/body pose | MEDIUM | Experiment with extended feature set |
| No feature normalization | MEDIUM | Implement wrist-relative normalization, try both |
| No velocity/motion features | MEDIUM | Experiment with delta features |
| No data augmentation | MEDIUM | Implement landmark augmentation pipeline |
| Only BiLSTM+Attention tested systematically | MEDIUM | Add Transformer, TCN, GRU candidates |
| Internal val split overrides manifest val split | MEDIUM | Document and choose consistently |
| No learning rate scheduling | LOW | Add CosineAnnealingLR or ReduceLROnPlateau |
| No mixed precision (FP16) | LOW | Implement when GPU available |
| No MLflow experiment tracking | LOW | Implement with Drive storage |
| No unit tests | LOW | Add test suite |
| Augmentation attempt on 16-frame only | LOW | Augmentation results were inconsistent (val acc dropped) |

---

## 9. AUGMENTATION FINDINGS FROM PREVIOUS EXPERIMENTS

The previous project tested augmentation on 16-frame configuration:

| Config | Mean Val Accuracy | Mean Val Macro F1 |
|---|---:|---:|
| 16-frame, NO augmentation | 29.52% | 25.49% |
| 16-frame, WITH augmentation | 28.14% | 23.83% |

> [!NOTE]
> Augmentation slightly hurt performance on the 16-frame configuration.
> The augmentation strategy was not tested on 32 or 48 frames.
> Details of the augmentation implementation need to be retrieved from the notebook for analysis.

---

## 10. AI4BHARAT PIPELINE RESULTS ON OUR BENCHMARK

The AI4Bharat official pipeline (BlazePose + MediaPipe Hands → JSON → LSTM/BiLSTM/CNN-LSTM) was run on our benchmark. Results were significantly lower than our implementation:

| Model | Test Accuracy |
|---|---:|
| AI4Bharat LSTM | 8.25% |
| AI4Bharat BiLSTM | 0.86% |
| AI4Bharat CNN-LSTM | 10.47% |

This demonstrates that our custom BiLSTM+Attention with hand-only features (50.49%) substantially outperformed the AI4Bharat pipeline on our specific working benchmark configuration.

**Root cause hypothesis for low AI4Bharat results:**
- Their pipeline uses 2D-only pose coordinates with variable-length sequences
- Padding/truncation strategy may not match our uniform sampling
- Their configuration was designed for INCLUDE official split (3,475 train, 817 test) which differs from ours
- Their label mapping may not align perfectly with our 262-class working benchmark

---
*Generated by Antigravity ISL Implementation Review — Stage 1*
