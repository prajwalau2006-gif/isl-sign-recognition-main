# DATASET SOURCE AND STORAGE AUDIT
## Indian Sign Language Recognition — INCLUDE Dataset
**Date:** 2026-11-20 | **Status:** Verified

---

## 1. DATASET IDENTITY

**Dataset Name:** INCLUDE — Indian Sign Language Dataset  
**Source:** AI4Bharat / IIT Madras  
**Original Paper:** "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition"  
Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, Mitesh M. Khapra  
ACM Multimedia 2020 | DOI: https://doi.org/10.1145/3394171.3413528  
**Official Repository:** https://github.com/AI4Bharat/INCLUDE  
**HuggingFace:** https://huggingface.co/datasets/ai4bharat/INCLUDE  

---

## 2. OFFICIAL DATASET STATISTICS

| Property | Official Value |
|---|---|
| Total videos | ~4,287–4,292 |
| Total classes | 263 word signs |
| Categories | 15 semantic domains |
| Total frames | ~270,000 |
| Signers | Multiple (deaf students + experienced signers) |
| Official training split | 3,475 videos |
| Official test split | 817 videos |

**INCLUDE-50:** Subset of 50 frequently occurring classes  
- Train: 766 videos | Test: 192 videos

---

## 3. OUR WORKING BENCHMARK

> [!NOTE]
> Our working benchmark differs from the official INCLUDE statistics.
> These differences arose from dataset inspection, label conflict resolution, and exclusion of unassigned videos.

| Property | Our Working Benchmark |
|---|---|
| Working videos | **4,257** |
| Working classes | **262** (1 class fewer than official 263) |
| Categories | 15 |
| Training videos | 3,101 |
| Validation videos | 340 |
| Testing videos | 816 |

**Explanation of differences:**
- 33 videos have metadata label conflicts (folder label used as resolution)
- 27 videos under Extra/ directory excluded (no assigned split in metadata)
- Some videos from the full dataset may be excluded due to path/metadata issues

> [!IMPORTANT]
> These counts must be independently re-verified before use in the new project.
> Do NOT present our working benchmark numbers as the official INCLUDE statistics.

---

## 4. PHYSICAL STORAGE LOCATIONS

### 4.1 Raw Archives — Read-Only
| Location | Path | Size | Status |
|---|---|---|---|
| **New workspace (primary)** | `D:\G Cache\My Drive\ISL_Antigravity_Workspace\dataset\raw\` | 52.85 GB | ✅ 44 ZIPs present |
| Previous project (duplicate) | `D:\G Cache\My Drive\ISL_Sign_Recognition\dataset\raw\` | ~52 GB | ✅ Partial (not all categories) |

### 4.2 Extracted Videos
| Location | Path | Status |
|---|---|---|
| **Previous project** | `D:\G Cache\My Drive\ISL_Sign_Recognition\dataset\extracted\` | ✅ Extracted (used for all previous work) |
| New workspace | `D:\G Cache\My Drive\ISL_Antigravity_Workspace\dataset\extracted\` | ❌ EMPTY |

### 4.3 Extracted Feature Batches (NPZ format)
| Feature Set | Path | Frame Count | Status |
|---|---|---|---|
| 16-frame (batch) | `ISL_Sign_Recognition/features/improved_extraction/full_run/batches/` | 16 | ✅ All 4,257 videos |
| 32-frame (batch) | `ISL_Sign_Recognition/features/frame_comparison_32/batches/` | 32 | ✅ All 4,257 videos |
| 48-frame (batch) | `ISL_Sign_Recognition/features/frame_comparison_48/batches/` | 48 | ✅ All 4,257 videos |

### 4.4 Model Checkpoints
| Path | Count | Size |
|---|---|---|
| `ISL_Sign_Recognition/models/` | 5 original + 11 master eval | ~16 × 2.9 MB = ~46 MB total |

### 4.5 AI4Bharat JSON Keypoints
| Path | Videos |
|---|---|
| `ISL_Sign_Recognition/AI4Bharat_Experiments/extracted_keypoints/ai4bharat_json/` | 4,284 videos |

---

## 5. WHY THE EXTRACTED FOLDER IS EMPTY

The new workspace (`ISL_Antigravity_Workspace`) was set up fresh with only the raw ZIP archives copied into `dataset/raw/`. No extraction was performed. The extraction was done in the previous Colab project session and stored in `ISL_Sign_Recognition/dataset/extracted/`.

**Decision:** The new project will reference the already-extracted videos from `ISL_Sign_Recognition/dataset/extracted/` for feature extraction/validation. No re-extraction of 52+ GB is required unless the extracted files are found to be incomplete or corrupted.

---

## 6. STORAGE BUDGET ANALYSIS

| Item | Location | Size | Persistent |
|---|---|---|---|
| Raw ZIPs | Drive workspace | 52.85 GB | ✅ Already on Drive |
| Extracted videos | Drive ISL_Sign_Recognition | ~56 GB | ✅ Already on Drive |
| Feature NPZ (16fr) | Drive ISL_Sign_Recognition | ~2–3 GB | ✅ Already on Drive |
| Feature NPZ (32fr) | Drive ISL_Sign_Recognition | ~4–5 GB | ✅ Already on Drive |
| Feature NPZ (48fr) | Drive ISL_Sign_Recognition | ~6–7 GB | ✅ Already on Drive |
| Model checkpoints | Drive ISL_Sign_Recognition | ~50 MB | ✅ Already on Drive |
| **New project artifacts** | Drive ISL_Antigravity_Workspace | TBD | 🔄 Growing |
| **Local temp cache** | Laptop SSD | <1 GB currently | ⚠️ Monitor |

**Local 25 GB limit:** Currently ~0 GB used by project. No extraction performed.

---

## 7. ZIP INTERNAL STRUCTURE

Verified by inspection of three ZIPs:
```
Category/
  sign_label/
    MVI_XXXX.MOV
    MVI_YYYY.MOV
    ...
```

Example from Adjectives_1of8.zip:
```
Adjectives/1. loud/MVI_5177.MOV  (12.4 MB)
Adjectives/1. loud/MVI_5178.MOV  (14.3 MB)
...
```

Average video size: ~10–15 MB (.MOV format)

---

## 8. STORAGE RULES (ACTIVE)

1. ✅ Raw ZIPs in `dataset/raw/` are READ-ONLY — do not modify
2. ✅ Do not extract to laptop SSD unnecessarily
3. ✅ All new project outputs go to `ISL_Antigravity_Workspace/` on Drive
4. ✅ Feature extraction outputs go to Drive, not laptop
5. ✅ Monitor local cache: target < 25 GB
6. ✅ Use existing extracted features before re-extracting
7. ✅ Batch processing only — no bulk local extraction

---

## 9. EXTRACTION PLAN (PENDING APPROVAL)

If fresh extraction is needed:
- **Preferred:** Use pre-existing extracted videos from `ISL_Sign_Recognition/dataset/extracted/`
- **If unavailable:** Stream-extract from ZIPs category by category, batch size ~100 videos
- Estimate ~56 GB Drive space for full extraction
- Local temp: max 1–2 GB at a time per batch
- Always verify extraction with file size check and OpenCV test decode

---
*Generated by Antigravity ISL Storage Audit — Stage 0*
