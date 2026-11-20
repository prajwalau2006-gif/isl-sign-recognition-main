# DATASET GOVERNANCE SPECIFICATION
## INCLUDE Indian Sign Language Benchmark
**Document ID:** GOV-ISL-001 | **Version:** 1.0 | **Date:** 2026-11-20

---

## 1. PURPOSE AND SCOPE

This document defines the data governance, provenance, integrity validation, and partition protocols for the Indian Sign Language (ISL) recognition benchmark derived from the AI4Bharat INCLUDE dataset.

---

## 2. CANONICAL MANIFEST DEFINITION

The canonical manifest is saved at:
[`data/manifests/canonical_manifest.csv`](file:///D:/G%20Cache/My%20Drive/ISL_Antigravity_Workspace/data/manifests/canonical_manifest.csv)

### Schema:
| Column Name | Data Type | Description | Validation Rule |
|---|---|---|---|
| `video_id` | String | Unique synthetic identifier (`ISL_000000` to `ISL_004256`) | Strictly unique, primary key |
| `video_path` | String | Relative video path within the extracted folder | Non-empty, POSIX/Windows compatible |
| `category` | String | Semantic domain (1 of 15 categories) | Must match canonical category set |
| `label` | String | Word-sign gloss class (1 of 262 classes) | Non-empty, trimmed |
| `split` | String | Dataset partition assignment (`train`, `validation`, `test`) | $\in \{\text{'train'}, \text{'validation'}, \text{'test'}\}$ |
| `metadata_label_conflict` | Boolean | Flag indicating discrepancy between folder name and metadata | True for 33 audited videos |
| `extracted_source_path` | String | Absolute resolvable path to video file on Drive | Must exist on filesystem |

---

## 3. DATASET PROVENANCE AND CONFLICT RESOLUTION

### 3.1 Metadata Label Conflicts (33 Videos)
* **Observation:** 33 unique video paths had discrepant or conflicting metadata labels between the original dataset CSV metadata and directory names.
* **Audit Finding:** The folder-derived label in each of these cases matched the actual signed word upon manual visual inspection.
* **Governance Decision:** The folder-derived label was adopted as the ground truth. Each such instance is explicitly flagged with `metadata_label_conflict = True` in the canonical manifest for transparent auditing.

### 3.2 Excluded Files (27 Videos in "Extra/")
* **Observation:** 27 videos located under an `Extra/` directory lacked split definitions in the original metadata and had incomplete labels.
* **Governance Decision:** Excluded from the working benchmark to guarantee clean, unpolluted evaluation.

---

## 4. PARTITION INTEGRITY AND LEAKAGE CONTROLS

### 4.1 Strict Split Boundary Rules
1. **The Test Set (816 videos) is Strictly Held-Out:**
   - Under no circumstances is any test sample used for model fitting, feature scaling, vocabulary construction, early stopping, or hyperparameter selection.
   - Test evaluation is performed exactly once on the final selected model candidate.
2. **Zero Overlap:**
   - $\text{Train} \cap \text{Validation} = \emptyset$
   - $\text{Train} \cap \text{Test} = \emptyset$
   - $\text{Validation} \cap \text{Test} = \emptyset$
3. **Augmentation Isolation:**
   - Data augmentation is restricted strictly to the training partition dynamically during batch generation. No validation or test samples are ever perturbed.

---
*Governed under Antigravity MLOps & Data Quality Standards*
