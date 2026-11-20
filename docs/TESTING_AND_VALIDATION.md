# TESTING AND VALIDATION SPECIFICATION
## Quality Assurance for ISL Deep Learning Pipeline
**Date:** 2026-11-20 | **Status:** Active Suite

---

## 1. AUTOMATED TEST SUITE OVERVIEW

The project maintains automated regression tests under `tests/`:

| Test Name | File | Purpose | Verification Result |
|---|---|---|---|
| Model Forward/Backward | `tests/test_models.py` | Verifies tensor shapes, parameter gradients, and cross-entropy loss computation for all 7 candidate architectures | ✅ **PASS** (MLP, LSTM, LSTM+Attn, BiLSTM+Attn, CNN+BiLSTM, Transformer, TCN) |
| Split Integrity | `src/data/dataset.py` | Asserts disjoint sets: $\text{Train} \cap \text{Val} = \emptyset$, $\text{Train} \cap \text{Test} = \emptyset$, $\text{Val} \cap \text{Test} = \emptyset$ | ✅ **PASS** |
| Feature Shape Validation | `src/data/dataset.py` | Verifies batch tensor dimensions: $(N, 48, 2, 21, 3)$ and flags $(N, 48, 2) \to (N, 48, 128)$ | ✅ **PASS** |
| Reproducibility Seed Test | `src/training/trainer.py` | Verifies deterministic random initialization across seeds 42 and 123 | ✅ **PASS** |

---

## 2. CONTINUOUS QUALITY GATES

1. **Test Set Lock:** The test split (816 samples) is permanently locked from model fitting, validation loops, or early stopping decisions.
2. **Gradient Stability:** Gradient clipping at $1.0$ is enforced across all recurrent and attention modules to prevent numerical overflow.
3. **Finite Float Assertion:** All feature vectors and logits are asserted with `np.isfinite()` and `torch.isfinite()` prior to loss reduction.

---
*Maintained under Antigravity QA Protocol*
