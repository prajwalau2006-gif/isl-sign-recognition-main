# GIT AND VERSION CONTROL POLICY
## Repository Governance for ISL Deep Learning
**Date:** 2026-11-20

---

## 1. GOVERNANCE PRINCIPLES

1. **Code & Small Metadata in Git:** All Python code (`src/`), tests (`tests/`), configs (`configs/`), and documentation (`docs/`) are tracked.
2. **Zero Heavy Media in Git:** Raw video archives (52.85 GB), extracted video directories, and multi-gigabyte feature arrays are strictly excluded via `.gitignore`.
3. **No Secret or Credential Leaks:** Google Drive credentials, OAuth tokens, and API keys are strictly excluded.
4. **Commit Structure:** Semantic commits mapping directly to completed Phase 1 stages.

---

## 2. IGNORED ARTIFACT PATTERNS

- `dataset/raw/*.zip`
- `dataset/extracted/`
- `*.npz`, `*.npy`
- `checkpoints/*.pth` (except small pointer metadata)
- `logs/`
- `scratch/`
- `__pycache__/`, `*.pyc`
- `.ipynb_checkpoints/`

---
*Configured for New GitHub Repository Setup*
