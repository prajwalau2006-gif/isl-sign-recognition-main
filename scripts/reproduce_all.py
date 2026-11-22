"""
One-command reproduction of the corrected Phase 1 pipeline.

    python scripts/reproduce_all.py --quick   # ~2 min sanity check (1 model, 1 seed, 5 epochs)
    python scripts/reproduce_all.py           # full: 27 main runs + 18 ablation runs (~2-3 h on an RTX 2050)

Stages (each is resumable - rerun after any interruption):
  1. unit tests                      tests/
  2. integrity audit                 scripts/audit_phase1_integrity.py
  3. main benchmark training         scripts/train_v2.py           (9 models x 3 seeds)
  4. ablation training               A0 legacy -> A1 +features -> A2 +augmentation
  5. locked test evaluation          scripts/evaluate_v2.py
  6. tables & figures                scripts/build_phase1_report.py

Unlike the previous reproduce_all.py (now scripts/legacy/reproduce_all.py),
which only re-printed numbers saved in a JSON file, this script retrains and
re-evaluates every model from the landmark cache.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ABL_MODELS = ["BiLSTM_Attention", "CNN_BiLSTM_Attention"]
OLD_SCHEDULE = ["training.epochs=40", "training.weight_decay=0.0001", "training.warmup_epochs=0",
                "training.patience=10", "training.selection=loss"]


# Known Windows issue (PyTorch 2.14.1 + cuDNN 9.10): a process that trained or ran cuDNN LSTMs can
# crash while exiting with status 0xC0000409 AFTER all its outputs are written. Reproduced with a
# 15-line script; it disappears when cuDNN is disabled. That exit status is accepted as success only
# if the step's completion file was (re)written during this step.
CUDNN_EXIT_CRASH = 0xC0000409


def run(args: list[str], marker: Path | None = None):
    print("\n>>>", " ".join(args), flush=True)
    t0 = time.time()
    rc = subprocess.run(args, cwd=ROOT).returncode
    if rc == 0:
        return
    if (rc & 0xFFFFFFFF) == CUDNN_EXIT_CRASH and marker is not None and marker.exists() \
            and marker.stat().st_mtime >= t0 - 1:
        print(f"    note: exit status 0xC0000409 after completion (known cuDNN exit crash); "
              f"{marker.relative_to(ROOT)} was written, so the step succeeded.", flush=True)
        return
    raise SystemExit(f"step failed with exit status {rc}: {' '.join(args)}")


def done(exp: str) -> Path:
    return ROOT / "reports" / "v2" / exp / "COMPLETE.json"


def evaluated(exp: str) -> Path:
    return ROOT / "reports" / "v2" / exp / "test_metrics.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()

    run([PY, "scripts/verify_data.py"])
    if not a.skip_tests:
        run([PY, "-m", "pytest", "tests", "-q"])
    run([PY, "scripts/audit_phase1_integrity.py"], ROOT / "reports" / "audit" / "phase1_integrity_audit.json")

    if a.quick:
        run([PY, "scripts/train_v2.py", "--experiment", "quick_check", "--models", "CNN_BiLSTM_Attention",
             "--seeds", "42", "--epochs", "5", "--force"], done("quick_check"))
        run([PY, "scripts/evaluate_v2.py", "--experiments", "quick_check"], evaluated("quick_check"))
        print("\nQuick check finished: see reports/v2/quick_check/comparison_table.md")
        return

    run([PY, "scripts/train_v2.py"], done("v2_main"))
    run([PY, "scripts/train_v2.py", "--experiment", "ablation_A0_legacy", "--models", *ABL_MODELS,
         "--features", "legacy374", "--no-gap-fill", "--no-aug", "--set", *OLD_SCHEDULE], done("ablation_A0_legacy"))
    run([PY, "scripts/train_v2.py", "--experiment", "ablation_A1_features", "--models", *ABL_MODELS,
         "--no-aug", "--set", *OLD_SCHEDULE], done("ablation_A1_features"))
    run([PY, "scripts/train_v2.py", "--experiment", "ablation_A2_features_aug", "--models", *ABL_MODELS,
         "--set", *OLD_SCHEDULE], done("ablation_A2_features_aug"))
    run([PY, "scripts/evaluate_v2.py", "--experiments", "v2_main", "ablation_A0_legacy",
         "ablation_A1_features", "ablation_A2_features_aug"], evaluated("ablation_A2_features_aug"))
    run([PY, "scripts/build_phase1_report.py"])
    print("\nDone. Results: reports/v2/PHASE1_RESULTS.md")


if __name__ == "__main__":
    main()
