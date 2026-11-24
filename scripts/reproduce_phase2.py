"""
One-command reproduction of Phase 2 (real-time system evaluation + deployable bundle + UI).

Two Python environments are used (see docs/PHASE2_USER_GUIDE.md):
  * training env  (this interpreter: Python 3.14 + CUDA PyTorch)  - experiments, bundle export
  * Phase 2 env   (ISL_RT_PYTHON, default D:\\isl_envs\\rt312\\Scripts\\python.exe: Python 3.12 +
                   MediaPipe 0.10.21 + FastAPI)                     - landmark extraction, server tests

    python scripts/reproduce_phase2.py                 # everything (several hours: Drive video streaming)
    python scripts/reproduce_phase2.py --skip-extract  # reuse data/streams/*.npz (minutes)

Steps (each resumable / skipped when its output exists unless --force):
  1. download CC BY 4.0 new-signer test clips                          scripts/download_test_clips.py
  2. full-frame-rate landmarks (INCLUDE subsets; web clips with pose)  scripts/extract_stream_landmarks.py
  3. body-pose cache from the Drive keypoints                          scripts/build_pose_cache.py
  4. train + evaluate the v3 (body-relative) models                    scripts/train_v2.py, evaluate_v2.py
  5. held-out-class open-set + few-shot experiment (v3)                scripts/phase2_fewshot_openset.py
  6. export bundle -> stream tuning -> export -> new-signer eval -> export
  7. build the web UI (if Node.js is installed)                        scripts/build_web.py
  8. tests in both environments
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.reproduce_all import run, run_tests  # noqa: E402  (shared crash-aware runner)

PY = sys.executable
RT = os.environ.get("ISL_RT_PYTHON", r"D:\isl_envs\rt312\Scripts\python.exe")
P2 = ROOT / "reports" / "phase2"
STREAMS = ROOT / "data" / "streams"


def extract(name_args: list[str], out: str, workers: int):
    if (STREAMS / out).exists():
        print(f"skip extraction ({out} exists)")
        return
    procs = [subprocess.Popen([RT, "scripts/extract_stream_landmarks.py", *name_args, "--shard", str(k),
                               "--num-shards", str(workers)], cwd=ROOT) for k in range(workers)]
    for p in procs:
        p.wait()
    run([RT, "scripts/extract_stream_landmarks.py", *name_args, "--consolidate-only"], STREAMS / out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--workers", type=int, default=6, help="parallel extraction workers (Drive reads are slow)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not Path(RT).exists():
        sys.exit(f"Phase 2 environment not found at {RT}; see docs/PHASE2_USER_GUIDE.md or set ISL_RT_PYTHON")

    if not a.skip_extract:
        run([PY, "scripts/download_test_clips.py"], ROOT / "data" / "manifests" / "test_clips_manifest.json")
        testdata = os.environ.get("ISL_TESTDATA_DIR", r"D:\isl_testdata")
        # INCLUDE clips at full frame rate (hands; body pose is added from the Drive keypoints below)
        extract(["--source", "include", "--split", "test", "--sample", "240"], "include_test_s240_fullrate.npz", a.workers)
        extract(["--source", "include", "--split", "val", "--sample", "120"], "include_val_s120_fullrate.npz", a.workers)
        # web clips from new signers: hands + body pose
        # hand-cropped emergency clips show almost no body: hands only (the bundle pads the pose)
        extract(["--source", "folder", "--folder", f"{testdata}/emergency", "--name", "emergency"],
                "emergency_fullrate.npz", a.workers)
        for name, folder, side in [("emergency_raw", "emergency_raw", "1280"), ("islvt", "islvt", "960")]:
            extract(["--source", "folder", "--folder", f"{testdata}/{folder}", "--name", name, "--with-pose",
                     "--max-side", side], f"{name}_pose_fullrate.npz", a.workers)

    # v3 = body-relative features: pose cache -> training -> evaluation
    if a.force or not (ROOT / "data" / "pose_48.npy").exists():
        run([PY, "scripts/build_pose_cache.py"], ROOT / "data" / "pose_48.npy")
    run([PY, "scripts/build_stream_pose.py"], STREAMS / "include_test_s240_pose_fullrate.npz")
    models = ["MLP", "CNN", "LSTM", "CNN_LSTM", "BiLSTM_Attention", "CNN_BiLSTM_Attention"]
    run([PY, "scripts/train_v2.py", "--experiment", "v3_main", "--features", "v3", "--models", *models],
        ROOT / "reports" / "v2" / "v3_main" / "COMPLETE.json")
    run([PY, "scripts/evaluate_v2.py", "--experiments", "v3_main"], ROOT / "reports" / "v2" / "v3_main" / "test_metrics.json")
    if a.force or not (P2 / "fewshot_openset_v3.json").exists():
        run([PY, "scripts/phase2_fewshot_openset.py", "--features", "v3"], P2 / "fewshot_openset_v3.json")

    bundle = ROOT / "models" / "live_bundle" / "bundle.json"
    export = [PY, "scripts/export_live_bundle.py", "--experiment", "v3_main"]
    run(export, bundle)
    run([PY, "scripts/phase2_stream_eval.py"], P2 / "stream_eval_v3.json")
    run(export, bundle)
    run([PY, "scripts/phase2_newsigner_eval.py"], P2 / "newsigner_eval_v3.json")
    run(export, bundle)

    if shutil.which("npm") or shutil.which("npm.cmd"):
        run([PY, "scripts/build_web.py"], ROOT / "app" / "web" / "dist" / "index.html")
    else:
        print("Node.js not found: keeping the committed app/web/dist build")
    run_tests()
    run([RT, "-m", "pytest", "tests/test_realtime.py", "-q"])
    print("\nPhase 2 reproduced. Start the app:  " + RT + " -m uvicorn app.server.main:app --port 8000")


if __name__ == "__main__":
    main()
