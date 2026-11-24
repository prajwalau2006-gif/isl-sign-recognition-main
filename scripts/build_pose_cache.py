"""
Build the body-pose cache (v3) from the AI4Bharat MediaPipe keypoints already on Drive.

Source: ISL_Sign_Recognition/AI4Bharat_Experiments/extracted_keypoints/ai4bharat_json/
        (4,284 INCLUDE videos; per frame 33 MediaPipe pose points (x, y) + hands).
Only the POSE is used; hands keep coming from our own verified extractor
(data/features_48_flattened.npy), so hands stay identical to the live system.

Alignment: each JSON has exactly the same frame count as the video our hand extractor read
(checked: n_frames == total_video_frames), so the 48 training frames are taken at the same
indices np.linspace(0, n - 1, 48).round() as the hand landmarks.

Outputs (data/, git-ignored, ~40 MB):
  pose_48.npy            (4257, 48, 33, 2) float32, aligned row-for-row with the manifest
  pose_fullrate.npz      every frame of every video (for continuous-stream evaluation)

    python scripts/build_pose_cache.py [--workers 12]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import paths

KP_ROOT = Path(os.environ.get("ISL_POSE_JSON_ROOT", ROOT.parent / "ISL_Sign_Recognition" / "AI4Bharat_Experiments" /
                              "extracted_keypoints"))


def load_one(fp: Path):
    with open(fp, encoding="utf-8") as f:
        j = json.load(f)
    n = int(j["n_frames"])
    pose = np.zeros((n, 33, 2), np.float32)           # frames without a detected pose stay 0
    for t, (xs, ys) in enumerate(zip(j["pose_x"], j["pose_y"])):
        if xs is not None and ys is not None and len(xs) == 33 and len(ys) == 33:
            pose[t, :, 0], pose[t, :, 1] = xs, ys
    return np.nan_to_num(pose, nan=0.0), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    m = pd.read_csv(paths.manifest_path())
    em = pd.read_csv(KP_ROOT / "extraction_manifest.csv")
    em["rel"] = em["video_path"].str.split("/dataset/extracted/").str[1]
    em["local"] = em["feature_path"].str.split("/extracted_keypoints/").str[1]
    mm = m.merge(em[["rel", "local", "status"]], left_on="video_path", right_on="rel", how="left", validate="one_to_one")
    assert mm["local"].notna().all() and (mm["status"] == "completed").all(), "pose keypoints missing for some videos"

    # frame counts of the hand extraction (to verify alignment)
    import glob
    totals = {}
    for fp in sorted(glob.glob(str(paths.npz_batch_dir() / "batch_*.npz"))):
        with open(fp, "rb") as fh, np.load(fh, allow_pickle=False) as z:
            for r in json.loads(str(z["metadata"].item())):
                totals[r["index"]] = r["total_video_frames"]

    files = [KP_ROOT / p for p in mm["local"]]
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(load_one, files))
    pose48 = np.zeros((len(m), 48, 33, 2), np.float32)
    mismatches = 0
    full, lengths = [], []
    for i, (pose, n) in enumerate(results):
        if n != totals.get(i, n) or len(pose) != n:
            mismatches += 1
        sel = np.linspace(0, len(pose) - 1, 48).round().astype(int)
        pose48[i] = pose[sel]
        full.append(pose)
        lengths.append(len(pose))
    out = paths.data_dir()
    np.save(out / "pose_48.npy", pose48)
    np.savez_compressed(out / "pose_fullrate.npz", pose=np.concatenate(full), lengths=np.asarray(lengths, np.int64))
    detected = (pose48[..., 11, 0] > 0).mean()
    print(f"pose cache: {pose48.shape}, frame-count mismatches: {mismatches}, frames with shoulders detected: {detected:.3f}")


if __name__ == "__main__":
    main()
