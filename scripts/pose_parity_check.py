"""
Live-pose parity check (v3): the model was trained with body pose from the AI4Bharat MediaPipe keypoints
on Drive, while the live app runs MediaPipe PoseLandmarker (Tasks API). This script runs the live
extractor on N INCLUDE test clips and compares
  * pose agreement   mean |difference| of shoulder/elbow/wrist/nose points, in shoulder widths
  * predictions      bundle top-1 with Drive pose vs live pose (same hands)

    D:\isl_envs\rt312\Scripts\python scripts/pose_parity_check.py --n 12
Writes reports/phase2/pose_parity.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.extraction.hand_landmarks import extract_video_fullrate
from src.realtime.bundle import ModelBundle

PTS = [0, 11, 12, 13, 14, 15, 16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    s = np.load(ROOT / "data" / "streams" / "include_test_s240_pose_fullrate.npz")
    meta = json.loads(str(s["meta"]))
    seqs = np.split(s["landmarks"], np.cumsum(s["lengths"])[:-1])
    video_root = Path(os.environ.get("ISL_VIDEO_ROOT", ROOT.parent / "ISL_Sign_Recognition" / "dataset" / "extracted"))
    b = ModelBundle(ROOT / "models" / "live_bundle")
    names = b.display
    rng = np.random.default_rng(0)
    rows = []
    for i in rng.choice(len(meta), size=min(a.n, len(meta)), replace=False):
        mt, drive = meta[i], seqs[i]
        live, _ = extract_video_fullrate(video_root / mt["video_path"], with_pose=True)
        n = min(len(live), len(drive))
        dp, lp = drive[:n, 128:].reshape(n, 33, 2), live[:n, 128:].reshape(n, 33, 2)
        ok = (dp[:, 11, 0] > 0) & (lp[:, 11, 0] > 0) & (dp[:, 12, 0] > 0) & (lp[:, 12, 0] > 0)
        sw = np.linalg.norm(dp[:, 11] - dp[:, 12], axis=-1)
        err = (np.linalg.norm(dp[:, PTS] - lp[:, PTS], axis=-1)[ok] / sw[ok, None]).mean(0) if ok.any() else None
        mixed = np.concatenate([drive[:n, :128], live[:n, 128:]], 1)
        p_drive, p_live, p_all_live = b.predict_segments([drive[:n], mixed, live[:n]])
        top = lambda p: int(p.top[0][0])
        y = b.classes.index(mt["label"])
        rows.append({"video": mt["video_path"], "label": names[y], "frames": int(n),
                     "ok_drive_pose": top(p_drive) == y, "ok_live_pose": top(p_live) == y,
                     "ok_live_hands_and_pose": top(p_all_live) == y,
                     "pose_err_sw": None if err is None else dict(zip(map(str, PTS), np.round(err, 3).tolist())),
                     "pred_drive_pose": names[top(p_drive)], "pred_live_pose": names[top(p_live)],
                     "pred_live_hands_and_pose": names[top(p_all_live)]})
        print(json.dumps(rows[-1]), flush=True)
    acc = lambda k: float(np.mean([r[k] for r in rows]))
    errs = [np.mean(list(r["pose_err_sw"].values())) for r in rows if r["pose_err_sw"]]
    out = {"clips": len(rows), "mean_pose_error_shoulder_widths": float(np.mean(errs)) if errs else None,
           "top1_drive_pose": acc("ok_drive_pose"), "top1_live_pose": acc("ok_live_pose"),
           "top1_live_hands_and_pose": acc("ok_live_hands_and_pose"), "rows": rows}
    (ROOT / "reports" / "phase2" / "pose_parity.json").write_text(json.dumps(out, indent=2))
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
