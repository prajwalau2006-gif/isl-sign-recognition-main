"""
Attach full-frame-rate body pose (AI4Bharat MediaPipe keypoints, data/pose_fullrate.npz) to the
full-frame-rate hand streams of INCLUDE clips (data/streams/include_*_fullrate.npz), producing
*_pose_fullrate.npz with 194 values per frame (hands 128 + pose 66) for v3 stream evaluation.
Frames are matched by index; clips whose frame counts differ are reported and trimmed to the shorter.

    python scripts/build_stream_pose.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import paths


def main():
    m = pd.read_csv(paths.manifest_path())
    row_of = {v: i for i, v in enumerate(m["video_id"])}
    z = np.load(paths.data_dir() / "pose_fullrate.npz")
    pose_all = np.split(z["pose"], np.cumsum(z["lengths"])[:-1])
    for name in ["include_test_s240", "include_val_s120"]:
        src = paths.data_dir() / "streams" / f"{name}_fullrate.npz"
        if not src.exists():
            print("skip", name)
            continue
        s = np.load(src)
        meta = json.loads(str(s["meta"]))
        seqs = np.split(s["landmarks"], np.cumsum(s["lengths"])[:-1])
        out, lengths, diffs = [], [], 0
        for hands, mt in zip(seqs, meta):
            pose = pose_all[row_of[mt["video_id"]]].reshape(-1, 66)
            n = min(len(hands), len(pose))
            diffs += int(len(hands) != len(pose))
            out.append(np.concatenate([hands[:n], pose[:n]], 1))
            lengths.append(n)
        np.savez_compressed(paths.data_dir() / "streams" / f"{name}_pose_fullrate.npz",
                            landmarks=np.concatenate(out).astype(np.float32), lengths=np.asarray(lengths, np.int64),
                            meta=np.array(json.dumps(meta)))
        print(f"{name}: {len(out)} clips with pose, frame-count differences: {diffs}")


if __name__ == "__main__":
    main()
