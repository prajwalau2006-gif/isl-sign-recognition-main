"""
Parity test: re-extract a sample of INCLUDE videos with src/extraction/hand_landmarks.py
and compare against the training landmark cache. Proves that the extractor in the repo
(and therefore the Phase 2 live pipeline) produces the same features the models were
trained on.

Run in the MediaPipe environment (Python 3.12), from the repo root:
    D:\\isl_envs\\rt312\\Scripts\\python scripts/landmark_parity_test.py --n 24

Reads videos from <Drive>/ISL_Sign_Recognition/dataset/extracted (read-only) or ISL_VIDEO_ROOT.
Writes reports/audit/landmark_parity.json. Nothing is written next to the videos.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.extraction.hand_landmarks import MP_VERSION_USED_FOR_TRAINING, extract_video, to_sequence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import mediapipe as mp

    data_dir = Path(os.environ.get("ISL_DATA_DIR", ROOT / "data"))
    m = pd.read_csv(data_dir / "manifests" / "canonical_manifest.csv")
    cache = np.load(data_dir / "features_48_flattened.npy", mmap_mode="r")
    video_root = Path(os.environ.get("ISL_VIDEO_ROOT", ROOT.parent / "ISL_Sign_Recognition" / "dataset" / "extracted"))

    rng = np.random.default_rng(a.seed)
    # one video per category first, then random fill
    picks = [int(rng.choice(g.index)) for _, g in m.groupby("category")]
    rest = [i for i in rng.permutation(len(m)) if i not in picks]
    picks = (picks + rest)[: a.n]

    rows, new_seqs = [], []
    for i in picks:
        vp = video_root / m.loc[i, "video_path"]
        t0 = time.time()
        feats, flags, stats = extract_video(vp)
        new = to_sequence(feats, flags)
        new_seqs.append(new)
        old = np.asarray(cache[i])
        both = (old[:, 126:] > 0.5) & (new[:, 126:] > 0.5)
        flag_agree = float((old[:, 126:] == new[:, 126:]).mean())
        diffs = []
        for h in range(2):
            sel = both[:, h]
            if sel.any():
                diffs.append(np.abs(old[sel, h * 63:(h + 1) * 63] - new[sel, h * 63:(h + 1) * 63]))
        d = np.concatenate([x.ravel() for x in diffs]) if diffs else np.array([np.nan])
        rows.append({"index": int(i), "video": m.loc[i, "video_path"], "flag_agreement": flag_agree,
                     "coord_mean_abs_diff": float(np.nanmean(d)), "coord_max_abs_diff": float(np.nanmax(d)),
                     "bit_identical": bool(np.array_equal(old, new)), "seconds": round(time.time() - t0, 1)})
        print(f"{i:5d} {m.loc[i,'video_path'][:45]:45s} flags {flag_agree*100:5.1f}%  "
              f"mean|d| {rows[-1]['coord_mean_abs_diff']:.2e}  identical {rows[-1]['bit_identical']}", flush=True)

    df = pd.DataFrame(rows)
    out = {"mediapipe_version": mp.__version__, "training_mediapipe_version": MP_VERSION_USED_FOR_TRAINING,
           "videos": len(df), "bit_identical_videos": int(df.bit_identical.sum()),
           "mean_flag_agreement": float(df.flag_agreement.mean()),
           "median_coord_mean_abs_diff": float(df.coord_mean_abs_diff.median()),
           "max_coord_abs_diff": float(df.coord_max_abs_diff.max()), "per_video": rows}
    (ROOT / "reports" / "audit").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "audit" / "landmark_parity.json").write_text(json.dumps(out, indent=2))
    # Re-extracted sequences (small) so the training env can check model predictions on them:
    #   python scripts/parity_prediction_check.py
    np.savez_compressed(ROOT / "reports" / "audit" / "landmark_parity_sequences.npz",
                        indices=np.asarray(picks, np.int64), sequences=np.stack(new_seqs).astype(np.float32))
    print(json.dumps({k: v for k, v in out.items() if k != "per_video"}, indent=2))


if __name__ == "__main__":
    main()
