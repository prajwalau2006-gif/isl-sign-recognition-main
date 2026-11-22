"""
Rebuild data/features_48_flattened.npy (raw hand landmarks, N x 48 x 128) from
the per-video NPZ batches produced by the original MediaPipe extraction
(Colab notebook ISL_INCLUDE_Master_Evaluation.ipynb, "RESUMABLE 32/48-FRAME
EXTRACTION" cell).

Checks before writing:
  * every manifest row is present exactly once, in manifest order
  * NPZ metadata video_path / label / split match the canonical manifest
  * landmarks finite, flags in {0, 1}, 48 frames per video

    python scripts/build_landmark_cache.py              # writes to data/ (refuses to overwrite)
    python scripts/build_landmark_cache.py --verify-only  # compare against the existing cache
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import paths
from src.data.splits import load_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    m = load_manifest()
    files = sorted(glob.glob(str(paths.npz_batch_dir() / "batch_*.npz")))
    if not files:
        sys.exit(f"No batch_*.npz in {paths.npz_batch_dir()} (set ISL_NPZ_BATCH_DIR)")
    feats, flags, inds, md = [], [], [], []
    for fp in files:
        with open(fp, "rb") as f, np.load(f, allow_pickle=False) as z:
            feats.append(z["features"]); flags.append(z["flags"])
            inds += z["indices"].tolist(); md += json.loads(str(z["metadata"].item()))
    F, G = np.concatenate(feats), np.concatenate(flags)
    order = np.argsort(inds)
    assert sorted(inds) == list(range(len(m))), "NPZ indices do not cover the manifest exactly once"
    F, G, md = F[order], G[order], [md[i] for i in order]
    assert F.shape[1:] == (48, 2, 21, 3) and np.isfinite(F).all() and np.isin(G, [0, 1]).all()
    for col in ("video_path", "label", "split"):
        bad = sum(r[col] != v for r, v in zip(md, m[col]))
        assert bad == 0, f"{bad} rows disagree with the manifest on '{col}'"
    cache = np.concatenate([F.reshape(len(F), 48, 126), G.reshape(len(G), 48, 2).astype(np.float32)], 2).astype(np.float32)
    print(f"rebuilt cache {cache.shape} from {len(files)} batches; metadata matches manifest")

    out = paths.landmarks_cache_path()
    if a.verify_only:
        same = np.array_equal(np.load(out), cache)
        print("existing cache identical:", same)
        sys.exit(0 if same else 1)
    if out.exists() and not a.overwrite:
        sys.exit(f"{out} exists; use --verify-only or --overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npy")
    np.save(tmp, cache)
    os.replace(tmp, out)
    print("written", out)


if __name__ == "__main__":
    main()
