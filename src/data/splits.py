"""
Dataset loading and the persisted train / val / test split.

Split protocol (unchanged from the original benchmark so results stay
comparable):
  * test  = the 816 videos marked ``test`` in the canonical manifest
            (locked; never used for fitting, scaling, early stopping,
            model selection or ensemble weighting)
  * train / val = stratified 85 / 15 split of the remaining 3,441
            development videos, per class, RNG seed 2026

The split is written to ``data/manifests/split_v2.csv`` the first time it is
generated so every teammate trains on identical partitions, and it is
re-verified against the generator on every load.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import paths

VALIDATION_FRACTION = 0.15
SPLIT_SEED = 2026


def load_manifest() -> pd.DataFrame:
    m = pd.read_csv(paths.manifest_path())
    assert m["video_id"].is_unique, "video_id must be unique"
    return m


def class_list(manifest: pd.DataFrame) -> list[str]:
    """Sorted class names; index = label id (matches sklearn LabelEncoder)."""
    return sorted(manifest["label"].astype(str).unique().tolist())


def encode_labels(manifest: pd.DataFrame, classes: list[str]) -> np.ndarray:
    lut = {c: i for i, c in enumerate(classes)}
    return manifest["label"].astype(str).map(lut).to_numpy(np.int64)


def _generate_split(manifest: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    split = np.where(manifest["split"].eq("test").to_numpy(), "test", "train").astype(object)
    dev = np.flatnonzero(manifest["split"].isin(["train", "validation"]).to_numpy())
    rng = np.random.default_rng(SPLIT_SEED)
    for cid in range(int(y.max()) + 1):
        c_inds = dev[y[dev] == cid].copy()
        rng.shuffle(c_inds)
        n = len(c_inds)
        if n > 1:
            n_val = min(max(1, int(round(n * VALIDATION_FRACTION))), n - 1)
            split[c_inds[:n_val]] = "val"
    return split


def load_split(manifest: pd.DataFrame, y: np.ndarray) -> dict[str, np.ndarray]:
    expected = _generate_split(manifest, y)
    sp = paths.split_path()
    if sp.exists():
        df = pd.read_csv(sp)
        assert df["video_id"].tolist() == manifest["video_id"].tolist(), "split_v2.csv out of sync with manifest"
        assert (df["split"].to_numpy() == expected).all(), "split_v2.csv differs from the generator"
    else:
        pd.DataFrame({"video_id": manifest["video_id"], "split": expected}).to_csv(sp, index=False)
    idx = {k: np.flatnonzero(expected == k) for k in ("train", "val", "test")}
    assert not (set(idx["train"]) & set(idx["val"])), "train/val overlap"
    assert not (set(idx["train"]) & set(idx["test"])) and not (set(idx["val"]) & set(idx["test"])), "test leakage"
    return idx


def load_raw_frames(feature_set: str) -> np.ndarray:
    """Raw per-frame input for a feature set: (N, 48, 128) hands, or (N, 48, 194) hands + pose for v3."""
    raw = load_raw_landmarks()
    if feature_set != "v3":
        return raw
    p = paths.pose_cache_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `python scripts/build_pose_cache.py` first.")
    from src.data.features_v3 import fill_pose
    pose = np.load(p).reshape(len(raw), raw.shape[1], 66)
    return fill_pose(np.concatenate([raw, pose], -1).astype(np.float32))


def load_raw_landmarks() -> np.ndarray:
    """Raw (N, 48, 128) landmarks aligned row-for-row with the manifest."""
    p = paths.landmarks_cache_path()
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Run `python scripts/build_landmark_cache.py` (needs the Drive NPZ batches) "
            "or set ISL_DATA_DIR to the shared data folder.")
    with open(p, "rb") as f:
        arr = np.load(f)
    assert arr.ndim == 3 and arr.shape[2] == 128, f"unexpected landmark cache shape {arr.shape}"
    return arr.astype(np.float32)


def dataset_summary(manifest, idx) -> dict:
    return {k: int(len(v)) for k, v in idx.items()} | {"classes": int(manifest["label"].nunique())}


if __name__ == "__main__":
    m = load_manifest()
    cls = class_list(m)
    y = encode_labels(m, cls)
    print(json.dumps(dataset_summary(m, load_split(m, y)), indent=2))
