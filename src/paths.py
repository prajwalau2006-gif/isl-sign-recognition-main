"""
Central path resolution for the ISL project.

Every script resolves files through this module so the repository works from
any checkout location (laptop, teammate's machine, Colab) without editing code.

Resolution order for the data directory:
  1. Environment variable ``ISL_DATA_DIR`` (if set)
  2. ``<project_root>/data``

Resolution order for the legacy NPZ landmark batches (only needed to rebuild
the feature cache from scratch):
  1. Environment variable ``ISL_NPZ_BATCH_DIR``
  2. ``<project_root>/../ISL_Sign_Recognition/features/frame_comparison_48/batches``
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    return Path(os.environ.get("ISL_DATA_DIR", PROJECT_ROOT / "data"))


def manifest_path() -> Path:
    return data_dir() / "manifests" / "canonical_manifest.csv"


def split_path() -> Path:
    """Persisted train / val / test assignment used by the v2 pipeline."""
    return data_dir() / "manifests" / "split_v2.csv"


def landmarks_cache_path() -> Path:
    """Raw MediaPipe hand landmarks, shape (N, 48, 128): 126 coords + 2 presence flags."""
    return data_dir() / "features_48_flattened.npy"


def pose_cache_path() -> Path:
    """Upper-body pose (4257, 48, 33, 2) aligned with the landmark cache (scripts/build_pose_cache.py)."""
    return data_dir() / "pose_48.npy"


def legacy_kinematic_cache_path() -> Path:
    """Legacy 374-D cache used by the original (pre-audit) benchmark."""
    return data_dir() / "features_48_kinematic_374.npy"


def npz_batch_dir() -> Path:
    default = PROJECT_ROOT.parent / "ISL_Sign_Recognition" / "features" / "frame_comparison_48" / "batches"
    return Path(os.environ.get("ISL_NPZ_BATCH_DIR", default))


def reports_dir(*parts: str) -> Path:
    p = PROJECT_ROOT.joinpath("reports", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def checkpoints_dir(*parts: str) -> Path:
    p = PROJECT_ROOT.joinpath("checkpoints", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
