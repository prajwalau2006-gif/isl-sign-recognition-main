"""
Dataset loader and sequence builder for ISL landmark features.
"""
import os
import glob
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional, Dict, Any
from sklearn.preprocessing import LabelEncoder

class ISLFeatureDataset(Dataset):
    """
    PyTorch Dataset serving pre-extracted MediaPipe sequences (T, 128).
    """
    def __init__(self, sequences: np.ndarray, labels: np.ndarray, augmenter=None):
        self.sequences = sequences.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.augmenter = augmenter

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = self.sequences[idx]
        if self.augmenter is not None:
            seq = self.augmenter(seq)
        return torch.from_numpy(seq), torch.tensor(self.labels[idx], dtype=torch.long)


def load_cached_feature_batches(batch_dir: str, expected_frames: int = 48) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Loads all NPZ batch files from Drive with explicit binary handles.
    Returns:
    - feats: (N, T, 2, 21, 3)
    - flags: (N, T, 2)
    - metadata_df: DataFrame
    """
    batch_files = sorted(glob.glob(os.path.join(batch_dir, "batch_*.npz")))
    if not batch_files:
        raise FileNotFoundError(f"No batch_*.npz files in {batch_dir}")

    all_feats = []
    all_flags = []
    all_indices = []
    metadata_list = []

    for b_idx, bp in enumerate(batch_files):
        with open(bp, "rb") as f:
            with np.load(f, allow_pickle=False) as z:
                all_feats.append(z["features"])
                all_flags.append(z["flags"])
                all_indices.extend(z["indices"].tolist())
                md = json.loads(str(z["metadata"].item()))
                metadata_list.extend(md)
        if (b_idx + 1) % 50 == 0 or (b_idx + 1) == len(batch_files):
            print(f"    Loaded {b_idx + 1}/{len(batch_files)} batches...", flush=True)

    feats = np.concatenate(all_feats, axis=0).astype(np.float32)
    flags = np.concatenate(all_flags, axis=0).astype(np.float32)
    metadata_df = pd.DataFrame(metadata_list)

    assert feats.shape[1] == expected_frames, f"Frame count mismatch: {feats.shape[1]} vs {expected_frames}"
    return feats, flags, metadata_df


def flatten_to_sequences(feats: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """
    Converts (N, T, 2, 21, 3) + flags (N, T, 2) into (N, T, 128).
    """
    N, T = feats.shape[:2]
    coords_flat = feats.reshape(N, T, 126)
    seq = np.concatenate([coords_flat, flags.reshape(N, T, 2)], axis=2)
    return seq.astype(np.float32)
