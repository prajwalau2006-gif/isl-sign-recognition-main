"""
Corrected (v2) feature engineering for ISL hand-landmark sequences.

Input  : raw MediaPipe hand landmarks, shape (B, T, 128)
           [0:63]    left hand  21 joints x (x, y, z)   (slot 0)
           [63:126]  right hand 21 joints x (x, y, z)   (slot 1)
           [126:128] presence flags (left, right), 1 = hand detected
Output : standardised per-frame feature vectors, shape (B, T, FEATURE_DIM)

Why this replaces the legacy 374-D features (see docs/PHASE1_AUDIT_AND_CORRECTIONS.md):
  * Legacy joints were raw image coordinates in [0, 1]: the same handshape
    produced different vectors depending on where the signer stood and how
    far they were from the camera. v2 separates *where* the hand is
    (wrist position) from *what shape* it makes (wrist-relative,
    scale-normalised joints and unit bone directions).
  * Legacy velocities were computed across frames where a hand was missing
    (coordinates = 0), creating artificial jumps of up to ~0.9 whenever a
    hand appeared or disappeared. v2 masks velocity unless the hand is
    present in both frames, and fills short detection gaps first.
  * Legacy features were never standardised. v2 z-scores every feature with
    statistics fitted on the TRAINING split only and stored inside the model
    checkpoint, so validation / test / live webcam inputs use identical
    scaling with no leakage.

The builder is a torch ``nn.Module`` so it runs on the GPU after on-the-fly
augmentation, and so the exact same transform ships with the checkpoint for
real-time inference in Phase 2.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

NUM_JOINTS = 21
HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (0, 9), (9, 10), (10, 11), (11, 12),   # middle
    (0, 13), (13, 14), (14, 15), (15, 16), # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
]
_PARENTS = [p for p, _ in HAND_BONES]
_CHILDREN = [c for _, c in HAND_BONES]

# Feature layout (per frame). Each block lists (name, dims, hand) where hand is
# 0 = left, 1 = right, 2 = both hands required, -1 = always valid.
FEATURE_BLOCKS = [
    ("wrist_pos_L", 3, 0), ("wrist_pos_R", 3, 1),
    ("shape_L", 60, 0), ("shape_R", 60, 1),
    ("bone_dir_L", 60, 0), ("bone_dir_R", 60, 1),
    ("wrist_vel_L", 3, 0), ("wrist_vel_R", 3, 1),
    ("shape_vel_L", 60, 0), ("shape_vel_R", 60, 1),
    ("inter_hand", 3, 2),
    ("presence", 2, -1),
]
FEATURE_DIM = sum(d for _, d, _ in FEATURE_BLOCKS)  # 377


# ---------------------------------------------------------------------------
# Deterministic pre-processing (numpy, run once at load time)
# ---------------------------------------------------------------------------
def fill_short_gaps(raw: np.ndarray, max_gap: int = 6) -> np.ndarray:
    """Linearly interpolate interior detection gaps of <= ``max_gap`` frames.

    MediaPipe frequently drops a hand for 1-3 frames during fast motion.
    Leaving those frames as all-zero creates fake "hand vanished" events.
    Leading / trailing gaps and long gaps are left untouched (hand truly
    absent). Filled frames get their presence flag set to 1.
    """
    out = raw.copy()
    N, T, _ = raw.shape
    for h in range(2):
        cs = slice(h * 63, (h + 1) * 63)
        flag_idx = 126 + h
        flags = raw[:, :, flag_idx] > 0.5
        for n in range(N):
            present = np.flatnonzero(flags[n])
            if present.size < 2:
                continue
            gaps = np.diff(present)
            for k in np.flatnonzero((gaps > 1) & (gaps <= max_gap + 1)):
                a, b = present[k], present[k + 1]
                w = (np.arange(a + 1, b) - a) / (b - a)
                out[n, a + 1:b, cs] = (1 - w)[:, None] * raw[n, a, cs] + w[:, None] * raw[n, b, cs]
                out[n, a + 1:b, flag_idx] = 1.0
    return out


# ---------------------------------------------------------------------------
# Feature builder (torch)
# ---------------------------------------------------------------------------
def _block_masks(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Per-dimension validity mask (B, T, FEATURE_DIM) for the given presence."""
    both = left * right
    ones = torch.ones_like(left)
    parts = []
    for _, dims, hand in FEATURE_BLOCKS:
        src = {0: left, 1: right, 2: both, -1: ones}[hand]
        parts.append(src.expand(*src.shape[:-1], dims))
    return torch.cat(parts, dim=-1)


def raw_features(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute un-standardised v2 features and their validity mask.

    raw: (B, T, 128) float tensor. Returns (feats, mask), both (B, T, FEATURE_DIM).
    """
    B, T, _ = raw.shape
    pts = raw[..., :126].reshape(B, T, 2, NUM_JOINTS, 3)
    pres = (raw[..., 126:128] > 0.5).float()            # (B, T, 2)
    m = pres[..., None, None]                            # (B, T, 2, 1, 1)

    wrist = pts[:, :, :, 0, :]                           # (B, T, 2, 3)
    centre = torch.tensor([0.5, 0.5, 0.0], device=raw.device, dtype=raw.dtype)
    wrist_pos = (wrist - centre) * pres[..., None]

    # Hand scale = 2-D distance wrist -> middle-finger MCP (joint 9). z from
    # MediaPipe is relative depth and too noisy to use for scale.
    scale = torch.linalg.norm(pts[:, :, :, 9, :2] - wrist[..., :2], dim=-1)
    scale = scale.clamp_min(1e-3)[..., None, None]       # (B, T, 2, 1, 1)
    shape = (pts - wrist[:, :, :, None, :]) / scale * m  # wrist-relative, scale-free
    shape = shape[:, :, :, 1:, :]                        # drop wrist (always 0) -> 20 joints

    bones = pts[:, :, :, _CHILDREN, :] - pts[:, :, :, _PARENTS, :]
    bones = bones / torch.linalg.norm(bones, dim=-1, keepdim=True).clamp_min(1e-6) * m

    # Velocities only where the hand is present in both t and t-1.
    both_t = pres.clone()
    both_t[:, 1:] = pres[:, 1:] * pres[:, :-1]
    both_t[:, 0] = 0.0
    wrist_vel = torch.zeros_like(wrist_pos)
    wrist_vel[:, 1:] = wrist_pos[:, 1:] - wrist_pos[:, :-1]
    wrist_vel = wrist_vel * both_t[..., None]
    shape_vel = torch.zeros_like(shape)
    shape_vel[:, 1:] = shape[:, 1:] - shape[:, :-1]
    shape_vel = shape_vel * both_t[..., None, None]

    inter = (wrist[:, :, 1] - wrist[:, :, 0]) * (pres[..., 0:1] * pres[..., 1:2])

    feats = torch.cat([
        wrist_pos[:, :, 0], wrist_pos[:, :, 1],
        shape[:, :, 0].reshape(B, T, 60), shape[:, :, 1].reshape(B, T, 60),
        bones[:, :, 0].reshape(B, T, 60), bones[:, :, 1].reshape(B, T, 60),
        wrist_vel[:, :, 0], wrist_vel[:, :, 1],
        shape_vel[:, :, 0].reshape(B, T, 60), shape_vel[:, :, 1].reshape(B, T, 60),
        inter,
        pres,
    ], dim=-1)

    # Velocity blocks are valid only where both_t is set; refine the mask.
    mask = _block_masks(pres[..., 0:1], pres[..., 1:2])
    vel_mask = _block_masks(both_t[..., 0:1], both_t[..., 1:2])
    off = 6 + 120 + 120
    mask[..., off:off + 126] = vel_mask[..., off:off + 126]
    return feats, mask


class FeatureBuilderV2(nn.Module):
    """Raw landmarks -> standardised v2 features. Fit on training data only."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(FEATURE_DIM))
        self.register_buffer("std", torch.ones(FEATURE_DIM))
        self.register_buffer("fitted", torch.tensor(False))
        # presence flags are left as 0/1
        keep = torch.ones(FEATURE_DIM, dtype=torch.bool)
        keep[-2:] = False
        self.register_buffer("standardise", keep)

    @property
    def output_dim(self) -> int:
        return FEATURE_DIM

    @torch.no_grad()
    def fit(self, raw_train: torch.Tensor, chunk: int = 512) -> "FeatureBuilderV2":
        s = torch.zeros(FEATURE_DIM, dtype=torch.float64, device=raw_train.device)
        ss = torch.zeros_like(s)
        cnt = torch.zeros_like(s)
        for i in range(0, raw_train.shape[0], chunk):
            f, m = raw_features(raw_train[i:i + chunk])
            f, m = f.double().reshape(-1, FEATURE_DIM), m.double().reshape(-1, FEATURE_DIM)
            s += (f * m).sum(0)
            ss += (f * f * m).sum(0)
            cnt += m.sum(0)
        mean = s / cnt.clamp_min(1)
        var = ss / cnt.clamp_min(1) - mean ** 2
        std = var.clamp_min(1e-8).sqrt()
        self.mean.copy_(torch.where(self.standardise, mean.float(), torch.zeros_like(self.mean)))
        self.std.copy_(torch.where(self.standardise, std.float().clamp_min(1e-4), torch.ones_like(self.std)))
        self.fitted.fill_(True)
        return self

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        if not bool(self.fitted):
            raise RuntimeError("FeatureBuilderV2.fit() must be called on training data first")
        f, m = raw_features(raw)
        z = (f - self.mean) / self.std
        # Invalid dims (absent hand) are exactly 0 after standardisation.
        return (z * m).clamp(-10.0, 10.0)


# ---------------------------------------------------------------------------
# Legacy 374-D features (kept only to reproduce / ablate the original pipeline)
# ---------------------------------------------------------------------------
class LegacyFeatureBuilder374(nn.Module):
    """Exact torch port of src/data/kinematics.build_kinematic_features()['combined']."""

    output_dim = 374

    def fit(self, raw_train: torch.Tensor) -> "LegacyFeatureBuilder374":
        return self

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        B, T, _ = raw.shape
        pts = raw[..., :126].reshape(B, T, 2, NUM_JOINTS, 3)
        bones = (pts[:, :, :, _CHILDREN, :] - pts[:, :, :, _PARENTS, :]).reshape(B, T, 120)
        coords = raw[..., :126]
        vel = torch.zeros_like(coords)
        vel[:, 1:] = coords[:, 1:] - coords[:, :-1]
        return torch.cat([raw, bones, vel], dim=-1)


def make_feature_builder(name: str) -> nn.Module:
    if name == "v2":
        return FeatureBuilderV2()
    if name == "v3":
        from src.data.features_v3 import FeatureBuilderV3
        return FeatureBuilderV3()
    if name == "legacy374":
        return LegacyFeatureBuilder374()
    raise ValueError(f"Unknown feature set: {name}")
