"""
v3 features: body-relative hand features (hands + upper-body pose).

Why: the Phase 2 new-signer evaluation showed that v2 features (hand position relative to the
IMAGE) fail when the signer, camera distance or framing changes (4.8 % on new signers). ISL signs
are defined by where the hands are relative to the BODY (face, chest, shoulders), so v3 expresses
every position and movement in a body coordinate frame:

    origin = midpoint of the shoulders (MediaPipe pose points 11, 12)
    unit   = shoulder width

Raw frame layout (194 floats):
    [0:128]   hands, exactly as v2 (left slot 21x3, right slot 21x3, 2 presence flags)
    [128:194] pose, 33 MediaPipe pose points x (x, y) in image coordinates (0 = not detected)

Per-frame features (FEATURE_DIM_V3):
    per hand (L, R): wrist in body frame (2) · wrist relative to nose (2) · wrist-nose distance (1)
                     · hand shape (20 joints x 3, wrist-relative, hand-size normalised)
                     · unit bone directions (20 x 3) · wrist velocity in body units (2)
                     · hand-shape velocity (60)
    inter-hand vector in body units (2)
    arms: elbows + wrists from the pose, in body frame (8) and their velocities (8)
    flags: left hand, right hand, pose present (3)
Hand-dependent blocks are exactly 0 when that hand is absent; velocities need presence in both frames.
Standardisation statistics are fitted on the training split only and stored in checkpoints.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.data.features_v2 import _CHILDREN, _PARENTS

RAW_DIM_V3 = 194
POSE_OFF = 128
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 11, 12, 13, 14, 15, 16
ARM_POINTS = [L_EL, R_EL, L_WR, R_WR]

_HAND_BLOCK = 2 + 2 + 1 + 60 + 60 + 2 + 60          # 187
FEATURE_DIM_V3 = 2 * _HAND_BLOCK + 2 + 8 + 8 + 3     # 395


def pose_present(pose_xy: np.ndarray) -> np.ndarray:
    """(..., 33, 2) -> bool: both shoulders detected."""
    return (pose_xy[..., L_SH, 0] > 0) & (pose_xy[..., R_SH, 0] > 0)


def fill_pose(raw: np.ndarray) -> np.ndarray:
    """Fill frames without a detected pose from the nearest frame that has one (per sequence).

    The body moves little during a sign, so the nearest valid pose is a good reference. Sequences
    with no pose at all are left as zeros (the builder then falls back to a default body frame).
    """
    out = raw.copy()
    pose = out[..., POSE_OFF:POSE_OFF + 66].reshape(*out.shape[:2], 33, 2)
    ok = pose_present(pose)
    for n in range(out.shape[0]):
        idx = np.flatnonzero(ok[n])
        if idx.size == 0 or idx.size == ok.shape[1]:
            continue
        T = ok.shape[1]
        nearest = idx[np.abs(np.arange(T)[:, None] - idx[None, :]).argmin(1)]
        pose[n] = pose[n, nearest]
    out[..., POSE_OFF:POSE_OFF + 66] = pose.reshape(*out.shape[:2], 66)
    return out


def raw_features_v3(raw: torch.Tensor, default_origin: torch.Tensor, default_scale: torch.Tensor):
    """Un-standardised v3 features + validity mask, both (B, T, FEATURE_DIM_V3)."""
    B, T, _ = raw.shape
    dt = raw.dtype
    hands = raw[..., :126].reshape(B, T, 2, 21, 3)
    pres = (raw[..., 126:128] > 0.5).to(dt)                         # (B, T, 2)
    pose = raw[..., POSE_OFF:POSE_OFF + 66].reshape(B, T, 33, 2)
    pp = ((pose[..., L_SH, 0] > 0) & (pose[..., R_SH, 0] > 0)).to(dt)  # (B, T)

    sh_mid = (pose[..., L_SH, :] + pose[..., R_SH, :]) / 2
    sh_w = torch.linalg.norm(pose[..., L_SH, :] - pose[..., R_SH, :], dim=-1)
    origin = torch.where(pp[..., None] > 0, sh_mid, default_origin.to(dt).expand(B, T, 2))
    scale = torch.where(pp > 0, sh_w, default_scale.to(dt).expand(B, T)).clamp_min(1e-3)
    nose = torch.where(pp[..., None] > 0, pose[..., NOSE, :], origin + torch.tensor([0.0, -0.6], device=raw.device, dtype=dt) * scale[..., None])

    def body(xy):  # image xy -> body frame
        return (xy - origin[..., None, :] if xy.dim() == 4 else xy - origin) / (scale[..., None, None] if xy.dim() == 4 else scale[..., None])

    wrist = hands[..., 0, :2]                                         # (B, T, 2, 2)
    w_body = (wrist - origin[:, :, None, :]) / scale[:, :, None, None]
    w_nose = (wrist - nose[:, :, None, :]) / scale[:, :, None, None]
    w_dist = torch.linalg.norm(w_nose, dim=-1, keepdim=True)
    m2 = pres[..., None]
    w_body, w_nose, w_dist = w_body * m2, w_nose * m2, w_dist * m2

    hs = torch.linalg.norm(hands[..., 9, :2] - hands[..., 0, :2], dim=-1).clamp_min(1e-3)
    shape = (hands - hands[..., :1, :]) / hs[..., None, None] * pres[..., None, None]
    shape = shape[..., 1:, :]                                         # (B, T, 2, 20, 3)
    bones = hands[..., _CHILDREN, :] - hands[..., _PARENTS, :]
    bones = bones / torch.linalg.norm(bones, dim=-1, keepdim=True).clamp_min(1e-6) * pres[..., None, None]

    both = pres.clone()
    both[:, 1:] = pres[:, 1:] * pres[:, :-1]
    both[:, 0] = 0
    w_vel = torch.zeros_like(w_body)
    w_vel[:, 1:] = (w_body[:, 1:] - w_body[:, :-1])
    w_vel = w_vel * both[..., None]
    s_vel = torch.zeros_like(shape)
    s_vel[:, 1:] = shape[:, 1:] - shape[:, :-1]
    s_vel = s_vel * both[..., None, None]

    inter = (w_body[:, :, 1] - w_body[:, :, 0]) * (pres[..., 0:1] * pres[..., 1:2])

    arms = (pose[..., ARM_POINTS, :] - origin[:, :, None, :]) / scale[:, :, None, None]
    arm_ok = (pose[..., ARM_POINTS, 0] > 0).to(dt) * pp[..., None]
    arms = arms * arm_ok[..., None]
    arm_vel = torch.zeros_like(arms)
    arm_vel[:, 1:] = (arms[:, 1:] - arms[:, :-1]) * (arm_ok[:, 1:] * arm_ok[:, :-1])[..., None]

    def hand_block(h):
        return [w_body[:, :, h], w_nose[:, :, h], w_dist[:, :, h], shape[:, :, h].reshape(B, T, 60),
                bones[:, :, h].reshape(B, T, 60), w_vel[:, :, h], s_vel[:, :, h].reshape(B, T, 60)]

    feats = torch.cat(hand_block(0) + hand_block(1) + [inter, arms.reshape(B, T, 8), arm_vel.reshape(B, T, 8),
                                                          pres, pp[..., None]], dim=-1)

    def hand_mask(h, vel_part):
        p = pres[..., h:h + 1]
        b = both[..., h:h + 1]
        dims = [(2, p), (2, p), (1, p), (60, p), (60, p), (2, b), (60, b)]
        return [src.expand(B, T, d) for d, src in dims]

    am = arm_ok.repeat_interleave(2, dim=-1)
    avm = torch.zeros_like(am)
    avm[:, 1:] = am[:, 1:] * am[:, :-1]
    ones = torch.ones(B, T, 3, device=raw.device, dtype=dt)
    mask = torch.cat(hand_mask(0, True) + hand_mask(1, True) +
                     [(pres[..., 0:1] * pres[..., 1:2]).expand(B, T, 2), am, avm, ones], dim=-1)
    return feats, mask


class FeatureBuilderV3(nn.Module):
    """Raw (hands + pose) -> standardised body-relative features. Fit on training data only."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(FEATURE_DIM_V3))
        self.register_buffer("std", torch.ones(FEATURE_DIM_V3))
        self.register_buffer("default_origin", torch.tensor([0.5, 0.45]))
        self.register_buffer("default_scale", torch.tensor(0.2))
        self.register_buffer("fitted", torch.tensor(False))
        keep = torch.ones(FEATURE_DIM_V3, dtype=torch.bool)
        keep[-3:] = False                       # flags stay 0/1
        self.register_buffer("standardise", keep)

    @property
    def output_dim(self) -> int:
        return FEATURE_DIM_V3

    @torch.no_grad()
    def fit(self, raw_train: torch.Tensor, chunk: int = 512) -> "FeatureBuilderV3":
        pose = raw_train[..., POSE_OFF:POSE_OFF + 66].reshape(*raw_train.shape[:2], 33, 2)
        ok = (pose[..., L_SH, 0] > 0) & (pose[..., R_SH, 0] > 0)
        if ok.any():
            mid = ((pose[..., L_SH, :] + pose[..., R_SH, :]) / 2)[ok]
            w = torch.linalg.norm(pose[..., L_SH, :] - pose[..., R_SH, :], dim=-1)[ok]
            self.default_origin.copy_(mid.median(0).values)
            self.default_scale.copy_(w.median())
        s = torch.zeros(FEATURE_DIM_V3, dtype=torch.float64, device=raw_train.device)
        ss, cnt = torch.zeros_like(s), torch.zeros_like(s)
        for i in range(0, raw_train.shape[0], chunk):
            f, m = raw_features_v3(raw_train[i:i + chunk], self.default_origin, self.default_scale)
            f, m = f.double().reshape(-1, FEATURE_DIM_V3), m.double().reshape(-1, FEATURE_DIM_V3)
            s += (f * m).sum(0); ss += (f * f * m).sum(0); cnt += m.sum(0)
        mean = s / cnt.clamp_min(1)
        std = (ss / cnt.clamp_min(1) - mean ** 2).clamp_min(1e-8).sqrt()
        self.mean.copy_(torch.where(self.standardise, mean.float(), torch.zeros_like(self.mean)))
        self.std.copy_(torch.where(self.standardise, std.float().clamp_min(1e-4), torch.ones_like(self.std)))
        self.fitted.fill_(True)
        return self

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        if not bool(self.fitted):
            raise RuntimeError("FeatureBuilderV3.fit() must be called on training data first")
        f, m = raw_features_v3(raw, self.default_origin, self.default_scale)
        return (((f - self.mean) / self.std) * m).clamp(-10.0, 10.0)
