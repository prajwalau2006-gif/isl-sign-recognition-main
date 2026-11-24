"""
Batched, GPU-side landmark augmentation applied to the TRAINING split only.

Operates on raw landmark tensors (B, T, 128) *before* feature construction,
so every derived feature (shape, bones, velocities) stays physically
consistent with the perturbed skeleton. The legacy pipeline never applied
augmentation at all (LandmarkAugmenter existed but was not wired into the
benchmark DataLoaders) and its 374-D cache was precomputed, which made
consistent augmentation impossible.

Transforms (all respect hand-presence flags; absent hands stay zero):
  * Global similarity transform per sample: rotation, isotropic scale,
    translation (simulates camera placement / signer distance).
  * Small Gaussian joint jitter (landmark noise).
  * Temporal speed / offset perturbation via nearest-frame resampling
    (signers sign at different speeds).
  * Random per-frame hand dropout (simulates MediaPipe misses that will
    occur in the Phase 2 live webcam stream).

Horizontal mirroring is deliberately NOT used: swapping left/right hands
changes the linguistic meaning of many ISL signs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class AugConfig:
    rotation_deg: float = 10.0
    scale_min: float = 0.9
    scale_max: float = 1.1
    translate: float = 0.05
    jitter_sigma: float = 0.003
    jitter_prob: float = 0.5
    time_prob: float = 0.5
    time_min_span: float = 0.8
    frame_drop_prob: float = 0.5
    frame_drop_rate: float = 0.08
    # v3 (hands + pose) only: simulate different body sizes / arm lengths
    body_scale_min: float = 0.85
    body_scale_max: float = 1.15
    body_prob: float = 0.5


class LandmarkAugmentTorch:
    def __init__(self, cfg: AugConfig | None = None):
        self.cfg = cfg or AugConfig()

    @torch.no_grad()
    def __call__(self, raw: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        B, T, _ = raw.shape
        dev, dt = raw.device, raw.dtype
        x = raw.clone()
        pts = x[..., :126].reshape(B, T, 2, 21, 3)
        pres = (x[..., 126:128] > 0.5).to(dt)                     # (B, T, 2)
        m = pres[..., None, None]

        # 1. similarity transform around image centre
        ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(c.rotation_deg)
        sc = torch.empty(B, device=dev).uniform_(c.scale_min, c.scale_max)
        tr = (torch.rand(B, 2, device=dev) * 2 - 1) * c.translate
        cos, sin = torch.cos(ang), torch.sin(ang)
        xy = pts[..., :2] - 0.5
        rx = cos.view(B, 1, 1, 1) * xy[..., 0] - sin.view(B, 1, 1, 1) * xy[..., 1]
        ry = sin.view(B, 1, 1, 1) * xy[..., 0] + cos.view(B, 1, 1, 1) * xy[..., 1]
        new_xy = torch.stack([rx, ry], -1) * sc.view(B, 1, 1, 1, 1) + 0.5 + tr.view(B, 1, 1, 1, 2)
        new_z = pts[..., 2:] * sc.view(B, 1, 1, 1, 1)
        pts = torch.cat([new_xy, new_z], -1)

        # 2. joint jitter
        apply = (torch.rand(B, device=dev) < c.jitter_prob).to(dt).view(B, 1, 1, 1, 1)
        pts = pts + torch.randn_like(pts) * c.jitter_sigma * apply
        pts = pts * m

        out = torch.cat([pts.reshape(B, T, 126), pres], dim=-1)

        D = raw.shape[-1]
        if D > 128:  # v3: the same camera transform for the body, plus a body-size jitter
            pose = x[..., 128:194].reshape(B, T, 33, 2)
            pok = (pose[..., :1] > 0).to(dt)
            pxy = pose - 0.5
            prx = cos.view(B, 1, 1) * pxy[..., 0] - sin.view(B, 1, 1) * pxy[..., 1]
            pry = sin.view(B, 1, 1) * pxy[..., 0] + cos.view(B, 1, 1) * pxy[..., 1]
            pose = torch.stack([prx, pry], -1) * sc.view(B, 1, 1, 1) + 0.5 + tr.view(B, 1, 1, 2)
            # body-size jitter: scale the skeleton around the shoulder midpoint (hands are unchanged),
            # so hand positions relative to the body vary like they do between people
            mid = (pose[..., 11:12, :] + pose[..., 12:13, :]) / 2
            bs = torch.empty(B, device=dev).uniform_(c.body_scale_min, c.body_scale_max)
            bs = torch.where(torch.rand(B, device=dev) < c.body_prob, bs, torch.ones_like(bs))
            pose = (mid + (pose - mid) * bs.view(B, 1, 1, 1)) * pok
            out = torch.cat([out, pose.reshape(B, T, 66), x[..., 194:]], dim=-1)

        # 3. temporal speed / offset perturbation (nearest-frame resampling)
        do_t = torch.rand(B, device=dev) < c.time_prob
        if do_t.any():
            span = torch.empty(B, device=dev).uniform_(c.time_min_span, 1.0) * (T - 1)
            start = torch.rand(B, device=dev) * ((T - 1) - span)
            grid = torch.linspace(0, 1, T, device=dev)
            idx = (start[:, None] + grid[None] * span[:, None]).round().long().clamp(0, T - 1)
            ident = torch.arange(T, device=dev).expand(B, T)
            idx = torch.where(do_t[:, None], idx, ident)
            out = torch.gather(out, 1, idx[..., None].expand(B, T, out.shape[-1]))

        # 4. random per-frame hand dropout
        do_d = (torch.rand(B, device=dev) < c.frame_drop_prob).view(B, 1, 1)
        drop = (torch.rand(B, T, 2, device=dev) < c.frame_drop_rate) & do_d
        keep = (~drop).to(dt)
        out_pts = out[..., :126].reshape(B, T, 2, 63) * keep[..., None]
        out = torch.cat([out_pts.reshape(B, T, 126), out[..., 126:128] * keep, out[..., 128:]], dim=-1)
        return out
