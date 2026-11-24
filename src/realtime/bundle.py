"""
Live model bundle: the deployable unit for Phase 2.

A bundle directory (built by scripts/export_live_bundle.py from VALIDATION-selected
checkpoints) contains:
    bundle.json        classes, categories, member list, calibration, quality statistics
    <member>.pt        model + fitted FeatureBuilderV2 state for each ensemble member
    prototypes.npy     per-class mean embedding (training split) for few-shot / text-to-sign
    exemplars.npy      one typical training landmark sequence per class (text-to-sign playback)

Inference recipe (identical to training/evaluation):
    full-rate segment (T, 128) -> uniform 48-frame resample (np.linspace(...).round()) ->
    short-gap fill (<= max_gap) -> FeatureBuilderV2 (train-fitted) -> model logits.
Ensemble members' logits are averaged, then divided by the calibration temperature.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.data.features_v2 import fill_short_gaps, make_feature_builder
from src.models.sequence_models import build_model

SEQ_LEN = 48
JOINT_GROUPS = {"wrist": [0], "thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8],
                "middle": [9, 10, 11, 12], "ring": [13, 14, 15, 16], "pinky": [17, 18, 19, 20]}


def combine_embeddings(embs: list[torch.Tensor]) -> torch.Tensor:
    """Ensemble embedding: L2-normalise each member, concatenate, renormalise.

    Works when members have different embedding widths (e.g. LSTM 256 vs BiLSTM 512) and gives
    each member equal weight in the cosine similarity used by prototypes / few-shot memory."""
    n = torch.nn.functional.normalize
    return n(torch.cat([n(e, dim=-1) for e in embs], dim=-1), dim=-1)


def resample_to_len(seq: np.ndarray, n: int = SEQ_LEN) -> np.ndarray:
    """Uniform nearest-frame sampling, exactly as the training extractor selected frames."""
    T = len(seq)
    if T == 0:
        return np.zeros((n, seq.shape[1] if seq.ndim == 2 else 128), np.float32)
    idx = np.linspace(0, T - 1, n).round().astype(int)
    return seq[idx].astype(np.float32)


@dataclass
class Prediction:
    probs: np.ndarray          # (C,) calibrated probabilities
    top: list                  # [(class_index, prob), ...] top-5
    max_prob: float
    energy: float              # free energy on calibrated logits (lower = more in-distribution)
    embedding: np.ndarray      # (D,) L2-normalised


class ModelBundle:
    def __init__(self, bundle_dir: str | Path, device: str = "cpu"):
        self.dir = Path(bundle_dir)
        self.meta = json.loads((self.dir / "bundle.json").read_text(encoding="utf-8"))
        self.device = torch.device(device)
        self.classes: list[str] = self.meta["classes"]
        self.display: list[str] = self.meta["display_names"]
        self.categories: list[str] = self.meta["categories"]
        self.max_gap = int(self.meta["max_gap"])
        self.temperature = float(self.meta["calibration"]["temperature"])
        self.members = []
        for m in self.meta["members"]:
            ck = torch.load(self.dir / m["file"], map_location=self.device, weights_only=False)
            fb = make_feature_builder(ck["feature_set"]).to(self.device)
            fb.load_state_dict(ck["feature_builder_state"])
            model = build_model(ck["model_name"], ck["input_dim"], ck["num_classes"], **ck["model_kwargs"]).to(self.device)
            model.load_state_dict(ck["model_state_dict"])
            fb.eval(); model.eval()
            self.members.append((m["name"], fb, model))
        self.feature_set = self.meta.get("feature_set", "v2")
        self.raw_dim = 194 if self.feature_set == "v3" else 128     # hands (+ pose for v3)
        p = self.dir / "prototypes.npy"
        self.class_prototypes = np.load(p) if p.exists() else None
        e = self.dir / "exemplars.npy"
        self.exemplars = np.load(e) if e.exists() else None  # fully loaded (3 MB): no file lock on Windows

    # ------------------------------------------------------------------ preparation
    def fit_frame(self, frame: np.ndarray) -> np.ndarray:
        """Pad (no pose -> zeros: default body frame) or trim a frame to the bundle's input size."""
        frame = np.asarray(frame, np.float32)
        if frame.shape[-1] == self.raw_dim:
            return frame
        if frame.shape[-1] < self.raw_dim:
            pad = np.zeros(frame.shape[:-1] + (self.raw_dim - frame.shape[-1],), np.float32)
            return np.concatenate([frame, pad], -1)
        return frame[..., :self.raw_dim]

    def prepare(self, segments: list[np.ndarray]) -> torch.Tensor:
        """List of full-rate (T, D) segments -> (B, 48, raw_dim) tensor, resampled + gap/pose-filled."""
        x = np.stack([resample_to_len(self.fit_frame(s)) for s in segments])
        x = fill_short_gaps(x, self.max_gap)
        if self.feature_set == "v3":
            from src.data.features_v3 import fill_pose
            x = fill_pose(x)
        return torch.from_numpy(x).to(self.device)

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def logits_and_embedding(self, x48: torch.Tensor):
        logits, embs = [], []
        for _, fb, model in self.members:
            f = fb(x48)
            logits.append(model(f))
            embs.append(model.embed(f))
        lg = torch.stack(logits).mean(0)
        emb = combine_embeddings(embs)
        return lg, emb

    @torch.no_grad()
    def predict_batch(self, x48: torch.Tensor, mask: np.ndarray | None = None) -> list[Prediction]:
        lg, emb = self.logits_and_embedding(x48)
        z = lg / self.temperature
        if mask is not None:  # vocabulary filter: restrict to allowed classes
            z = z.masked_fill(~torch.as_tensor(mask, device=z.device), float("-inf"))
        probs = torch.softmax(z, -1)
        energy = -self.temperature * torch.logsumexp(lg / self.temperature, -1)
        out = []
        for i in range(len(x48)):
            p = probs[i].cpu().numpy()
            top = np.argsort(-p)[:5]
            out.append(Prediction(p, [(int(c), float(p[c])) for c in top], float(p[top[0]]),
                                  float(energy[i]), emb[i].cpu().numpy()))
        return out

    def predict_segments(self, segments: list[np.ndarray], mask=None) -> list[Prediction]:
        return self.predict_batch(self.prepare(segments), mask)

    # ------------------------------------------------------------------ explanation
    def explain(self, segment: np.ndarray, target: int | None = None) -> dict:
        """Gradient x input saliency of the target class w.r.t. the raw landmarks.

        Returns per-frame importance (48,) and per-hand / per-finger importance, plus the
        share explained by hand motion vs. hand shape is left to the UI. Attention weights
        are not used because the deployed ensemble members may not have attention layers.
        """
        x = self.prepare([segment]).clone().requires_grad_(True)
        lg = torch.stack([model(fb(x)) for _, fb, model in self.members]).mean(0)
        c = int(lg.argmax(-1)) if target is None else int(target)
        lg[0, c].backward()
        sal = (x.grad * x).abs()[0].detach().cpu().numpy()          # (48, 128)
        frame = sal[:, :126].sum(1)
        frame = frame / (frame.max() + 1e-9)
        joints = sal[:, :126].reshape(SEQ_LEN, 2, 21, 3).sum(axis=(0, 3))  # (2, 21) hand joints
        total = joints.sum() + 1e-9
        groups = {f"{side}_{g}": float(joints[h, idx].sum() / total)
                  for h, side in enumerate(["left", "right"]) for g, idx in JOINT_GROUPS.items()}
        return {"target": c, "frame_importance": frame.round(4).tolist(), "joint_groups": groups,
                "joint_importance": (joints / joints.max()).round(4).tolist()}
