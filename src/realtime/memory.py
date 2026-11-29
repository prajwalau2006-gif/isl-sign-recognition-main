"""
Few-shot "Teach a sign" memory (novelty N2).

A user records a handful of examples of a sign the model has never seen (or their own way of
signing a known word). Each example is embedded with the frozen recognition model
(ModelBundle.logits_and_embedding -> L2-normalised embedding) and the class prototype is the
normalised mean embedding (prototypical-network rule, Snell et al. 2017). No retraining.

Decision rule at inference (same rule is evaluated offline in scripts/phase2_fewshot.py):
    s_custom = max cosine(embedding, custom prototypes)
    s_base   = cosine(embedding, prototype of the model's predicted base class)
    use the custom label if s_custom >= sim_threshold and s_custom > s_base + margin
The threshold/margin are chosen on validation data and stored in bundle.json["fewshot"].

Custom signs are stored locally (JSON + .npy) outside git; they contain embeddings only,
never video.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


class PrototypeMemory:
    def __init__(self, store_dir: str | Path, sim_threshold: float = 0.8, margin: float = 0.0):
        self.dir = Path(store_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sim_threshold = sim_threshold
        self.margin = margin
        self.examples: dict[str, list[np.ndarray]] = {}
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self):
        idx = self.dir / "custom_signs.json"
        if not idx.exists():
            return
        for label, info in json.loads(idx.read_text(encoding="utf-8")).items():
            arr = np.load(self.dir / info["file"])
            self.examples[label] = [a for a in arr]

    def _save(self):
        index = {}
        for label, embs in self.examples.items():
            fn = f"sign_{hashlib.md5(label.encode('utf-8')).hexdigest()[:12]}.npy"  # stable across runs
            tmp = self.dir / (fn + ".tmp.npy")
            np.save(tmp, np.stack(embs))
            os.replace(tmp, self.dir / fn)
            index[label] = {"file": fn, "examples": len(embs), "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmp = self.dir / "custom_signs.json.tmp"
        tmp.write_text(json.dumps(index, indent=2), encoding="utf-8")
        os.replace(tmp, self.dir / "custom_signs.json")

    # ------------------------------------------------------------------ API
    def add_example(self, label: str, embedding: np.ndarray, segment: np.ndarray | None = None) -> int:
        label = label.strip()
        if not label:
            raise ValueError("label must not be empty")
        self.examples.setdefault(label, []).append(np.asarray(embedding, np.float32))
        if segment is not None:
            fn_frames = f"sign_{hashlib.md5(label.encode('utf-8')).hexdigest()[:12]}_frames.npy"
            np.save(self.dir / fn_frames, np.asarray(segment, np.float32))
        self._save()
        return len(self.examples[label])

    def get_frames(self, label: str) -> np.ndarray | None:
        fn = f"sign_{hashlib.md5(label.encode('utf-8')).hexdigest()[:12]}_frames.npy"
        p = self.dir / fn
        if p.exists():
            try:
                return np.load(p)
            except Exception:
                return None
        return None

    def remove(self, label: str) -> bool:
        if label in self.examples:
            del self.examples[label]
            h = hashlib.md5(label.encode('utf-8')).hexdigest()[:12]
            stale = self.dir / f"sign_{h}.npy"
            if stale.exists():
                stale.unlink()
            stale_f = self.dir / f"sign_{h}_frames.npy"
            if stale_f.exists():
                stale_f.unlink()
            self._save()
            return True
        return False

    def summary(self) -> list[dict]:
        return [{"label": k, "examples": len(v)} for k, v in sorted(self.examples.items())]

    def prototypes(self) -> tuple[list[str], np.ndarray]:
        labels = sorted(self.examples)
        if not labels:
            return [], np.zeros((0, 1), np.float32)
        P = np.stack([np.mean(self.examples[l], 0) for l in labels])
        P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
        return labels, P

    def match(self, embedding: np.ndarray, base_proto: np.ndarray | None) -> tuple[str, float] | None:
        """Return (custom_label, similarity) if the custom sign should override the model."""
        labels, P = self.prototypes()
        if not labels:
            return None
        sims = P @ embedding
        j = int(np.argmax(sims))
        s_base = float(base_proto @ embedding) if base_proto is not None else -1.0
        if sims[j] >= self.sim_threshold and sims[j] > s_base + self.margin:
            return labels[j], float(sims[j])
        return None
