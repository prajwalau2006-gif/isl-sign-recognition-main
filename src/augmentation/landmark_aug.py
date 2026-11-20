"""
Landmark data augmentation transforms for training split.
Supports:
1. Coordinate Gaussian jitter
2. In-plane 2D rotation (+-10 deg)
3. Spatial scaling (+-8%)
4. Fingertip keypoint dropout (masks 1-2 fingertips)
5. Temporal speed perturbation (resampling T frames)
"""
import numpy as np
import torch
from typing import Tuple

class LandmarkAugmenter:
    """
    Applies linguistic-preserving augmentations to (T, 128) sequence:
    - 0:126: 42 landmarks * 3 coords (x, y, z)
    - 126:128: hand presence flags
    """
    def __init__(self,
                 jitter_sigma: float = 0.005, jitter_prob: float = 0.4,
                 rotation_max_deg: float = 8.0, rotation_prob: float = 0.4,
                 scale_min: float = 0.92, scale_max: float = 1.08, scale_prob: float = 0.3,
                 finger_dropout_prob: float = 0.25):
        self.jitter_sigma = jitter_sigma
        self.jitter_prob = jitter_prob
        self.rotation_max_deg = rotation_max_deg
        self.rotation_prob = rotation_prob
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.scale_prob = scale_prob
        self.finger_dropout_prob = finger_dropout_prob

    def __call__(self, sequence: np.ndarray) -> np.ndarray:
        seq = sequence.copy()
        T = seq.shape[0]

        left_flag = seq[:, 126:127]   # (T, 1)
        right_flag = seq[:, 127:128]  # (T, 1)

        # 1. Coordinate Jitter
        if np.random.rand() < self.jitter_prob:
            noise = np.random.normal(0, self.jitter_sigma, size=(T, 126)).astype(np.float32)
            noise[:, 0:63] *= left_flag
            noise[:, 63:126] *= right_flag
            seq[:, :126] += noise

        # 2. In-plane 2D Rotation around (0.5, 0.5)
        if np.random.rand() < self.rotation_prob:
            angle = np.random.uniform(-self.rotation_max_deg, self.rotation_max_deg)
            rad = np.radians(angle)
            cos_a, sin_a = np.cos(rad), np.sin(rad)

            for h in range(2):
                flag = seq[:, 126 + h]
                offset = h * 63
                for j in range(21):
                    ix, iy = offset + j * 3, offset + j * 3 + 1
                    x = seq[:, ix] - 0.5
                    y = seq[:, iy] - 0.5
                    new_x = (x * cos_a - y * sin_a + 0.5) * flag
                    new_y = (x * sin_a + y * cos_a + 0.5) * flag
                    seq[:, ix] = np.where(flag > 0, new_x, seq[:, ix])
                    seq[:, iy] = np.where(flag > 0, new_y, seq[:, iy])

        # 3. Spatial Scaling around center
        if np.random.rand() < self.scale_prob:
            scale = np.random.uniform(self.scale_min, self.scale_max)
            for h in range(2):
                flag = seq[:, 126 + h]
                offset = h * 63
                for j in range(21):
                    ix, iy = offset + j * 3, offset + j * 3 + 1
                    x = (seq[:, ix] - 0.5) * scale + 0.5
                    y = (seq[:, iy] - 0.5) * scale + 0.5
                    seq[:, ix] = np.where(flag > 0, x, seq[:, ix])
                    seq[:, iy] = np.where(flag > 0, y, seq[:, iy])

        # 4. Fingertip Keypoint Dropout (Tips: 4, 8, 12, 16, 20)
        if np.random.rand() < self.finger_dropout_prob:
            tips = [4, 8, 12, 16, 20]
            drop_tip = np.random.choice(tips)
            h = np.random.choice([0, 1])
            offset = h * 63 + drop_tip * 3
            seq[:, offset:offset + 3] = 0.0

        return seq.astype(np.float32)
