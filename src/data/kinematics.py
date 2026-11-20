"""
Kinematic feature engineering module for ISL landmark sequences.
Extracts:
1. Anatomical bone vectors (20 bones per hand x 2 hands x 3 = 120 dims).
2. Joint velocity vectors (42 joints x 3 = 126 dims).
3. Joint acceleration vectors (42 joints x 3 = 126 dims).
4. Multi-stream representation for 3S-TCN and fused representations.
"""
import numpy as np
import torch
from typing import Tuple, Dict, Union

# MediaPipe Hand skeletal bone pairs (parent, child)
HAND_BONES = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20)
]  # 20 bones per hand


def compute_bone_features(coords: np.ndarray) -> np.ndarray:
    """
    Computes 3D bone vectors from coordinates.
    coords: shape (..., 42, 3) or flattened (..., 126)
    Returns: bone_vectors of shape (..., 40, 3) flattened to (..., 120)
    """
    orig_shape = coords.shape
    if coords.shape[-1] == 126:
        # Reshape to (..., 2, 21, 3)
        lead_dims = orig_shape[:-1]
        coords_reshaped = coords.reshape(*lead_dims, 2, 21, 3)
    elif coords.shape[-3:] == (2, 21, 3):
        coords_reshaped = coords
        lead_dims = orig_shape[:-3]
    elif coords.shape[-2:] == (42, 3):
        lead_dims = orig_shape[:-2]
        coords_reshaped = coords.reshape(*lead_dims, 2, 21, 3)
    else:
        raise ValueError(f"Unexpected coords shape: {coords.shape}")

    # coords_reshaped: (..., 2, 21, 3)
    # Extract bones for both hands
    bone_list = []
    for h in range(2):
        hand_pts = coords_reshaped[..., h, :, :]  # (..., 21, 3)
        for parent, child in HAND_BONES:
            # Vector from parent to child
            bone = hand_pts[..., child, :] - hand_pts[..., parent, :]
            bone_list.append(bone)

    # Stack all 40 bones (20 per hand x 2 hands)
    bones = np.stack(bone_list, axis=-2)  # (..., 40, 3)
    # Flatten to (..., 120)
    bones_flat = bones.reshape(*lead_dims, 120).astype(np.float32)
    return bones_flat


def compute_velocity_features(coords_flat: np.ndarray) -> np.ndarray:
    """
    Computes first-order temporal difference (velocity) along axis 1 (time).
    coords_flat: shape (N, T, 126)
    Returns: velocities of shape (N, T, 126)
    """
    # V_t = P_t - P_{t-1} for t >= 1; V_0 = 0
    vel = np.zeros_like(coords_flat, dtype=np.float32)
    vel[:, 1:, :] = coords_flat[:, 1:, :] - coords_flat[:, :-1, :]
    return vel


def compute_acceleration_features(vel: np.ndarray) -> np.ndarray:
    """
    Computes second-order temporal difference (acceleration) along axis 1 (time).
    vel: shape (N, T, 126)
    Returns: acceleration of shape (N, T, 126)
    """
    acc = np.zeros_like(vel, dtype=np.float32)
    acc[:, 1:, :] = vel[:, 1:, :] - vel[:, :-1, :]
    return acc


def build_kinematic_features(seqs_128: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Given (N, T, 128) sequence (where [:126] is coords, [126:] is flags),
    builds full multi-stream kinematic dictionaries:
    - joints: (N, T, 128)
    - bones: (N, T, 120)
    - velocities: (N, T, 126)
    - accelerations: (N, T, 126)
    - combined: (N, T, 374) -> [joints_128, bones_120, vel_126]
    """
    coords = seqs_128[..., :126]
    flags = seqs_128[..., 126:]
    
    bones = compute_bone_features(coords)
    vel = compute_velocity_features(coords)
    acc = compute_acceleration_features(vel)
    
    # Combined concatenated representation
    combined = np.concatenate([seqs_128, bones, vel], axis=-1).astype(np.float32)
    
    return {
        "joints": seqs_128.astype(np.float32),
        "bones": bones.astype(np.float32),
        "velocities": vel.astype(np.float32),
        "accelerations": acc.astype(np.float32),
        "combined": combined
    }
