"""
Unit tests for the corrected (v2) pipeline. Run:  python -m pytest tests -q

Data-dependent tests are skipped automatically when the shared data folder
is not available (e.g. a teammate without Drive access).
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import paths
from src.augmentation.torch_aug import LandmarkAugmentTorch
from src.data.features_v2 import (FEATURE_DIM, FeatureBuilderV2, LegacyFeatureBuilder374, fill_short_gaps,
                                  raw_features)
from src.data.kinematics import build_kinematic_features
from src.models.sequence_models import MODEL_SPECS, build_model

T = 48


def synthetic_raw(B=4, seed=0, left=True, right=True):
    g = np.random.default_rng(seed)
    raw = np.zeros((B, T, 128), np.float32)
    for h, on in enumerate([left, right]):
        if not on:
            continue
        base = g.uniform(0.3, 0.7, size=(B, 1, 1, 3)).astype(np.float32)
        joints = base + g.normal(0, 0.05, size=(B, T, 21, 3)).astype(np.float32)
        raw[:, :, h * 63:(h + 1) * 63] = joints.reshape(B, T, 63)
        raw[:, :, 126 + h] = 1.0
    return raw


def test_feature_dim_and_finite():
    f, m = raw_features(torch.from_numpy(synthetic_raw()))
    assert f.shape == (4, T, FEATURE_DIM) and m.shape == f.shape
    assert torch.isfinite(f).all()


def test_absent_hand_features_are_zero():
    raw = torch.from_numpy(synthetic_raw(left=True, right=False))
    fb = FeatureBuilderV2().fit(raw)
    z = fb(raw)
    _, m = raw_features(raw)
    assert torch.all(z[m == 0] == 0), "features of an absent hand must be exactly zero"


def test_handshape_is_translation_and_scale_invariant():
    raw = synthetic_raw()
    moved = raw.copy()
    for h in range(2):
        pts = moved[:, :, h * 63:(h + 1) * 63].reshape(4, T, 21, 3)
        pts[..., :2] = (pts[..., :2] - 0.5) * 1.3 + 0.5 + 0.07   # zoom + shift (z untouched)
        moved[:, :, h * 63:(h + 1) * 63] = pts.reshape(4, T, 63)
    f1, _ = raw_features(torch.from_numpy(raw))
    f2, _ = raw_features(torch.from_numpy(moved))
    shape = slice(6, 126)            # shape_L + shape_R (x, y components should match)
    a = f1[..., shape].reshape(4, T, 40, 3)[..., :2]
    b = f2[..., shape].reshape(4, T, 40, 3)[..., :2]
    assert torch.allclose(a, b, atol=1e-4)


def test_velocity_masked_when_hand_appears():
    raw = synthetic_raw(B=1, left=False, right=True)
    raw[0, :10, 63:126] = 0
    raw[0, :10, 127] = 0              # right hand appears at frame 10
    f, m = raw_features(torch.from_numpy(raw))
    vel = slice(6 + 120 + 120, 6 + 120 + 120 + 126)
    assert torch.all(f[0, 10, vel] == 0), "no velocity spike on the frame a hand appears"
    assert torch.any(f[0, 11, vel] != 0)


def test_gap_fill_interior_only():
    raw = synthetic_raw(B=1, left=True, right=False)
    raw[0, 0:3, 126] = 0; raw[0, 0:3, :63] = 0          # leading gap: keep
    raw[0, 20:23, 126] = 0; raw[0, 20:23, :63] = 0      # interior 3-frame gap: fill
    raw[0, 30:40, 126] = 0; raw[0, 30:40, :63] = 0      # 10-frame gap: keep
    out = fill_short_gaps(raw, max_gap=6)
    assert out[0, 0:3, 126].sum() == 0
    assert out[0, 20:23, 126].sum() == 3 and np.abs(out[0, 21, :63]).sum() > 0
    assert out[0, 30:40, 126].sum() == 0


def test_standardisation_is_fit_on_given_data_only():
    a = torch.from_numpy(synthetic_raw(seed=1))
    b = torch.from_numpy(synthetic_raw(seed=2) * 0.5 + 0.2)
    fa, fb_ = FeatureBuilderV2().fit(a), FeatureBuilderV2().fit(b)
    assert not torch.allclose(fa.mean, fb_.mean)
    with pytest.raises(RuntimeError):
        FeatureBuilderV2()(a)


def test_legacy_port_matches_original_module():
    raw = synthetic_raw()
    ref = build_kinematic_features(raw)["combined"]
    got = LegacyFeatureBuilder374()(torch.from_numpy(raw)).numpy()
    np.testing.assert_allclose(got, ref, atol=1e-6)


def test_augmentation_respects_presence():
    raw = torch.from_numpy(synthetic_raw(B=16, left=False, right=True))
    out = LandmarkAugmentTorch()(raw)
    assert out.shape == raw.shape
    assert torch.all(out[..., :63] == 0) and torch.all(out[..., 126] == 0), "absent hand must stay absent"
    assert set(out[..., 126:].unique().tolist()) <= {0.0, 1.0}


@pytest.mark.parametrize("name", list(MODEL_SPECS))
def test_models_forward_backward_and_single_sample(name):
    model = build_model(name, FEATURE_DIM, 262)
    x = torch.randn(3, T, FEATURE_DIM)
    out = model(x)
    assert out.shape == (3, 262)
    out.sum().backward()
    model.eval()
    with torch.no_grad():
        assert model(x[:1]).shape == (1, 262)          # batch of one = live webcam inference
        if MODEL_SPECS[name][2] == "attention":
            _, w = model(x[:1], return_attention=True)
            assert torch.allclose(w.sum(1), torch.ones(1))


@pytest.mark.skipif(not paths.manifest_path().exists() or not paths.landmarks_cache_path().exists(),
                    reason="shared data folder not available")
def test_real_data_split_and_alignment():
    from src.data.splits import class_list, encode_labels, load_manifest, load_raw_landmarks, load_split
    m = load_manifest()
    y = encode_labels(m, class_list(m))
    idx = load_split(m, y)
    assert len(idx["test"]) == 816 and (m.iloc[idx["test"]]["split"] == "test").all()
    assert len(set(idx["train"]) | set(idx["val"]) | set(idx["test"])) == len(m)
    assert set(y[idx["test"]]) <= set(y[idx["train"]]), "every test class must be seen in training"
    raw = load_raw_landmarks()
    assert raw.shape == (len(m), 48, 128) and np.isfinite(raw).all()
