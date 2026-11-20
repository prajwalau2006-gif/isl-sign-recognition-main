"""
Unit tests for advanced ANN/DL architectures and kinematic pipelines.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pytest
import torch
import numpy as np
from src.data.kinematics import build_kinematic_features
from src.models.multi_stream_tcn import ISL_MultiStream_TCN
from src.models.conv_transformer import ISL_ConvTransformer
from src.models.se_tcn import ISL_SE_TCN
from src.training.losses import FocalLoss

def test_kinematics_and_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on device: {device}")

    # 1. Test Kinematics
    raw_seq = np.random.randn(8, 48, 128).astype(np.float32)
    feats = build_kinematic_features(raw_seq)
    assert feats["joints"].shape == (8, 48, 128)
    assert feats["bones"].shape == (8, 48, 120)
    assert feats["velocities"].shape == (8, 48, 126)
    assert feats["combined"].shape == (8, 48, 374)
    print("Kinematics verification: PASS")

    # 2. Test Multi-Stream TCN
    x_comb = torch.from_numpy(feats["combined"]).to(device)
    y = torch.randint(0, 262, (8,)).to(device)
    
    m_stream = ISL_MultiStream_TCN(joint_dim=128, bone_dim=120, vel_dim=126, num_classes=262).to(device)
    out1 = m_stream(x_comb)
    assert out1.shape == (8, 262)
    loss1 = out1.sum()
    loss1.backward()
    print("Multi-Stream TCN forward & backward: PASS")

    # 3. Test Conv-Transformer
    m_conv_trans = ISL_ConvTransformer(input_dim=374, d_model=256, nhead=4, num_classes=262).to(device)
    out2 = m_conv_trans(x_comb)
    assert out2.shape == (8, 262)
    loss2 = out2.sum()
    loss2.backward()
    print("Conv-Transformer forward & backward: PASS")

    # 4. Test SE-TCN
    m_se = ISL_SE_TCN(input_dim=374, num_classes=262).to(device)
    out3 = m_se(x_comb)
    assert out3.shape == (8, 262)
    loss3 = out3.sum()
    loss3.backward()
    print("SE-TCN forward & backward: PASS")

    # 5. Test Focal Loss
    focal = FocalLoss(gamma=2.0)
    out_focal = m_se(x_comb)
    fl_val = focal(out_focal, y)
    assert fl_val.item() > 0
    fl_val.backward()
    print("Focal Loss forward & backward: PASS")

    print("\nALL ADVANCED ARCHITECTURES & LOSSES PASSED 100%!")

if __name__ == "__main__":
    test_kinematics_and_models()
    import sys
    sys.stdout.flush()
    os._exit(0)
