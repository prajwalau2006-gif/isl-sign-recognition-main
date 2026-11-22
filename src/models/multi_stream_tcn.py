"""
Multi-Stream Temporal Convolutional Network (3S-TCN).
Extracts independent spatiotemporal representations for:
1. Joint Stream (coordinates + flags)
2. Bone Stream (anatomical structural orientation)
3. Velocity Stream (dynamic temporal motion)
Fuses representations via late cross-feature concatenation and classification.
"""
import torch
import torch.nn as nn
from src.models.tcn import ChausalConv1dBlock

class SingleStreamTCN(nn.Module):
    def __init__(self, in_channels: int, num_channels: list, kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        layers = []
        c_in = in_channels
        for i, c_out in enumerate(num_channels):
            dilation = 2 ** i
            layers.append(ChausalConv1dBlock(c_in, c_out, kernel_size, dilation, dropout))
            c_in = c_out
        self.network = nn.Sequential(*layers)
        self.out_dim = num_channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> transpose to (B, D, T) for 1D conv
        h = self.network(x.transpose(1, 2))
        # Global max temporal pooling
        pooled, _ = torch.max(h, dim=2)
        return pooled


class ISL_MultiStream_TCN(nn.Module):
    """
    3-Stream TCN processing Joint (128), Bone (120), and Velocity (126) streams.
    Can accept either 3 separate tensors or a single combined (B, T, 374) tensor.
    """
    def __init__(self, joint_dim: int = 128, bone_dim: int = 120, vel_dim: int = 126,
                 num_channels: list = None, num_classes: int = 262, dropout: float = 0.3):
        super().__init__()
        if num_channels is None:
            num_channels = [128, 128, 128]

        self.joint_dim = joint_dim
        self.bone_dim = bone_dim
        self.vel_dim = vel_dim

        # Three dedicated stream backbones
        self.joint_stream = SingleStreamTCN(joint_dim, num_channels, kernel_size=3, dropout=dropout)
        self.bone_stream = SingleStreamTCN(bone_dim, num_channels, kernel_size=3, dropout=dropout)
        self.vel_stream = SingleStreamTCN(vel_dim, num_channels, kernel_size=3, dropout=dropout)

        fused_dim = self.joint_stream.out_dim + self.bone_stream.out_dim + self.vel_stream.out_dim  # 128 * 3 = 384

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # If passed single combined tensor of shape (B, T, 374):
        if x.dim() == 3 and x.size(-1) == (self.joint_dim + self.bone_dim + self.vel_dim):
            x_joint = x[..., :self.joint_dim]
            x_bone = x[..., self.joint_dim:self.joint_dim + self.bone_dim]
            x_vel = x[..., self.joint_dim + self.bone_dim:]
        else:
            raise ValueError(f"Expected input dimension {self.joint_dim + self.bone_dim + self.vel_dim}, got {x.size(-1)}")

        h_j = self.joint_stream(x_joint)
        h_b = self.bone_stream(x_bone)
        h_v = self.vel_stream(x_vel)

        fused = torch.cat([h_j, h_b, h_v], dim=1)
        return self.classifier(fused)
