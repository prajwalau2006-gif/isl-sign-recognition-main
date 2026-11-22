"""
Squeeze-and-Excitation Temporal Convolutional Network (SE-TCN).
Enhances dilated causal 1D convolutions with channel attention to dynamically
recalibrate the importance of landmark, bone, and velocity feature channels.
"""
import torch
import torch.nn as nn

class SqueezeAndExcitation1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, max(8, channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(8, channels // reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        scale = self.fc(x).unsqueeze(-1)  # (B, C, 1)
        return x * scale


class SECausalConv1dBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SqueezeAndExcitation1D(out_channels, reduction=4)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = nn.functional.pad(x, (self.padding, 0))
        out = self.drop(self.relu(self.bn1(self.conv1(out))))
        out = nn.functional.pad(out, (self.padding, 0))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.drop(self.relu(out + residual))
        return out


class ISL_SE_TCN(nn.Module):
    def __init__(self, input_dim: int = 374, num_channels: list = None,
                 kernel_size: int = 3, num_classes: int = 262, dropout: float = 0.25):
        super().__init__()
        if num_channels is None:
            num_channels = [128, 192, 256]
        layers = []
        in_c = input_dim
        for i, out_c in enumerate(num_channels):
            dilation = 2 ** i
            layers.append(SECausalConv1dBlock(in_c, out_c, kernel_size, dilation, dropout))
            in_c = out_c
        self.tcn = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(num_channels[-1]),
            nn.Dropout(dropout),
            nn.Linear(num_channels[-1], 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> (B, D, T)
        out = self.tcn(x.transpose(1, 2))
        pooled, _ = torch.max(out, dim=2)
        return self.classifier(pooled)
