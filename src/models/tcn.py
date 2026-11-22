import torch
import torch.nn as nn

class ChausalConv1dBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        # Causal padding
        out = nn.functional.pad(x, (self.padding, 0))
        out = self.drop(self.relu(self.bn1(self.conv1(out))))
        out = nn.functional.pad(out, (self.padding, 0))
        out = self.drop(self.relu(self.bn2(self.conv2(out))))
        return self.relu(out + residual)


class ISL_TCN(nn.Module):
    """
    Temporal Convolutional Network (TCN) with dilated causal convolutions.
    """
    def __init__(self, input_dim: int = 128, num_channels: list = None,
                 kernel_size: int = 3, num_classes: int = 262, dropout: float = 0.2):
        super().__init__()
        if num_channels is None:
            num_channels = [128, 128, 128]
        layers = []
        in_c = input_dim
        for i, out_c in enumerate(num_channels):
            dilation = 2 ** i
            layers.append(ChausalConv1dBlock(in_c, out_c, kernel_size, dilation, dropout))
            in_c = out_c
        self.tcn = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_channels[-1], num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> (B, D, T)
        out = self.tcn(x.transpose(1, 2))
        # Global max pooling over temporal axis
        pooled, _ = torch.max(out, dim=2)
        return self.classifier(pooled)
