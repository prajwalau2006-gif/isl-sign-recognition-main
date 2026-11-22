"""
Upgraded CNN-BiLSTM with Multi-Scale 1D Conv Frontend,
LayerNorm Bidirectional LSTM, and Scaled Dot-Product Temporal Attention.
"""
import torch
import torch.nn as nn
import math

class Conv1dResidualBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Conv1d(in_c, out_c, kernel_size, padding="same")
        self.bn = nn.BatchNorm1d(out_c)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return self.drop(self.act(self.bn(self.conv(x)))) + self.res(x)


class ScaledDotProductTemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(hidden_dim)
        self.query = nn.Parameter(torch.randn(hidden_dim, 1))
        self.proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, H)
        u = torch.tanh(self.proj(x))  # (B, T, H)
        scores = torch.matmul(u, self.query) * self.scale  # (B, T, 1)
        weights = torch.softmax(scores, dim=1)  # (B, T, 1)
        context = torch.sum(x * weights, dim=1)  # (B, H)
        return context


class ISL_CNN_BiLSTM(nn.Module):
    def __init__(self, input_dim: int = 374, conv_channels: int = 192, hidden_size: int = 256,
                 num_layers: int = 2, num_classes: int = 262, dropout: float = 0.25):
        super().__init__()
        # 1. 3-layer 1D Convolutional Frontend
        self.conv_frontend = nn.Sequential(
            Conv1dResidualBlock(input_dim, conv_channels, kernel_size=3, dropout=dropout),
            Conv1dResidualBlock(conv_channels, conv_channels, kernel_size=3, dropout=dropout),
            Conv1dResidualBlock(conv_channels, hidden_size, kernel_size=3, dropout=dropout)
        )
        
        # 2. 2-layer Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True
        )
        self.ln_lstm = nn.LayerNorm(hidden_size * 2)

        # 3. Scaled Dot-Product Attention Pooling
        self.attention = ScaledDotProductTemporalAttention(hidden_size * 2)

        # 4. Classification Head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> Conv expects (B, D, T)
        h_conv = self.conv_frontend(x.transpose(1, 2)).transpose(1, 2)  # (B, T, hidden_size)
        seq, _ = self.lstm(h_conv)  # (B, T, 2H)
        seq = self.ln_lstm(seq)
        context = self.attention(seq)  # (B, 2H)
        return self.classifier(context)
