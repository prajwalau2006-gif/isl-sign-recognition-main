"""
Hybrid 1D Conv + Shallow Transformer Architecture.
Inspired by the 1st Place Winning Solution of the Google Isolated Sign Language Recognition competition.
Combines:
1. 3-layer 1D Convolutional frontend (local temporal smoothing and kinematic feature extraction)
2. 2-layer Shallow Transformer Encoder (global multi-head self-attention without parameter bloat)
3. Global temporal pooling and regularized classification head
"""
import math
import torch
import torch.nn as nn

class Conv1dBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Conv1d(in_c, out_c, kernel_size, padding="same")
        self.bn = nn.BatchNorm1d(out_c)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        res = self.res(x)
        out = self.drop(self.act(self.bn(self.conv(x))))
        return out + res


class ISL_ConvTransformer(nn.Module):
    def __init__(self, input_dim: int = 374, d_model: int = 256, nhead: int = 4,
                 num_conv_layers: int = 3, num_transformer_layers: int = 2,
                 dim_feedforward: int = 512, num_classes: int = 262, dropout: float = 0.25):
        super().__init__()
        self.input_dim = input_dim
        
        # 1. 1D Convolutional Frontend
        conv_layers = []
        c_in = input_dim
        conv_channels = [128, 192, d_model] if num_conv_layers == 3 else [d_model] * num_conv_layers
        for c_out in conv_channels:
            conv_layers.append(Conv1dBlock(c_in, c_out, kernel_size=3, dropout=dropout))
            c_in = c_out
        self.conv_frontend = nn.Sequential(*conv_layers)

        # Positional Encoding
        max_len = 128
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

        # 2. Shallow Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        # 3. Classifier Head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> Conv expects (B, D, T)
        h = self.conv_frontend(x.transpose(1, 2))  # (B, d_model, T)
        h = h.transpose(1, 2)  # (B, T, d_model)
        
        # Add positional encoding
        h = h + self.pe[:, :h.size(1)]
        
        # Self-Attention
        encoded = self.transformer(h)  # (B, T, d_model)
        
        # Temporal Average Pooling
        pooled = torch.mean(encoded, dim=1)
        return self.classifier(pooled)
