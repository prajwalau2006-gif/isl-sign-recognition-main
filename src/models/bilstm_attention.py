"""
Upgraded Bidirectional LSTM with Residual Recurrent Highway Connections
and Scaled Dot-Product Temporal Attention.
"""
import torch
import torch.nn as nn
import math

class ISL_BiLSTM_Attention(nn.Module):
    def __init__(self, input_dim: int = 374, hidden_size: int = 256, num_layers: int = 2,
                 num_classes: int = 262, dropout: float = 0.25):
        super().__init__()
        # Input projection & LayerNorm
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Layer 1 BiLSTM
        self.lstm1 = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.ln1 = nn.LayerNorm(hidden_size)

        # Layer 2 BiLSTM
        self.lstm2 = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.ln2 = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)

        # Scaled Dot-Product Attention
        self.scale = 1.0 / math.sqrt(hidden_size)
        self.attn_query = nn.Parameter(torch.randn(hidden_size, 1))
        self.attn_proj = nn.Linear(hidden_size, hidden_size)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        h0 = self.proj(x)  # (B, T, H)
        
        # Layer 1 with residual connection
        h1, _ = self.lstm1(h0)
        h1 = self.ln1(self.drop(h1) + h0)
        
        # Layer 2 with residual connection
        h2, _ = self.lstm2(h1)
        h2 = self.ln2(self.drop(h2) + h1)

        # Scaled dot-product attention pooling
        u = torch.tanh(self.attn_proj(h2))
        scores = torch.matmul(u, self.attn_query) * self.scale
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(h2 * weights, dim=1)  # (B, H)

        return self.classifier(context)
