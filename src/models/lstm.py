"""
Upgraded Unidirectional LSTM and LSTM + Attention with Layer Normalization
and Residual Recurrent Inter-Layer Connections.
"""
import torch
import torch.nn as nn
import math

class ISL_LSTM(nn.Module):
    """
    Standard Unidirectional LSTM with Layer Normalization and Residual Highway.
    """
    def __init__(self, input_dim: int = 374, hidden_size: int = 256, num_layers: int = 2,
                 num_classes: int = 262, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.lstm1 = nn.LSTM(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)

        # Dual pooling: last step + temporal mean
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.proj(x)
        h1, _ = self.lstm1(h0)
        h1 = self.ln1(self.drop(h1) + h0)
        h2, (hn, _) = self.lstm2(h1)
        h2 = self.ln2(self.drop(h2) + h1)

        # Dual context: final hidden state + global mean
        h_last = hn[-1]
        h_mean = torch.mean(h2, dim=1)
        context = torch.cat([h_last, h_mean], dim=1)
        return self.classifier(context)


class ISL_LSTM_Attention(nn.Module):
    """
    Unidirectional LSTM equipped with Scaled Dot-Product Temporal Attention.
    """
    def __init__(self, input_dim: int = 374, hidden_size: int = 256, num_layers: int = 2,
                 num_classes: int = 262, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.lstm1 = nn.LSTM(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)

        # Scaled dot-product attention
        self.scale = 1.0 / math.sqrt(hidden_size)
        self.attn_query = nn.Parameter(torch.randn(hidden_size, 1))
        self.attn_proj = nn.Linear(hidden_size, hidden_size)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.proj(x)
        h1, _ = self.lstm1(h0)
        h1 = self.ln1(self.drop(h1) + h0)
        h2, _ = self.lstm2(h1)
        h2 = self.ln2(self.drop(h2) + h1)

        u = torch.tanh(self.attn_proj(h2))
        scores = torch.matmul(u, self.attn_query) * self.scale
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(h2 * weights, dim=1)
        return self.classifier(context)
