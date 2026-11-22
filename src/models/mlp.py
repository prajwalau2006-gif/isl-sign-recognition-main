"""
Hierarchical Spatio-Temporal MLP (Temporal Flattening Baseline).
Solves the parameter-explosion collapse of naive flattening by using
frame-level spatial embedding, temporal subsampling, and regularized classification.
"""
import torch
import torch.nn as nn

class ISL_MLP(nn.Module):
    def __init__(self, sequence_length: int = 48, input_dim: int = 374, num_classes: int = 262, dropout: float = 0.3):
        super().__init__()
        # 1. Frame-Level Spatial Embedding (shared across timesteps)
        self.frame_spatial_mlp = nn.Sequential(
            nn.Linear(input_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
            nn.GELU()
        )

        # 2. Temporal Subsampling (pools 48 frames into 16 segments)
        # Input (B, 96, 48) -> (B, 96, 16)
        self.temporal_pool = nn.AdaptiveAvgPool1d(16)
        
        # Flattened dimension: 16 * 96 = 1536
        flat_dim = 16 * 96

        # 3. Regularized Deep Classification MLP
        self.classifier = nn.Sequential(
            nn.Linear(flat_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        B, T, D = x.shape
        # Spatial embedding per frame
        h = self.frame_spatial_mlp(x)  # (B, T, 96)
        # Temporal subsampling: transpose to (B, 96, T)
        h_sub = self.temporal_pool(h.transpose(1, 2))  # (B, 96, 16)
        # Flatten across time
        h_flat = h_sub.flatten(start_dim=1)  # (B, 1536)
        return self.classifier(h_flat)
