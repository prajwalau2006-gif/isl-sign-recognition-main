"""
Unified v2 model zoo for the controlled Phase 1 comparison.

Every model maps a feature sequence (B, T, D) to class logits (B, C) and
shares the same hidden width, dropout and classifier head so differences in
results come from the architecture, not from unequal tuning.

Mapping to the project proposal (EL Phase-1, "Model Comparison" row):
    "CNN"                 -> CNN            (1-D temporal CNN over per-frame landmark features)
    "CNN-LSTM"            -> CNN_LSTM
    "CNN-BiLSTM"          -> CNN_BiLSTM
    "Attention-based"     -> LSTM_Attention, BiLSTM_Attention, CNN_BiLSTM_Attention
    baselines             -> MLP (pure ANN), LSTM, BiLSTM

Note on "CNN": the proposal's CNN extracts spatial features. Here spatial
information (handshape, hand position) is first captured by MediaPipe
landmarks + the v2 feature builder, and the CNN learns local spatio-temporal
patterns over those per-frame vectors. A pixel-level 2-D/3-D CNN was ruled
out (see docs/FINAL_WORKFLOW_DECISION.md): ~13 training videos per class and
a 4 GB RTX 2050 cannot train one reliably, and it would be far too slow for
the Phase 2 real-time webcam target.

Models with attention can return their per-frame attention weights
(``return_attention=True``) for the Phase 2 dashboard.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    """Additive (Bahdanau-style) temporal attention pooling."""

    def __init__(self, dim: int, attn_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor):
        w = torch.softmax(self.score(torch.tanh(self.proj(h))).squeeze(-1), dim=1)  # (B, T)
        return torch.bmm(w.unsqueeze(1), h).squeeze(1), w


class ConvBlock(nn.Module):
    """Residual 1-D conv block over time: Conv -> BN -> GELU -> Dropout (+ skip)."""

    def __init__(self, c_in: int, c_out: int, k: int = 5, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, k, padding=k // 2)
        self.bn = nn.BatchNorm1d(c_out)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):  # (B, C, T)
        return self.drop(self.act(self.bn(self.conv(x)))) + self.skip(x)


def _head(dim: int, num_classes: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, num_classes))


class SequenceClassifier(nn.Module):
    """Configurable frontend -> temporal encoder -> pooling -> head."""

    def __init__(self, input_dim: int, num_classes: int, *, frontend: str, encoder: str,
                 pooling: str, hidden: int = 256, conv_layers: int = 2, rnn_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.frontend_type, self.encoder_type, self.pooling = frontend, encoder, pooling

        # --- per-frame / local frontend
        if frontend == "linear":
            self.frontend = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden),
                                          nn.GELU(), nn.Dropout(dropout))
        elif frontend == "mlp":
            self.frontend = nn.Sequential(
                nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        elif frontend == "conv":
            blocks, c = [], input_dim
            for _ in range(conv_layers):
                blocks.append(ConvBlock(c, hidden, 5, dropout))
                c = hidden
            self.frontend = nn.Sequential(*blocks)
        else:
            raise ValueError(frontend)

        # --- temporal encoder
        if encoder == "none":
            self.encoder, out_dim = None, hidden
        elif encoder in ("lstm", "bilstm"):
            bi = encoder == "bilstm"
            self.encoder = nn.LSTM(hidden, hidden // 2 if bi else hidden, num_layers=rnn_layers,
                                   batch_first=True, bidirectional=bi,
                                   dropout=dropout if rnn_layers > 1 else 0.0)
            out_dim = hidden
        else:
            raise ValueError(encoder)

        # --- pooling
        if pooling == "attention":
            self.attn = AttentionPool(out_dim)
            head_dim = out_dim
        elif pooling == "meanmax":
            head_dim = out_dim * 2
        elif pooling == "last_mean":
            head_dim = out_dim * 2
        else:
            raise ValueError(pooling)
        self.head = _head(head_dim, num_classes, dropout)

    def pooled(self, x: torch.Tensor):
        """Sequence -> pooled representation z (before the classifier head) and attention weights."""
        if self.frontend_type == "conv":
            h = self.frontend(x.transpose(1, 2)).transpose(1, 2)
        else:
            h = self.frontend(x)
        if self.encoder is not None:
            h, _ = self.encoder(h)

        attn = None
        if self.pooling == "attention":
            z, attn = self.attn(h)
        elif self.pooling == "meanmax":
            z = torch.cat([h.mean(1), h.amax(1)], dim=-1)
        else:  # last_mean (for unidirectional LSTMs: final state carries the full sequence)
            z = torch.cat([h[:, -1], h.mean(1)], dim=-1)
        return z, attn

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """L2-normalised embedding (LayerNorm of z, as seen by the head) for few-shot prototypes."""
        z, _ = self.pooled(x)
        return nn.functional.normalize(self.head[0](z), dim=-1)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        z, attn = self.pooled(x)
        logits = self.head(z)
        return (logits, attn) if return_attention else logits


# name -> (frontend, encoder, pooling)
MODEL_SPECS = {
    "MLP":                  ("mlp",    "none",   "meanmax"),
    "CNN":                  ("conv",   "none",   "meanmax"),
    "LSTM":                 ("linear", "lstm",   "last_mean"),
    "BiLSTM":               ("linear", "bilstm", "meanmax"),
    "LSTM_Attention":       ("linear", "lstm",   "attention"),
    "BiLSTM_Attention":     ("linear", "bilstm", "attention"),
    "CNN_LSTM":             ("conv",   "lstm",   "last_mean"),
    "CNN_BiLSTM":           ("conv",   "bilstm", "meanmax"),
    "CNN_BiLSTM_Attention": ("conv",   "bilstm", "attention"),
}


def build_model(name: str, input_dim: int, num_classes: int, **kw) -> SequenceClassifier:
    if name not in MODEL_SPECS:
        raise ValueError(f"Unknown model {name}. Options: {list(MODEL_SPECS)}")
    frontend, encoder, pooling = MODEL_SPECS[name]
    if name == "CNN":
        kw.setdefault("conv_layers", 4)  # deeper conv stack when it is the only temporal model
    return SequenceClassifier(input_dim, num_classes, frontend=frontend, encoder=encoder,
                              pooling=pooling, **kw)
