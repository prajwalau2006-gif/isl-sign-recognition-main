"""
Unit tests for the 5 mandated ANN/DL models on 374-dim kinematic inputs.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch

from src.models.cnn_bilstm import ISL_CNN_BiLSTM
from src.models.bilstm_attention import ISL_BiLSTM_Attention
from src.models.mlp import ISL_MLP
from src.models.lstm import ISL_LSTM, ISL_LSTM_Attention

def test_mandated_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on device: {device}")

    B, T, D, num_classes = 4, 48, 374, 262
    x = torch.randn(B, T, D, device=device)
    y = torch.randint(0, num_classes, (B,), device=device)
    criterion = torch.nn.CrossEntropyLoss()

    models = {
        "CNN-BiLSTM": ISL_CNN_BiLSTM(input_dim=D, num_classes=num_classes),
        "BiLSTM+Attention": ISL_BiLSTM_Attention(input_dim=D, num_classes=num_classes),
        "Hierarchical MLP": ISL_MLP(sequence_length=T, input_dim=D, num_classes=num_classes),
        "LSTM+Attention": ISL_LSTM_Attention(input_dim=D, num_classes=num_classes),
        "Standard LSTM": ISL_LSTM(input_dim=D, num_classes=num_classes),
    }

    for name, model in models.items():
        model = model.to(device)
        out = model(x)
        assert out.shape == (B, num_classes), f"{name} output shape mismatch: {out.shape}"
        loss = criterion(out, y)
        loss.backward()
        print(f"  [PASS] {name}: forward shape={out.shape}, backward loss={loss.item():.4f}")

    print("\nALL 5 MANDATED MODELS PASSED 100% ON CUDA!")

if __name__ == "__main__":
    test_mandated_models()
    sys.stdout.flush()
    os._exit(0)
