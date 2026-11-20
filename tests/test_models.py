"""
Automated unit tests for model forward pass, tensor shapes, and gradient computation.
"""
import pytest
import torch
from src.models import (
    ISL_MLP,
    ISL_LSTM,
    ISL_LSTM_Attention,
    ISL_BiLSTM_Attention,
    ISL_CNN_BiLSTM,
    ISL_Transformer,
    ISL_TCN
)

def test_models_forward_and_backward():
    batch_size = 4
    seq_len = 48
    input_dim = 128
    num_classes = 262

    x = torch.randn(batch_size, seq_len, input_dim)
    target = torch.randint(0, num_classes, (batch_size,))
    criterion = torch.nn.CrossEntropyLoss()

    models = [
        ("MLP", ISL_MLP(sequence_length=seq_len, input_dim=input_dim, num_classes=num_classes)),
        ("LSTM", ISL_LSTM(input_dim=input_dim, num_classes=num_classes)),
        ("LSTM_Attention", ISL_LSTM_Attention(input_dim=input_dim, num_classes=num_classes)),
        ("BiLSTM_Attention", ISL_BiLSTM_Attention(input_dim=input_dim, num_classes=num_classes)),
        ("CNN_BiLSTM", ISL_CNN_BiLSTM(input_dim=input_dim, num_classes=num_classes)),
        ("Transformer", ISL_Transformer(input_dim=input_dim, num_classes=num_classes)),
        ("TCN", ISL_TCN(input_dim=input_dim, num_classes=num_classes))
    ]

    for name, model in models:
        # Forward pass
        logits = model(x)
        assert logits.shape == (batch_size, num_classes), f"{name} shape mismatch: {logits.shape}"

        # Backward pass (gradient check)
        loss = criterion(logits, target)
        loss.backward()
        for p_name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"{name}: param {p_name} has no gradient!"

        print(f"PASS: {name} | Logits shape: {logits.shape} | Loss: {loss.item():.4f}")

if __name__ == "__main__":
    test_models_forward_and_backward()
