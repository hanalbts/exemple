"""The four architectures compared in the project.

All models take a batch of windows of shape (batch, window, n_features)
and return one RUL estimate per window, shape (batch,).
"""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Baseline: the window is flattened, so temporal order is not modelled explicitly."""

    def __init__(self, n_features: int, window: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_features * window, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CNN1D(nn.Module):
    """1-D convolutions along the time axis (sensors are the input channels)."""

    def __init__(self, n_features: int, window: int, channels: int = 64,
                 kernel: int = 5, dropout: float = 0.2):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2),
                                 nn.BatchNorm1d(c_out), nn.ReLU())

        self.features = nn.Sequential(block(n_features, channels),
                                      block(channels, channels),
                                      block(channels, channels // 2))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(channels // 2 * window, 64), nn.ReLU(),
                                  nn.Linear(64, 1))

    def forward(self, x):
        x = x.transpose(1, 2)            # (B, F, T) for Conv1d
        return self.head(self.features(x)).squeeze(-1)


class LSTMRegressor(nn.Module):
    """Stacked LSTM; the hidden state after the last cycle feeds a small regression head."""

    def __init__(self, n_features: int, window: int, hidden: int = 64,
                 layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers,
                            batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class TransformerRegressor(nn.Module):
    """Transformer encoder with learned positional embeddings and mean pooling over time."""

    def __init__(self, n_features: int, window: int, d_model: int = 64, heads: int = 4,
                 layers: int = 2, ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 32),
                                  nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        h = self.encoder(self.proj(x) + self.pos[:, : x.size(1)])
        return self.head(h.mean(dim=1)).squeeze(-1)


MODELS = {
    "mlp": MLP,
    "cnn": CNN1D,
    "lstm": LSTMRegressor,
    "transformer": TransformerRegressor,
}

MODEL_NAMES = {"mlp": "MLP", "cnn": "1D-CNN", "lstm": "LSTM", "transformer": "Transformer"}


def build_model(name: str, n_features: int, window: int) -> nn.Module:
    return MODELS[name](n_features, window)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
