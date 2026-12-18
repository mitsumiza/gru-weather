"""GRU-модель для прогноза вероятности обрыва провода."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.dataset import FEATURE_COLS


class GRUForecaster(nn.Module):
    """GRU + линейный слой: окно (B, 24, F) -> логит (B,)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        # batch_first=True: вход (B, T, F)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # dropout в nn.GRU работает только при num_layers > 1
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, _ = self.gru(x)          # out: (B, T, H)
        last = out[:, -1, :]          # берём последний шаг: (B, H)
        logit = self.head(last).squeeze(-1)  # (B,)
        return logit


def make_model(cfg: dict) -> nn.Module:
    """Фабрика моделей по параметрам из конфига."""
    mcfg = cfg["model"]
    model_type = mcfg.get("type", "gru").lower()
    input_size = len(FEATURE_COLS)

    if model_type == "gru":
        return GRUForecaster(
            input_size=input_size,
            hidden_size=mcfg.get("hidden_size", 64),
            num_layers=mcfg.get("num_layers", 2),
            dropout=mcfg.get("dropout", 0.2),
        )
    raise ValueError(f"Неизвестный тип модели: {model_type}")