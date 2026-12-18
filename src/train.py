"""Цикл обучения GRUForecaster на окнах из dataset.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import build_datasets
from src.model import make_model


# порог бинаризации для ROC AUC: риск = 1, если ice_risk_prob > 0.75
AUC_THRESHOLD = 0.75


def set_seed(seed) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, np.ndarray, np.ndarray]:
    """Возвращает (loss, y_true, y_pred_prob)."""
    model.eval()
    losses = []
    preds, trues = [], []
    criterion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            loss = criterion(logits, yb)
            losses.append(loss.item())
            probs = torch.sigmoid(logits).cpu().numpy()
            preds.append(probs)
            trues.append(yb.cpu().numpy())
    y_true = np.concatenate(trues)
    y_pred = np.concatenate(preds)
    return float(np.mean(losses)), y_true, y_pred


def _auc_binarized(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = AUC_THRESHOLD) -> float:
    """ROC AUC по бинаризованной цели (y_true > threshold)."""
    y_bin = (y_true > threshold).astype(int)
    if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
        return float("nan")
    try:
        return float(roc_auc_score(y_bin, y_pred))
    except ValueError:
        return float("nan")


def train(cfg: dict) -> str:
    set_seed(cfg["training"].get("seed", 42))

    ds = build_datasets(cfg)
    batch_size = cfg["training"].get("batch_size", 64)

    train_loader = DataLoader(ds["train"], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ds["val"], batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ds["test"], batch_size=batch_size, shuffle=False)

    model = make_model(cfg)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"].get("lr", 1e-3))

    epochs = cfg["training"].get("epochs", 50)
    patience = cfg["training"].get("early_stopping_patience", 5)

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        train_loss = float(np.mean(train_losses))

        val_loss, yv_true, yv_pred = evaluate(model, val_loader)
        val_mae = mean_absolute_error(yv_true, yv_pred)
        val_auc = _auc_binarized(yv_true, yv_pred)

        # диагностика: доля «рискованных» в цели и в предсказании
        yv_bin = (yv_true > AUC_THRESHOLD).astype(int)
        pred_bin = (yv_pred > AUC_THRESHOLD).astype(int)
        print(f"epoch {epoch:02d} | train_loss {train_loss:.4f} | "
              f"val_loss {val_loss:.4f} | val_MAE {val_mae:.4f} | val_AUC {val_auc:.4f} | "
              f"y>0.75: {yv_bin.mean():.3f} | pred>0.75: {pred_bin.mean():.3f}")

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
            ckpt_path = ROOT / "models" / "best.pt"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": best_state,
                "scaler": ds["scaler"],
                "feature_cols": ds["feature_cols"],
                "config": cfg,
            }, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping on epoch {epoch} (patience {patience})")
                break

    # финальная оценка на test лучшей моделью
    if best_state is not None:
        model.load_state_dict(best_state)
    test_loss, yt_true, yt_pred = evaluate(model, test_loader)
    test_mae = mean_absolute_error(yt_true, yt_pred)
    test_auc = _auc_binarized(yt_true, yt_pred)
    yt_bin = (yt_true > AUC_THRESHOLD).astype(int)
    pred_bin = (yt_pred > AUC_THRESHOLD).astype(int)
    print(f"\nTEST | loss {test_loss:.4f} | MAE {test_mae:.4f} | AUC {test_auc:.4f} | "
          f"y>0.75: {yt_bin.mean():.3f} | pred>0.75: {pred_bin.mean():.3f}")

    return str(ROOT / "models" / "best.pt")


if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    ckpt = train(cfg)
    print(f"Best checkpoint: {ckpt}")