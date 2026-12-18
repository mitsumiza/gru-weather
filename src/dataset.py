"""Скользящие окна и PyTorch Dataset для прогноза ice_risk_prob."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


# признаки, которые идут в модель (порядок важен — сохраняется в чекпоинте)
FEATURE_COLS = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "wind_gusts_10m", "precipitation", "snowfall",
    "wind_chill", "temp_rate_3h", "is_freezing", "wet_bulb",
]
TARGET_COL = "ice_risk_prob"


def make_windows(
    df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    target_col: str = TARGET_COL,
    window: int = 24,
    horizon: int = 6,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Скользящие окна: X (N, window, F), y (N,), times (N,) — время цели."""
    values = df[feature_cols].to_numpy(dtype=np.float32)
    target = df[target_col].to_numpy(dtype=np.float32)
    times = df.index

    X, y, t_out = [], [], []
    for i in range(len(df) - window - horizon + 1):
        x_win = values[i : i + window]
        # пропускаем окна с NaN (первые строки после diff(3))
        if np.isnan(x_win).any():
            continue
        X.append(x_win)
        y.append(target[i + window + horizon - 1])
        t_out.append(times[i + window + horizon - 1])

    return np.stack(X), np.array(y, dtype=np.float32), pd.DatetimeIndex(t_out)


def random_split(
    X: np.ndarray, y: np.ndarray, times: pd.DatetimeIndex,
    train_frac: float = 0.7, val_frac: float = 0.15, seed: int = 42,
):
    """Случайное разбиение окон — допустимо, т.к. окна уже независимы.

    Каждое окно — самостоятельный пример (прошлое -> будущее),
    поэтому перемешивание не создаёт утечки будущего.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    tr = idx[:n_train]
    va = idx[n_train:n_train + n_val]
    te = idx[n_train + n_val:]
    return (
        (X[tr], y[tr], times[tr]),
        (X[va], y[va], times[va]),
        (X[te], y[te], times[te]),
    )


def scale_features(X_train, X_val, X_test):
    """StandardScaler: fit на train, transform на val/test (без утечки)."""
    scaler = StandardScaler()
    flat_train = X_train.reshape(-1, X_train.shape[-1])
    scaler.fit(flat_train)

    def _transform(X):
        flat = X.reshape(-1, X.shape[-1])
        return scaler.transform(flat).reshape(X.shape).astype(np.float32)

    return _transform(X_train), _transform(X_val), _transform(X_test), scaler


class IceDataset(Dataset):
    """PyTorch Dataset: X (N, 24, 10) -> y (N,)."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def build_datasets(cfg: dict):
    """Читает dataset.csv -> окна -> сплит -> нормализация -> Dataset."""
    root = Path(__file__).resolve().parent.parent
    path = root / "data" / "processed" / "dataset.csv"
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")

    window = cfg["data"]["window_hours"]
    horizon = cfg["data"]["horizon_hours"]

    X, y, times = make_windows(df, window=window, horizon=horizon)
    (Xtr, ytr, ttr), (Xva, yva, tva), (Xte, yte, tte) = random_split(X, y, times)
    Xtr, Xva, Xte, scaler = scale_features(Xtr, Xva, Xte)

    return {
        "train": IceDataset(Xtr, ytr),
        "val": IceDataset(Xva, yva),
        "test": IceDataset(Xte, yte),
        "times": {"train": ttr, "val": tva, "test": tte},
        "scaler": scaler,
        "feature_cols": FEATURE_COLS,
    }


if __name__ == "__main__":
    import sys
    import yaml

    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT))

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    ds = build_datasets(cfg)
    for name in ("train", "val", "test"):
        d = ds[name]
        print(f"{name}: {len(d)} примеров, X shape {tuple(d.X.shape)}, "
              f"y range [{d.y.min():.3f}, {d.y.max():.3f}], "
              f"доля y>0.5: {(d.y > 0.5).float().mean():.3f}")
    print("feature_cols:", ds["feature_cols"])