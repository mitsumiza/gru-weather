"""Инференс: история + свежий прогноз Open-Meteo -> вероятность обрыва через 6 часов."""
from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent  # корень проекта
sys.path.insert(0, str(ROOT))

from src.api import fetch_history, fetch_forecast
from src.features import add_features
from src.model import make_model


def predict(cfg: dict, ckpt_path: Path, hours: int = 36):
    """Возвращает (вероятность, время цели, окно, время 'сейчас')."""
    # 1. загрузка чекпоинта (weights_only=False — чекпоинт свой, источник доверенный)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = make_model(ckpt.get("config", cfg))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    scaler = ckpt["scaler"]
    feature_cols = ckpt["feature_cols"]
    window = cfg["data"]["window_hours"]
    horizon = cfg["data"]["horizon_hours"]

    # 2. короткий хвост истории за последние 3 дня (не весь год)
    cfg_hist = deepcopy(cfg)
    cfg_hist["data"]["history_start"] = (
        date.today() - timedelta(days=3)
    ).strftime("%Y-%m-%d")
    cfg_hist["data"]["history_end"] = date.today().strftime("%Y-%m-%d")
    hist = fetch_history(cfg_hist)

    # 3. свежий прогноз
    fc = fetch_forecast(cfg, hours=hours)

    # 4. склеиваем: история + прогноз, дубликаты по времени — оставляем прогноз
    df = pd.concat([hist, fc])
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # 5. признаки и отбрасывание NaN (первые строки после diff(3))
    df = add_features(df)
    df = df.dropna(subset=feature_cols)

    # 6. текущий момент — последняя строка, которая не позже now
    now = pd.Timestamp.now(tz=df.index.tz)
    current_idx = df.index.searchsorted(now, side="right") - 1
    if current_idx < window - 1:
        raise ValueError(
            f"Не хватает истории до текущего момента: {current_idx + 1} строк, нужно {window}"
        )

    target_idx = current_idx + horizon
    if target_idx >= len(df):
        raise ValueError(
            f"Прогноз не покрывает горизонт {horizon} ч: есть {len(df) - current_idx - 1} ч вперёд"
        )

    # 7. окно — 24 часа ДО текущего момента (включая текущий час)
    win_df = df.iloc[current_idx - window + 1 : current_idx + 1]
    target_time = df.index[target_idx]
    now_time = df.index[current_idx]

    # 8. «тёплая погода»: если в целевой точке >= 0 °C — риск 0
    if df["temperature_2m"].iloc[target_idx] >= 0:
        return 0.0, target_time, win_df, now_time

    # 9. нормализация и инференс
    x = win_df[feature_cols].to_numpy(dtype=np.float32)
    x = scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape).astype(np.float32)
    x_t = torch.tensor(x, dtype=torch.float32).unsqueeze(0)  # (1, window, F)

    with torch.no_grad():
        logit = model(x_t)
        prob = torch.sigmoid(logit).item()

    return prob, target_time, win_df, now_time


def _fmt(ts: pd.Timestamp) -> str:
    """Явный формат: дата, время, таймзона."""
    return ts.strftime("%d.%m.%Y %H:%M %Z")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "best.pt"))
    parser.add_argument("--hours", type=int, default=36)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    prob, target_time, win_df, now_time = predict(
        cfg, Path(args.checkpoint), hours=args.hours
    )

    last = win_df.iloc[-1]
    print(f"Сейчас:  {_fmt(now_time)}")
    print(f"Цель:    {_fmt(target_time)}  (+{cfg['data']['horizon_hours']} ч)")
    print(f"Погода сейчас: {last['temperature_2m']:.1f} °C, "
          f"влажность {last['relative_humidity_2m']:.0f}%, "
          f"ветер {last['wind_speed_10m']:.1f} м/с")
    print(f"Риск обрыва на {cfg['data']['horizon_hours']} ч: {prob:.0%}")
    if prob >= 0.75:
        print("⚠️  ПРЕДУПРЕЖДЕНИЕ: высокий риск обрыва")


if __name__ == "__main__":
    main()