"""Признаки и синтетическая вероятность обрыва провода для Волгограда.

Нагрузка от гололёда считается по формуле ПУЭ 2.5.52:
    P_нг = π * K_i * K_d * b_э * (d + K_i * K_d * b_э) * ρ * g * 10^-3
Толщина стенки гололёда b_э — динамическая, растёт во времени по погоде и тает при положительной температуре.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit


# физические параметры
WIRE_DIAMETER_MM = 15.2          # d — диаметр провода, мм (АС-120/19)
ICE_DENSITY_KG_M3 = 900.0        # ρ — плотность льда
G = 9.81                         # ускорение свободного падения
K_I = 1.0                        # коэффициент рельефа
K_D = 0.95                       # коэффициент диаметра
B_NORM_MM = 15.0                 # b_норм — нормативная толщина, мм (район III)
B_MAX_MM = 40.0                  # ограничение сверху, чтобы не улететь

# коэффициенты скорости роста/таяния (калибруются)
K_FREEZE = 0.01                  # вклад мороза
K_WIND = 0.5                     # вклад ветра (в степени 0.5)
K_PRECIP = 0.6                   # вклад осадков
K_HUMID = 0.4                    # вклад влажности
K_SNOW = 0.3                     # вклад снегопада
K_MELT = 0.05                    # скорость таяния при T > 0, мм/(ч*°C)
RISK_SCALE = 5.0                 # ширина сигмоиды для вероятности (под масштаб P_ng после 1e-6)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет производные признаки к погодному DataFrame."""
    df = df.copy()

    # ощущаемая температура (упрощённая wind chill)
    t = df["temperature_2m"]
    v = df["wind_speed_10m"].clip(lower=0.1)
    df["wind_chill"] = (
        13.12 + 0.6215 * t - 11.37 * (v ** 0.16) + 0.3965 * t * (v ** 0.16)
    )

    # скорость изменения температуры за 3 часа
    df["temp_rate_3h"] = df["temperature_2m"].diff(3)

    # флаг мороза
    df["is_freezing"] = (df["temperature_2m"] < 0).astype(int)

    # температура смоченного термометра (Stull 2011)
    rh = df["relative_humidity_2m"].clip(1, 100)
    df["wet_bulb"] = (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return df


def _ice_growth(df: pd.DataFrame) -> pd.Series:
    """Почасовой прирост толщины льда (мм/ч) по всем погодным переменным."""
    T = df["temperature_2m"]
    W = df["wind_speed_10m"].clip(lower=0)
    P = df["precipitation"].fillna(0)
    H = df["relative_humidity_2m"].fillna(0) / 100.0
    S = df["snowfall"].fillna(0)

    growth = (
        K_FREEZE
        * (-T).clip(lower=0)                       # мороз
        * (0.5 + K_WIND * W ** 0.5)                # ветер
        * (K_PRECIP * P + K_HUMID * H)             # влага
        * (1.0 + K_SNOW * S)                       # снег
    )
    melt = K_MELT * T.clip(lower=0)                # таяние при плюсе
    return (growth - melt).fillna(0.0)


def _ice_load_mm(b_mm: pd.Series) -> pd.Series:
    """Нагрузка от гололёда по ПУЭ 2.5.52, Н/м."""
    return (
        np.pi
        * K_I
        * K_D
        * b_mm
        * (WIRE_DIAMETER_MM + K_I * K_D * b_mm)
        * ICE_DENSITY_KG_M3
        * G
        * 1e-6          # перевод мм^2 в м^2 (b_э и d в мм, ρ*g в СИ)
    )


def simulate_ice_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Накопление льда по погоде -> нагрузка ПУЭ -> вероятность обрыва (0..1)."""
    df = df.copy()

    # 1. накопление толщины льда во времени
    db = _ice_growth(df)
    df["b_e_mm"] = db.cumsum().clip(lower=0, upper=B_MAX_MM)

    # 2. нагрузка по ПУЭ
    df["P_ng_N_per_m"] = _ice_load_mm(df["b_e_mm"])

    # 3. критическая нагрузка при нормативной толщине
    P_crit = float(_ice_load_mm(pd.Series([B_NORM_MM])).iloc[0])

    # 4. вероятность через численно устойчивую сигмоиду от превышения порога
    x = (df["P_ng_N_per_m"] - P_crit) / RISK_SCALE
    prob = expit(x)

    # при положительной температуре риска нет (лёд не держится)
    prob = prob.where(df["temperature_2m"] < 0, 0.0)

    df["ice_risk_prob"] = prob.astype(float)
    return df


def build_processed(cfg: dict) -> pd.DataFrame:
    """Читает data/raw/weather.csv, добавляет признаки и вероятность, сохраняет в data/processed."""
    root = Path(__file__).resolve().parent.parent
    raw_path = root / "data" / "raw" / "weather.csv"
    out_path = root / "data" / "processed" / "dataset.csv"

    df = pd.read_csv(raw_path, parse_dates=["time"], index_col="time")
    df = add_features(df)
    df = simulate_ice_risk(df)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)
    return df

if __name__ == "__main__":
    import sys
    import yaml
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT))

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    df = build_processed(cfg)
    print(f"Saved {len(df)} rows to data/processed/dataset.csv")
    print(df[["temperature_2m", "b_e_mm", "P_ng_N_per_m", "ice_risk_prob"]].describe())
    print("доля ice_risk_prob > 0.5:", (df["ice_risk_prob"] > 0.5).mean())