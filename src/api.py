"""Клиент Open-Meteo: история и прогноз погоды для Волгограда."""
from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import openmeteo_requests
from retry_requests import retry


retry_session = retry(retries=5, backoff_factor=0.2)  # повторы при сбоях сети
openmeteo = openmeteo_requests.Client(session=retry_session)  # создаем клиент Open-Meteo


def _params(cfg, start: str, end: str) -> dict:
    """Параметры запроса к Open-Meteo из конфига."""
    return {
        "latitude": cfg["station"]["lat"],
        "longitude": cfg["station"]["lon"],
        "start_date": start,
        "end_date": end,
        "hourly": cfg["features"]["weather_cols"],
        "timezone": cfg["station"]["timezone"],
    }


def _to_dataframe(responses, weather_cols: list[str], timezone: str) -> pd.DataFrame:
    """Вывод Open-Meteo -> DataFrame с DatetimeIndex."""
    response = responses[0]
    hourly = response.Hourly()

    # время берём из Time()/TimeEnd()/Interval()
    start = hourly.Time()
    end = hourly.TimeEnd()
    interval = hourly.Interval()  # шаг в секундах, для почасовых = 3600

    # время в секундах и погодные колонки
    timestamps = pd.date_range(
        start=pd.to_datetime(start, unit="s"),
        end=pd.to_datetime(end, unit="s"),
        freq=f"{interval}s",
        inclusive="left",
    )

    data = {"time": timestamps}
    # собираем словарь для DataFrame
    for i, col in enumerate(weather_cols):
        data[col] = hourly.Variables(i).ValuesAsNumpy()

    df = pd.DataFrame(data).set_index("time")
    # Open-Meteo отдаёт время в UTC — переводим в таймзону станции
    df.index = df.index.tz_localize("UTC").tz_convert(timezone)
    return df


def fetch_history(cfg) -> pd.DataFrame:
    """История за период (архив Open-Meteo)."""
    params = _params(cfg, cfg["data"]["history_start"], cfg["data"]["history_end"])
    responses = openmeteo.weather_api(
        "https://archive-api.open-meteo.com/v1/archive", params=params
    )
    return _to_dataframe(
        responses, cfg["features"]["weather_cols"], cfg["station"]["timezone"]
    )


def fetch_forecast(cfg, hours: int = 12) -> pd.DataFrame:
    """Прогноз на ближайшие 12 часов (endpoint forecast)."""
    end = (datetime.now() + timedelta(hours=hours)).strftime("%Y-%m-%d")
    params = _params(cfg, date.today().strftime("%Y-%m-%d"), end)
    responses = openmeteo.weather_api(
        "https://api.open-meteo.com/v1/forecast", params=params
    )
    return _to_dataframe(
        responses, cfg["features"]["weather_cols"], cfg["station"]["timezone"]
    )