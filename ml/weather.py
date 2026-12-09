"""Open-Meteo weather (no API key) -> daily noon weather -> FWI codes.

Used by BOTH training (historical archive) and serving (live forecast API), so a
fire's features are computed the same way in both places.
"""
from __future__ import annotations

import time
from datetime import date, datetime, timedelta

import httpx
import pandas as pd

from .fwi import run_series

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY = "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"


def _get(url: str, params: dict, retries: int = 4) -> dict:
    for attempt in range(retries):
        try:
            r = httpx.get(url, params=params, timeout=60)
            if r.status_code == 429:  # rate limited: wait and retry
                time.sleep(20 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError:
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("Open-Meteo request failed after retries")


def hourly_to_daily_noon(js: dict) -> pd.DataFrame:
    """Noon local temp/RH/wind and 24 h rain ending at noon - the inputs the FWI system expects."""
    h = pd.DataFrame(js["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h = h.rename(columns={
        "temperature_2m": "temp", "relative_humidity_2m": "rh",
        "wind_speed_10m": "wind", "precipitation": "precip",
    })
    h["precip"] = h["precip"].fillna(0.0)
    # rain in the 24 h ending at noon: shift timestamps by +11 h, so 13:00 yesterday..12:00 today share a date
    h["fwi_day"] = (h["time"] + pd.Timedelta(hours=11)).dt.date
    rain = h.groupby("fwi_day")["precip"].sum()
    noon = h[h["time"].dt.hour == 12].copy()
    noon["date"] = noon["time"].dt.date
    noon["rain"] = noon["date"].map(rain).fillna(0.0)
    noon = noon.dropna(subset=["temp", "rh", "wind"])
    return noon[["date", "temp", "rh", "wind", "rain"]].reset_index(drop=True)


def spinup_start(day: date) -> date:
    """FWI codes start from standard values on Apr 1 (approx. snowmelt), or 30 days earlier for early fires."""
    apr1 = date(day.year, 4, 1)
    return min(apr1, day - timedelta(days=30))


def fwi_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Add ffmc/dmc/dc/isi/bui/fwi and 3-day rain to a daily noon table."""
    rows = run_series([
        {"date": pd.Timestamp(r.date), "temp": r.temp, "rh": r.rh, "wind": r.wind, "rain": r.rain}
        for r in daily.itertuples()
    ])
    out = pd.DataFrame(rows)
    out["date"] = out["date"].dt.date
    # rain in the 3 days BEFORE the fire day (not including it)
    out["precip_3d"] = out["rain"].shift(1).rolling(3, min_periods=1).sum().fillna(0.0)
    return out


def historical_fwi(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    js = _get(ARCHIVE_URL, {
        "latitude": round(lat, 3), "longitude": round(lon, 3),
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "hourly": HOURLY, "timezone": "auto", "wind_speed_unit": "kmh",
    })
    return fwi_table(hourly_to_daily_noon(js))


def live_fwi(lat: float, lon: float, past_days: int = 92, forecast_days: int = 3) -> pd.DataFrame:
    """Recent + forecast daily FWI for a point (forecast API keeps up to 92 past days)."""
    js = _get(FORECAST_URL, {
        "latitude": round(lat, 3), "longitude": round(lon, 3),
        "past_days": past_days, "forecast_days": forecast_days,
        "hourly": HOURLY, "timezone": "auto", "wind_speed_unit": "kmh",
    })
    return fwi_table(hourly_to_daily_noon(js))


def fire_day_inputs(lat: float, lon: float, when: datetime, live: bool = False) -> dict:
    """Weather + FWI inputs for a fire on its start day (what the model needs)."""
    day = when.date()
    if live:
        tbl = live_fwi(lat, lon)
    else:
        tbl = historical_fwi(lat, lon, spinup_start(day), day)
    row = tbl[tbl["date"] == day]
    if row.empty:
        row = tbl[tbl["date"] <= day].tail(1)
    r = row.iloc[0]
    return {k: float(r[k]) for k in ["temp", "rh", "wind", "precip_3d", "ffmc", "dmc", "dc", "isi", "bui", "fwi"]}
