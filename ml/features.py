"""Feature definitions shared by training (ml/) and serving (backend/).

Only information known on the day a fire starts is allowed. Final size, out date
and anything measured later must NEVER be added here (that would be leakage).
"""
from __future__ import annotations

import math
from datetime import datetime

FIRE_FEATURES: list[str] = [
    "month", "doy", "lat", "lon",
    "cause_lightning", "cause_human",
    "temp", "rh", "wind", "precip_3d",
    "ffmc", "dmc", "dc", "isi", "bui", "fwi",
    "dist_community_km",
]

# Plain-language names used in explanations shown to users.
FEATURE_LABELS: dict[str, str] = {
    "month": "Month",
    "doy": "Day of year",
    "lat": "Latitude",
    "lon": "Longitude",
    "cause_lightning": "Lightning-caused",
    "cause_human": "Human-caused",
    "temp": "Temperature (°C)",
    "rh": "Relative humidity (%)",
    "wind": "Wind speed (km/h)",
    "precip_3d": "Rain in past 3 days (mm)",
    "ffmc": "Fine Fuel Moisture Code",
    "dmc": "Duff Moisture Code",
    "dc": "Drought Code",
    "isi": "Initial Spread Index",
    "bui": "Buildup Index",
    "fwi": "Fire Weather Index",
    "dist_community_km": "Distance to nearest community (km)",
}

FLOOD_FEATURES: list[str] = [
    "margin_m", "level_ratio", "change_3d_m", "precip_forecast_48h",
    "snowmelt_forecast_48h", "month_sin", "month_cos",
]


def fire_row(d: dict) -> dict:
    """Turn raw inputs (dict with lat, lon, date, cause, weather, FWI codes) into model features."""
    date = d["date"]
    if isinstance(date, str):
        date = datetime.fromisoformat(date)
    cause = (d.get("cause") or "unknown").lower()
    dist = d.get("dist_community_km")
    return {
        "month": date.month,
        "doy": date.timetuple().tm_yday,
        "lat": float(d["lat"]),
        "lon": float(d["lon"]),
        "cause_lightning": 1 if cause == "lightning" else 0,
        "cause_human": 1 if cause == "human" else 0,
        "temp": float(d["temp"]),
        "rh": float(d["rh"]),
        "wind": float(d["wind"]),
        "precip_3d": float(d.get("precip_3d") or 0.0),
        "ffmc": float(d["ffmc"]),
        "dmc": float(d["dmc"]),
        "dc": float(d["dc"]),
        "isi": float(d["isi"]),
        "bui": float(d["bui"]),
        "fwi": float(d["fwi"]),
        "dist_community_km": float(dist) if dist is not None else float("nan"),
    }


def flood_row(d: dict) -> dict:
    level, flood = float(d["level_m"]), float(d["flood_level_m"])
    m = int(d["month"])
    return {
        "margin_m": flood - level,
        "level_ratio": level / flood if flood else 0.0,
        "change_3d_m": float(d["change_3d_m"]),
        "precip_forecast_48h": float(d.get("precip_forecast_48h") or 0.0),
        "snowmelt_forecast_48h": float(d.get("snowmelt_forecast_48h") or 0.0),
        "month_sin": math.sin(2 * math.pi * m / 12),
        "month_cos": math.cos(2 * math.pi * m / 12),
    }


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def reason_text(feature: str, value, impact: float) -> str:
    """One plain-English sentence for a SHAP contribution."""
    label = FEATURE_LABELS.get(feature, feature)
    direction = "raises" if impact > 0 else "lowers"
    if feature.startswith("cause_"):
        shown = "yes" if value == 1 else "no"
    elif isinstance(value, float) and math.isnan(value):
        shown = "unknown"
    else:
        shown = f"{value:.0f}" if isinstance(value, (int, float)) else str(value)
    return f"{label} = {shown} → {direction} escape risk"
