"""Second model: will a river station cross its flood level within the next 48 h?

    python -m ml.train_flood

Data: Water Survey of Canada daily mean water levels (ECCC GeoMet OGC API, the HYDAT
archive) + Open-Meteo daily weather. Public, no key.

Flood level: the official flood stage is not in the open API, so we use a documented
proxy - each station's 98th percentile of daily level over the training years.
Rain / snowmelt "forecast" features use observed weather of the next 48 h
(a perfect-forecast proxy; documented as a known limit).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd

from .features import FLOOD_FEATURES, flood_row
from .train_wildfire import metrics_at, pick_threshold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "ml" / "models"
GEOMET = "https://api.weather.gc.ca/collections/hydrometric-daily-mean/items"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

# Stations with well-known floods (verify names print correctly on first run)
STATIONS = {
    "02KF005": "Ottawa River at Britannia",
    "02LA004": "Rideau River at Ottawa",
    "08MF005": "Fraser River at Hope",
    "05BH004": "Bow River at Calgary",
    "05OC001": "Red River at Emerson",
    "05BJ010": "Elbow River below Glenmore Dam",
}
START, END = "2003-01-01", "2024-12-31"


def fetch_levels(station: str) -> pd.DataFrame:
    cache = RAW / f"hydro_{station}.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    rows, offset = [], 0
    while True:
        r = httpx.get(GEOMET, params={"STATION_NUMBER": station, "datetime": f"{START}/{END}",
                                      "limit": 10000, "offset": offset, "f": "json"}, timeout=120)
        r.raise_for_status()
        feats = r.json().get("features", [])
        if not feats:
            break
        for f in feats:
            p = f["properties"]
            lon, lat = f["geometry"]["coordinates"][:2]
            rows.append({"station_id": station, "station_name": p.get("STATION_NAME"), "date": p["DATE"],
                         "level_m": p.get("LEVEL"), "flow": p.get("DISCHARGE"), "lat": lat, "lon": lon})
        offset += len(feats)
        if len(feats) < 10000:
            break
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df.to_csv(cache, index=False)
    print(f"  {station} {df['station_name'].iloc[0]}: {len(df):,} days")
    return df


def fetch_weather(lat: float, lon: float, station: str) -> pd.DataFrame:
    cache = RAW / f"wx_{station}.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    import time

    for attempt in range(6):  # free tier allows ~600 "call units" per minute; 22 years counts as many
        r = httpx.get(OPEN_METEO_ARCHIVE, params={
            "latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
            "daily": "precipitation_sum,snowfall_sum,temperature_2m_mean", "timezone": "auto"}, timeout=180)
        if r.status_code != 429:
            break
        print(f"  Open-Meteo rate limit - waiting 65 s (attempt {attempt + 1}/6)...")
        time.sleep(65)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date"})
    d["date"] = pd.to_datetime(d["date"])
    d.to_csv(cache, index=False)
    return d


def build_station(levels: pd.DataFrame, wx: pd.DataFrame, flood_level: float) -> pd.DataFrame:
    df = levels.sort_values("date").set_index("date").asfreq("D")
    df["level_m"] = df["level_m"].interpolate(limit=3)
    df = df.join(wx.set_index("date"), how="left")
    df["change_3d_m"] = df["level_m"] - df["level_m"].shift(3)
    df["precip_forecast_48h"] = df["precipitation_sum"].shift(-1).rolling(2).sum().shift(-1)
    # snowmelt proxy: positive degree-days in next 48 h when snow has fallen in the last 30 days
    snow_30d = df["snowfall_sum"].rolling(30, min_periods=1).sum()
    pdd = df["temperature_2m_mean"].clip(lower=0)
    df["snowmelt_forecast_48h"] = (pdd.shift(-1).rolling(2).sum().shift(-1) * (snow_30d > 1)).fillna(0)
    future_max = df["level_m"][::-1].rolling(2, min_periods=1).max()[::-1].shift(-1)
    df["label"] = ((future_max >= flood_level) & (df["level_m"] < flood_level)).astype(int)
    df["flood_level_m"] = flood_level
    df["month"] = df.index.month
    df = df.dropna(subset=["level_m", "change_3d_m", "precip_forecast_48h"])
    df = df[df["level_m"] < flood_level]  # only days not already in flood (the decision point)
    feats = pd.DataFrame([flood_row(r) for r in df[["level_m", "flood_level_m", "change_3d_m",
                          "precip_forecast_48h", "snowmelt_forecast_48h", "month"]].to_dict("records")],
                         index=df.index)
    return pd.concat([feats, df[["label", "station_id"]]], axis=1).reset_index()


def main() -> None:
    from xgboost import XGBClassifier

    RAW.mkdir(parents=True, exist_ok=True)
    frames, station_info = [], {}
    for sid in STATIONS:
        lv = fetch_levels(sid)
        if lv.empty or lv["level_m"].notna().sum() < 1000:
            print(f"  skipping {sid}: not enough level data")
            continue
        flood_level = float(lv[lv.date.dt.year <= 2017]["level_m"].quantile(0.98))
        wx = fetch_weather(lv["lat"].iloc[0], lv["lon"].iloc[0], sid)
        frames.append(build_station(lv, wx, flood_level))
        station_info[sid] = {"name": lv["station_name"].iloc[0], "lat": lv["lat"].iloc[0],
                             "lon": lv["lon"].iloc[0], "flood_level_m": round(flood_level, 3)}
    df = pd.concat(frames, ignore_index=True)
    df["year"] = df["date"].dt.year
    train, val, test = df[df.year <= 2017], df[df.year.between(2018, 2020)], df[df.year >= 2021]
    print(f"Flood rows train {len(train):,} val {len(val):,} test {len(test):,}; positives {df.label.mean():.2%}")

    spw = float((train.label == 0).sum() / max(train.label.sum(), 1))
    model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                          colsample_bytree=0.9, scale_pos_weight=spw, eval_metric="aucpr", random_state=42)
    model.fit(train[FLOOD_FEATURES], train.label)
    p_va = model.predict_proba(val[FLOOD_FEATURES])[:, 1]
    p_te = model.predict_proba(test[FLOOD_FEATURES])[:, 1]
    thr = pick_threshold(val.label.values, p_va, 0.80)
    # Baseline: "level within X m of flood level"
    base_thr = pick_threshold(val.label.values, -val.margin_m.values, 0.80)
    results = {
        "baseline_margin_rule": {"rule": f"margin <= {-base_thr:.2f} m",
                                 "test": metrics_at(test.label.values, -test.margin_m.values, base_thr)},
        "xgboost": {"val": metrics_at(val.label.values, p_va, thr), "test": metrics_at(test.label.values, p_te, thr)},
    }
    version = "flood-xgb-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FLOOD_FEATURES, "threshold": thr,
                 "uncertain_from": pick_threshold(val.label.values, p_va, 0.95), "version": version,
                 "stations": station_info}, MODELS / "flood_model.joblib")
    (MODELS / "flood_metrics.json").write_text(json.dumps(
        {"version": version, "threshold": thr, "stations": station_info, "results": results}, indent=2, default=str))
    (ROOT / "data" / "sample" / "river_stations.json").write_text(json.dumps(station_info, indent=2))
    for k, v in results.items():
        m = v["test"]
        print(f"{k:22s} recall {m['recall']:.3f} precision {m['precision']:.3f} PR-AUC {m['pr_auc']:.3f}")
    print(f"Saved {version}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
