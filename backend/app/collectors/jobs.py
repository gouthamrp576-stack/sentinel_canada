"""Live data collectors. Each job pulls public data and stores it in PostgreSQL.

- fires:   NASA FIRMS VIIRS hotspots over Canada (needs free FIRMS_MAP_KEY), clustered into fires
- rivers:  ECCC real-time hydrometric levels for our flood stations
- alerts:  ECCC city page weather warnings (all Canadian cities in one call)
- weather: current conditions + FWI for a few key places (from Open-Meteo, FWI computed in-house)
"""
from __future__ import annotations

import csv
import io
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from sqlalchemy import select

from ml.features import haversine_km

from ..config import ROOT, get_settings
from ..db import SessionLocal
from ..models import Community, Fire, RiverReading, WeatherAlert, WeatherObs

log = logging.getLogger(__name__)
CANADA_BBOX = "-141,41.5,-52,70"
GEOMET = "https://api.weather.gc.ca/collections"
STATIONS_FILE = ROOT / "data" / "sample" / "river_stations.json"
DEFAULT_STATIONS = {
    "02KF005": {"name": "Ottawa River at Britannia"}, "02LA004": {"name": "Rideau River at Ottawa"},
    "08MF005": {"name": "Fraser River at Hope"}, "05BH004": {"name": "Bow River at Calgary"},
    "05OC001": {"name": "Red River at Emerson"},
}
KEY_PLACES = {"Ottawa": (45.42, -75.70), "Fort McMurray": (56.73, -111.38), "Kelowna": (49.89, -119.50),
              "Yellowknife": (62.45, -114.37), "Thunder Bay": (48.38, -89.25), "Winnipeg": (49.90, -97.14)}


def _stations() -> dict:
    if STATIONS_FILE.exists():
        return json.loads(Path(STATIONS_FILE).read_text())
    return DEFAULT_STATIONS


def collect_fires(max_new_with_features: int = 25) -> int:
    key = get_settings().firms_map_key
    if not key or key.startswith("your"):
        log.info("FIRMS_MAP_KEY not set - skipping fire collection")
        return 0
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/VIIRS_NOAA20_NRT/{CANADA_BBOX}/1"
    r = httpx.get(url, timeout=60)
    r.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(r.text)))
    db = SessionLocal()
    added = 0
    try:
        recent = db.scalars(select(Fire).where(Fire.event_id.is_(None),
                                               Fire.detected_at >= datetime.now(timezone.utc) - timedelta(days=3))).all()
        for row in rows:
            lat, lon = float(row["latitude"]), float(row["longitude"])
            # one "fire" per 2 km cluster: skip hotspots next to a fire we already track
            if any(haversine_km(lat, lon, f.lat, f.lon) < 2.0 for f in recent):
                continue
            t = f"{row['acq_date']} {row['acq_time'].zfill(4)[:2]}:{row['acq_time'].zfill(4)[2:]}"
            fire = Fire(source="FIRMS_VIIRS", lat=lat, lon=lon, cause="unknown",
                        detected_at=datetime.strptime(t, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc),
                        frp=float(row.get("frp") or 0))
            if added < max_new_with_features:
                fire.features = fire_features(db, lat, lon, fire.detected_at, live=True)
            db.add(fire)
            recent.append(fire)
            added += 1
        db.commit()
    finally:
        db.close()
    log.info("FIRMS: %d hotspots -> %d new fires", len(rows), added)
    return added


def fire_features(db, lat: float, lon: float, when: datetime, live: bool) -> dict | None:
    """Day-1 model inputs for a fire: weather + FWI codes + distance to nearest community."""
    from ml.weather import fire_day_inputs

    try:
        feats = fire_day_inputs(lat, lon, when, live=live)
    except Exception as e:
        log.warning("weather for fire at %.2f,%.2f failed: %s", lat, lon, e)
        return None
    box = 3.0
    near = db.scalars(select(Community).where(Community.lat.between(lat - box, lat + box),
                                              Community.lon.between(lon - box * 2, lon + box * 2))).all()
    feats["dist_community_km"] = min((haversine_km(lat, lon, c.lat, c.lon) for c in near), default=None)
    return feats


def collect_rivers() -> int:
    db = SessionLocal()
    n = 0
    try:
        for sid, info in _stations().items():
            r = httpx.get(f"{GEOMET}/hydrometric-realtime/items", params={
                "STATION_NUMBER": sid, "f": "json", "limit": 24, "sortby": "-DATETIME"}, timeout=60)
            if r.status_code != 200:
                log.warning("hydrometric %s -> HTTP %s", sid, r.status_code)
                continue
            for f in r.json().get("features", []):
                p = f["properties"]
                when = datetime.fromisoformat(p["DATETIME"].replace("Z", "+00:00"))
                exists = db.scalars(select(RiverReading.id).where(RiverReading.station_id == sid,
                                                                 RiverReading.observed_at == when)).first()
                if exists or p.get("LEVEL") is None:
                    continue
                lon, lat = f["geometry"]["coordinates"][:2]
                db.add(RiverReading(station_id=sid, station_name=p.get("STATION_NAME") or info.get("name"),
                                    lat=lat, lon=lon, observed_at=when, level_m=p.get("LEVEL"),
                                    flow=p.get("DISCHARGE"), flood_level_m=info.get("flood_level_m")))
                n += 1
        db.commit()
    finally:
        db.close()
    log.info("Rivers: %d new readings", n)
    return n


def _warning_text(w) -> tuple[str, str | None]:
    if isinstance(w, dict):
        desc = w.get("description") or w.get("headline") or w.get("type") or w
        if isinstance(desc, dict):
            desc = desc.get("en") or next(iter(desc.values()), "")
        sev = w.get("type") or w.get("priority")
        if isinstance(sev, dict):
            sev = sev.get("en")
        return str(desc), (str(sev) if sev else None)
    return str(w), None


def collect_weather_alerts() -> int:
    r = httpx.get(f"{GEOMET}/citypageweather-realtime/items", params={"f": "json", "limit": 1000, "lang": "en"}, timeout=120)
    r.raise_for_status()
    db = SessionLocal()
    n = 0
    try:
        since = datetime.now(timezone.utc) - timedelta(hours=12)
        for f in r.json().get("features", []):
            p = f["properties"]
            for w in p.get("warnings") or []:
                text, sev = _warning_text(w)
                if not text or text == "{}":
                    continue
                name = (p.get("name") or {}).get("en", "")
                dup = db.scalars(select(WeatherAlert.id).where(WeatherAlert.region == name, WeatherAlert.headline == text,
                                                              WeatherAlert.issued_at >= since)).first()
                if dup:
                    continue
                lon, lat = f["geometry"]["coordinates"][:2]
                db.add(WeatherAlert(region=name, lat=lat, lon=lon, headline=text, severity=sev))
                n += 1
        db.commit()
    finally:
        db.close()
    log.info("Weather alerts: %d new", n)
    return n


def collect_weather() -> int:
    from ml.weather import live_fwi

    db = SessionLocal()
    n = 0
    try:
        today = datetime.now(timezone.utc).date()
        for name, (lat, lon) in KEY_PLACES.items():
            try:
                tbl = live_fwi(lat, lon, past_days=60, forecast_days=1)
            except Exception as e:
                log.warning("weather %s failed: %s", name, e)
                continue
            row = tbl[tbl["date"] <= today].tail(1).iloc[0]
            db.add(WeatherObs(location=name, lat=lat, lon=lon, observed_at=datetime.now(timezone.utc),
                              temp=float(row.temp), humidity=float(row.rh), wind=float(row.wind),
                              precip=float(row.rain), fwi=float(row.fwi)))
            n += 1
        db.commit()
    finally:
        db.close()
    return n
