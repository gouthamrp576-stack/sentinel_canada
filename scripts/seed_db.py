"""Load the community risk layer and the Time Machine events into the database.

    python -m scripts.seed_db

Events (all real, all public data, only data available at each moment is replayed):
  1. Wildfire - a test-period (2022-2024) fire outbreak from the National Fire Database,
     with the TRUE final size of every fire so predictions can be checked.
  2. Flood    - Ottawa River spring flood 2019 (Water Survey of Canada daily levels).
  3. Storm    - Ottawa derecho, 21 May 2022 (Open-Meteo hourly wind gusts, reanalysis).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd
from sqlalchemy import delete, select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.db import SessionLocal  # noqa: E402
from backend.app.models import Community, Event, Fire, RiverReading, WeatherObs  # noqa: E402

# Fire outbreaks to try, in order (first one with enough fires in the NFDB is used).
FIRE_EVENTS = [
    {"name": "Jasper wildfire outbreak, July 2024", "region": "AB/BC Rockies", "start": "2024-07-18", "end": "2024-07-26",
     "bbox": (51.5, 54.5, -120.5, -116.0), "center": (52.87, -118.08),
     "outcome": "Lightning fires near Jasper merged into the Jasper Complex (~33,000 ha); about a third of Jasper's buildings were lost on July 24."},
    {"name": "Quebec lightning outbreak, June 2023", "region": "Northern Quebec", "start": "2023-06-01", "end": "2023-06-09",
     "bbox": (46.5, 52.5, -80.0, -70.0), "center": (49.5, -75.0),
     "outcome": "A lightning storm started 100+ fires in a few days; many grew into some of the largest fires in Quebec's history."},
    {"name": "Nova Scotia fires, late May 2023", "region": "Nova Scotia", "start": "2023-05-26", "end": "2023-06-03",
     "bbox": (43.3, 46.0, -66.5, -60.0), "center": (44.6, -64.0),
     "outcome": "The Tantallon fire near Halifax destroyed about 150 homes; the Barrington Lake fire became the largest in NS history."},
]
FLOOD_EVENT = {"name": "Ottawa River spring flood, 2019", "region": "Ottawa-Gatineau", "start": "2019-04-15", "end": "2019-05-20",
               "center": (45.37, -75.80), "stations": ["02KF005", "02LA004"],
               "outcome": "The Ottawa River reached record levels around May 1, 2019; the City of Ottawa declared a state of emergency on April 25."}
STORM_EVENT = {"name": "Ottawa derecho, 21 May 2022", "region": "Ottawa", "start": "2022-05-21T12:00", "end": "2022-05-22T00:00",
               "center": (45.35, -75.80),
               "points": {"Ottawa (downtown)": (45.42, -75.70), "Kanata": (45.31, -75.91), "Orleans": (45.47, -75.51),
                          "Barrhaven": (45.27, -75.74), "Gatineau": (45.48, -75.70)},
               "outcome": "A derecho with gusts over 120 km/h crossed Ottawa in minutes; ~180,000 Hydro Ottawa customers lost power, some for over a week."}


def utc(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def load_communities(db) -> None:
    path = ROOT / "data" / "sample" / "communities.csv"
    df = pd.read_csv(path)
    db.execute(delete(Community))
    db.add_all(Community(name=r.name, province=r.province, lat=r.lat, lon=r.lon, population=int(r.population),
                         seniors_share=float(r.seniors_share), remote_access=bool(r.remote_access),
                         first_nation=bool(r.first_nation)) for r in df.itertuples())
    db.commit()
    print(f"Communities: {len(df):,}")


def load_fire_event(db) -> None:
    from ml.build_dataset import add_community_distance, add_precip_3d, clean_fires, join_weather, load_fwi_obs
    from ml.download_data import RAW

    fires = clean_fires(RAW / "nfdb_points_full.csv")
    obs = None
    for spec in FIRE_EVENTS:
        la0, la1, lo0, lo1 = spec["bbox"]
        sel = fires[fires.lat.between(la0, la1) & fires.lon.between(lo0, lo1)
                    & fires.date.between(pd.Timestamp(spec["start"]), pd.Timestamp(spec["end"]))]
        if len(sel) < 5:
            print(f"  {spec['name']}: only {len(sel)} fires in NFDB, trying next event")
            continue
        obs = obs if obs is not None else add_precip_3d(load_fwi_obs())
        sel = add_community_distance(join_weather(sel.reset_index(drop=True), obs))
        ev = Event(name=spec["name"], hazard="fire", start=utc(spec["start"]), end=utc(spec["end"]),
                   region=spec["region"], center_lat=spec["center"][0], center_lon=spec["center"][1], outcome=spec["outcome"])
        db.add(ev)
        db.flush()
        cols = ["temp", "rh", "wind", "precip_3d", "ffmc", "dmc", "dc", "isi", "bui", "fwi", "dist_community_km"]
        for r in sel.itertuples():
            db.add(Fire(source="CWFIS_NFDB", lat=r.lat, lon=r.lon, cause=r.cause, event_id=ev.id,
                        detected_at=r.date.to_pydatetime().replace(tzinfo=timezone.utc) + timedelta(hours=14),
                        features={c: float(getattr(r, c)) for c in cols}, final_size_ha=float(r.size_ha)))
        db.commit()
        print(f"Fire event: {spec['name']} with {len(sel)} fires ({int((sel.size_ha > 200).sum())} escaped)")
        return
    print("WARNING: no fire event loaded (NFDB has no fires in the candidate windows)")


def load_flood_event(db) -> None:
    from ml.train_flood import fetch_levels

    stations = {}
    p = ROOT / "data" / "sample" / "river_stations.json"
    if p.exists():
        stations = json.loads(p.read_text())
    ev = Event(name=FLOOD_EVENT["name"], hazard="flood", start=utc(FLOOD_EVENT["start"]), end=utc(FLOOD_EVENT["end"]),
               region=FLOOD_EVENT["region"], center_lat=FLOOD_EVENT["center"][0], center_lon=FLOOD_EVENT["center"][1],
               outcome=FLOOD_EVENT["outcome"])
    db.add(ev)
    db.flush()
    n = 0
    for sid in FLOOD_EVENT["stations"]:
        lv = fetch_levels(sid)
        if lv.empty:
            continue
        flood_level = stations.get(sid, {}).get("flood_level_m") or float(lv[lv.date.dt.year <= 2017]["level_m"].quantile(0.98))
        w = lv[(lv.date >= FLOOD_EVENT["start"]) & (lv.date <= FLOOD_EVENT["end"])]
        for r in w.itertuples():
            db.add(RiverReading(station_id=sid, station_name=r.station_name, lat=r.lat, lon=r.lon,
                                observed_at=r.date.to_pydatetime().replace(tzinfo=timezone.utc), level_m=r.level_m,
                                flow=r.flow, flood_level_m=flood_level, event_id=ev.id))
            n += 1
    db.commit()
    print(f"Flood event: {n} daily readings")


def load_storm_event(db) -> None:
    ev = Event(name=STORM_EVENT["name"], hazard="weather", start=utc(STORM_EVENT["start"]), end=utc(STORM_EVENT["end"]),
               region=STORM_EVENT["region"], center_lat=STORM_EVENT["center"][0], center_lon=STORM_EVENT["center"][1],
               outcome=STORM_EVENT["outcome"])
    db.add(ev)
    db.flush()
    n = 0
    for name, (lat, lon) in STORM_EVENT["points"].items():
        r = httpx.get("https://archive-api.open-meteo.com/v1/archive", params={
            "latitude": lat, "longitude": lon, "start_date": "2022-05-21", "end_date": "2022-05-22",
            "hourly": "wind_gusts_10m,precipitation,temperature_2m", "timezone": "UTC"}, timeout=60)
        r.raise_for_status()
        h = r.json()["hourly"]
        for t, g, p, temp in zip(h["time"], h["wind_gusts_10m"], h["precipitation"], h["temperature_2m"]):
            when = datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
            if ev.start <= when <= ev.end:
                db.add(WeatherObs(location=f"event{ev.id}:{name}", lat=lat, lon=lon, observed_at=when,
                                  wind=g, precip=p, temp=temp))
                n += 1
    db.commit()
    print(f"Storm event: {n} hourly observations")


def main() -> None:
    db = SessionLocal()
    try:
        load_communities(db)
        for ev in db.scalars(select(Event)).all():  # re-runnable: clear old events
            db.execute(delete(Fire).where(Fire.event_id == ev.id))
            db.execute(delete(RiverReading).where(RiverReading.event_id == ev.id))
            db.execute(delete(WeatherObs).where(WeatherObs.location.like(f"event{ev.id}:%")))
            db.delete(ev)
        db.commit()
        load_fire_event(db)
        load_flood_event(db)
        load_storm_event(db)
    finally:
        db.close()
    print("Seed complete.")


if __name__ == "__main__":
    main()
