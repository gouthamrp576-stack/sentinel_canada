"""Build the wildfire escape training table: one row per past fire, features known on day 1.

    python -m ml.build_dataset            # full build (all fires 2000-2024)
    python -m ml.build_dataset --sample   # also writes data/sample/wildfire_sample.csv for CI

Steps
1. Clean NFDB fire points (drop prescribed burns, bad coordinates, missing size/date).
2. Label: escaped = 1 if final size > 200 ha (the CCFM line between the 97 % and the 3 %).
   The final size is used ONLY for the label, never as a feature.
3. Join the fire-day weather + FWI codes from the nearest CWFIS weather station (same date).
4. Distance to the nearest community (GeoNames, population >= 100).
"""
from __future__ import annotations

import argparse
import bz2
import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from .download_data import RAW, SAMPLE, download

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "data" / "wildfire_dataset.csv"

FWI_FILES = [
    "https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/cwfis_fwi2000sv3.0_ll.csv.bz2",
    "https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/cwfis_fwi2010sv3.0_ll.csv.bz2",
    "https://cwfis.cfs.nrcan.gc.ca/downloads/fwi_obs/cwfis_fwi2020sv3.0_ll.csv.bz2",
]
MAX_STATION_KM = 150
EARTH_KM = 6371.0

# Possible column names in the CWFIS files -> our names
COLMAP = {
    "lat": ["lat", "latitude"],
    "lon": ["lon", "long", "longitude"],
    "date": ["rep_date", "date", "obs_date", "wx_date"],
    "station": ["wmo", "aes", "id", "stn_id", "station", "name"],
    "temp": ["temp", "tmp", "temperature"],
    "rh": ["rh", "relhum"],
    "wind": ["ws", "wind", "wspd"],
    "rain": ["precip", "rain", "prec", "rn_1"],
    "ffmc": ["ffmc"], "dmc": ["dmc"], "dc": ["dc"],
    "isi": ["isi"], "bui": ["bui"], "fwi": ["fwi"],
}


def _pick(cols: list[str], options: list[str]) -> str | None:
    for o in options:
        if o in cols:
            return o
    return None


def load_fwi_obs() -> pd.DataFrame:
    cache = RAW / "fwi_obs.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    parts = []
    for url in FWI_FILES:
        raw = bz2.decompress(download(url))
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        df.columns = [c.strip().lower() for c in df.columns]
        found = {k: _pick(list(df.columns), v) for k, v in COLMAP.items()}
        missing = [k for k, v in found.items() if v is None and k != "station"]
        if missing:
            raise SystemExit(
                f"Unexpected columns in {url.rsplit('/', 1)[-1]}: missing {missing}.\n"
                f"Columns are: {list(df.columns)}\nUpdate COLMAP in ml/build_dataset.py."
            )
        keep = {v: k for k, v in found.items() if v and k != "station"}
        df = df[list(keep)].rename(columns=keep)
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
        df = df[df["date"].dt.month.between(3, 11)]  # fire season only, keeps memory small
        for c in ["temp", "rh", "wind", "rain", "ffmc", "dmc", "dc", "isi", "bui", "fwi", "lat", "lon"]:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        parts.append(df.dropna(subset=["date", "lat", "lon", "fwi"]))
        print(f"  {url.rsplit('/', 1)[-1]}: {len(df):,} station-days")
    obs = pd.concat(parts, ignore_index=True)
    for c in ["temp", "rh", "wind", "rain", "ffmc", "dmc", "dc", "isi", "bui", "fwi"]:
        obs[c] = pd.to_numeric(obs[c], errors="coerce")
    if (obs["lon"] > 0).mean() > 0.9:  # some files store west longitude as positive
        obs["lon"] = -obs["lon"]
    obs = obs[(obs["lon"] < 0) & (obs["fwi"] >= 0)]
    # a station = a fixed location (ids are missing for some rows, coordinates never are)
    obs["station"] = obs["lat"].round(3).astype(str) + "_" + obs["lon"].round(3).astype(str)
    obs = obs.drop_duplicates(subset=["station", "date"])
    obs.to_parquet(cache, index=False)
    return obs


def clean_fires(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.lower() for c in df.columns]
    n0 = len(df)
    df = df[(df["year"] >= 2000) & (df["year"] <= 2024)]
    df = df[df["latitude"].between(41, 84) & df["longitude"].between(-141.5, -52)]
    df = df[df["size_ha"].notna() & (df["size_ha"] >= 0)]
    df["cause"] = df["cause"].fillna("U").str.upper().str.strip()
    df = df[~df["cause"].isin(["H-PB", "RE"])]  # prescribed burns and re-burns
    if "prescribed" in df:
        df = df[~df["prescribed"].fillna("").astype(str).str.upper().isin(["Y", "YES", "TRUE"])]
    df["date"] = pd.to_datetime(df["rep_date"], errors="coerce")
    fallback = pd.to_datetime(dict(year=df["year"], month=df["month"], day=df["day"]), errors="coerce")
    df["date"] = df["date"].fillna(fallback).dt.normalize()
    if "nfdbfireid" not in df:
        df["nfdbfireid"] = df.get("fire_id", pd.Series(range(len(df)), index=df.index)).astype(str)
    if "src_agency" not in df:
        df["src_agency"] = "unknown"
    df = df.dropna(subset=["date"])
    df = df.drop_duplicates(subset=["latitude", "longitude", "date", "size_ha"])
    df["cause"] = df["cause"].map({"N": "lightning", "H": "human"}).fillna("unknown")
    df["escaped"] = (df["size_ha"] > 200).astype(int)
    print(f"Fires: {n0:,} raw -> {len(df):,} clean; escaped share = {df['escaped'].mean():.3%}")
    return df.rename(columns={"latitude": "lat", "longitude": "lon"})[
        ["nfdbfireid", "src_agency", "lat", "lon", "date", "year", "cause", "size_ha", "escaped"]
    ].reset_index(drop=True)


def add_precip_3d(obs: pd.DataFrame) -> pd.DataFrame:
    obs = obs.sort_values(["station", "date"])
    obs["precip_3d"] = (
        obs.groupby("station")["rain"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum()).fillna(0.0)
    )
    return obs


def join_weather(fires: pd.DataFrame, obs: pd.DataFrame, k: int = 8) -> pd.DataFrame:
    """For each fire, take the nearest station (within MAX_STATION_KM) that reported on the fire day."""
    stations = obs.groupby("station")[["lat", "lon"]].median().reset_index()
    tree = BallTree(np.radians(stations[["lat", "lon"]].values), metric="haversine")
    dist, idx = tree.query(np.radians(fires[["lat", "lon"]].values), k=min(k, len(stations)))
    dist_km = dist * EARTH_KM
    by_key = obs.set_index(["station", "date"])
    by_key = by_key[~by_key.index.duplicated()]
    cols = ["temp", "rh", "wind", "precip_3d", "ffmc", "dmc", "dc", "isi", "bui", "fwi"]
    rows = []
    for i, f in enumerate(fires.itertuples()):
        rec = None
        for j in range(idx.shape[1]):
            if dist_km[i, j] > MAX_STATION_KM:
                break
            key = (stations.iloc[idx[i, j]]["station"], f.date)
            if key in by_key.index:
                r = by_key.loc[key]
                rec = {c: r[c] for c in cols} | {"station_km": dist_km[i, j]}
                break
        rows.append(rec or {c: np.nan for c in cols + ["station_km"]})
    w = pd.DataFrame(rows)
    out = pd.concat([fires.reset_index(drop=True), w], axis=1)
    before = len(out)
    out = out.dropna(subset=["fwi", "temp", "rh", "wind"])
    print(f"Weather joined: {len(out):,} of {before:,} fires have a station within {MAX_STATION_KM} km")
    return out


def add_community_distance(df: pd.DataFrame) -> pd.DataFrame:
    com = pd.read_csv(SAMPLE / "communities.csv")
    tree = BallTree(np.radians(com[["lat", "lon"]].values), metric="haversine")
    d, _ = tree.query(np.radians(df[["lat", "lon"]].values), k=1)
    df["dist_community_km"] = d[:, 0] * EARTH_KM
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="also write a small sample for CI/tests")
    args = ap.parse_args()

    fires = clean_fires(RAW / "nfdb_points_full.csv")
    obs = add_precip_3d(load_fwi_obs())
    df = add_community_distance(join_weather(fires, obs))
    df["month"] = df["date"].dt.month
    df["doy"] = df["date"].dt.day_of_year
    df["cause_lightning"] = (df["cause"] == "lightning").astype(int)
    df["cause_human"] = (df["cause"] == "human").astype(int)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df):,} rows -> {OUT}")
    print(df.groupby("year")["escaped"].agg(["count", "mean"]).tail(8))
    if args.sample:
        s = pd.concat([
            df[df["escaped"] == 1].sample(min(150, int(df["escaped"].sum())), random_state=7),
            df[df["escaped"] == 0].sample(min(1350, int((df["escaped"] == 0).sum())), random_state=7),
        ])
        s.to_csv(SAMPLE / "wildfire_sample.csv", index=False)
        print(f"Sample for CI -> {SAMPLE / 'wildfire_sample.csv'}")


if __name__ == "__main__":
    main()
