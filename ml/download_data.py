"""Download all public datasets used for training.

    python -m ml.download_data

1. CWFIS National Fire Database (NRCan) fire points, 2000+  -> data/raw/nfdb_points.csv
2. GeoNames Canada populated places (CC-BY 4.0)            -> data/raw/geonames_CA.txt
3. Builds the community risk layer                          -> data/sample/communities.csv

Open Government Licence - Canada (NFDB), CC-BY 4.0 (GeoNames). No personal data.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SAMPLE = ROOT / "data" / "sample"

# Full NFDB point file (ALL fire sizes). Note: the WFS service only returns large fires.
NFDB_TXT_ZIP = "https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_pnt/current_version/NFDB_point_txt.zip"
GEONAMES_CA = "https://download.geonames.org/export/dump/CA.zip"

# StatCan, Census of Population 2021: share of population aged 65+ by province/territory
# https://www150.statcan.gc.ca/n1/daily-quotidien/220427/mc-a004-eng.htm
SENIORS_SHARE_2021 = {
    "NL": 0.236, "PE": 0.212, "NS": 0.222, "NB": 0.228, "QC": 0.206, "ON": 0.185,
    "MB": 0.171, "SK": 0.175, "AB": 0.148, "BC": 0.203, "YT": 0.150, "NT": 0.100, "NU": 0.044,
}
GEONAMES_ADMIN1 = {
    "01": "AB", "02": "BC", "03": "MB", "04": "NB", "05": "NL", "07": "NS", "08": "ON",
    "09": "PE", "10": "QC", "11": "SK", "12": "YT", "13": "NT", "14": "NU",
}
INDIGENOUS_WORDS = ("first nation", "reserve", "indian", "nation", "band", "cree", "dene", "metis", "inuit")


def download(url: str, timeout: int = 600) -> bytes:
    print(f"Downloading {url[:90]}...")
    with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as r:
        r.raise_for_status()
        buf = io.BytesIO()
        for chunk in r.iter_bytes():
            buf.write(chunk)
    print(f"  {buf.tell() / 1e6:.1f} MB")
    return buf.getvalue()


def get_nfdb() -> Path:
    out = RAW / "nfdb_points_full.csv"
    if out.exists():
        print(f"NFDB already downloaded: {out}")
        return out
    with zipfile.ZipFile(io.BytesIO(download(NFDB_TXT_ZIP))) as z:
        member = max((m for m in z.infolist() if m.filename.lower().endswith((".txt", ".csv"))), key=lambda m: m.file_size)
        raw = z.read(member)
    first = raw[:2000].decode("latin-1").splitlines()[0]
    sep = "\t" if first.count("\t") > first.count(",") else ","
    df = pd.read_csv(io.BytesIO(raw), sep=sep, encoding="latin-1", low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[pd.to_numeric(df["year"], errors="coerce") >= 2000]
    df.to_csv(out, index=False)
    big = (pd.to_numeric(df["size_ha"], errors="coerce") > 200).mean()
    print(f"NFDB rows (2000+): {len(df):,}; share over 200 ha = {big:.1%} (should be a few %)")
    return out


def get_geonames() -> Path:
    out = RAW / "geonames_CA.txt"
    if out.exists():
        print(f"GeoNames already downloaded: {out}")
        return out
    with zipfile.ZipFile(io.BytesIO(download(GEONAMES_CA))) as z:
        out.write_bytes(z.read("CA.txt"))
    return out


def build_communities(geonames_path: Path) -> Path:
    cols = ["geonameid", "name", "asciiname", "alternatenames", "lat", "lon", "fclass", "fcode",
            "cc", "cc2", "admin1", "admin2", "admin3", "admin4", "population", "elevation",
            "dem", "tz", "modified"]
    g = pd.read_csv(geonames_path, sep="\t", names=cols, dtype={"admin1": str}, low_memory=False,
                    quoting=3)
    g = g[(g["fclass"] == "P") & (g["population"] >= 100)].copy()
    g["province"] = g["admin1"].map(GEONAMES_ADMIN1)
    g = g.dropna(subset=["province"])
    g["seniors_share"] = g["province"].map(SENIORS_SHARE_2021)
    lname = g["name"].str.lower()
    g["first_nation"] = lname.apply(lambda s: any(w in s for w in INDIGENOUS_WORDS))
    # Remote-access proxy (documented limit): small communities in the north / territories.
    g["remote_access"] = (
        ((g["lat"] >= 55) & (g["population"] < 10_000)) | g["province"].isin(["YT", "NT", "NU"])
    )
    out = g[["name", "province", "lat", "lon", "population", "seniors_share", "remote_access", "first_nation"]]
    out = out.sort_values("population", ascending=False).drop_duplicates(["name", "province"])
    path = SAMPLE / "communities.csv"
    out.to_csv(path, index=False)
    print(f"Communities: {len(out):,} rows -> {path}")
    return path


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    SAMPLE.mkdir(parents=True, exist_ok=True)
    get_nfdb()
    build_communities(get_geonames())
    print("Done. Next: python -m ml.build_dataset")


if __name__ == "__main__":
    main()
