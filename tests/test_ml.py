"""ML logic: FWI equations, features without leakage, threshold rule, metrics."""
import numpy as np

from ml.features import FIRE_FEATURES, fire_row
from ml.fwi import FWIState, step
from ml.train_wildfire import metrics_at, pick_threshold


def test_fwi_matches_van_wagner_published_example():
    # Van Wagner & Pickett (1985) worked example: T=17, RH=42, wind=25, rain=0, April
    out = step(FWIState(), 17, 42, 25, 0, 4)
    assert round(out["ffmc"], 1) == 87.7
    assert round(out["dmc"], 1) == 8.5
    assert round(out["dc"], 1) == 19.0
    assert round(out["isi"], 1) == 10.9
    assert round(out["bui"], 1) == 8.5
    assert round(out["fwi"], 1) == 10.1


def test_features_have_no_leakage():
    banned = {"size_ha", "final_size_ha", "out_date", "escaped", "attk_date"}
    assert not banned & set(FIRE_FEATURES)
    row = fire_row({"lat": 50, "lon": -110, "date": "2023-07-01", "cause": "lightning", "temp": 25, "rh": 30,
                    "wind": 20, "ffmc": 90, "dmc": 40, "dc": 300, "isi": 10, "bui": 60, "fwi": 25})
    assert set(row) == set(FIRE_FEATURES)
    assert row["cause_lightning"] == 1 and row["cause_human"] == 0 and row["doy"] == 182


def test_threshold_keeps_recall_at_least_target():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.05).astype(int)
    scores = np.clip(y * 0.5 + rng.random(2000) * 0.6, 0, 1)
    thr = pick_threshold(y, scores, 0.80)
    m = metrics_at(y, scores, thr)
    assert m["recall"] >= 0.80
    # a stricter threshold would lose recall below the target
    assert metrics_at(y, scores, thr + 0.05)["recall"] < 0.80 or thr + 0.05 > scores.max()


def test_metrics_confusion_counts():
    m = metrics_at(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]), 0.5)
    assert m["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["recall"] == 0.5 and m["precision"] == 0.5
