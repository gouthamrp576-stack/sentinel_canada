"""Loads the trained models and turns inputs into a probability, a risk band and reasons.

Reasons come from TreeSHAP values computed by XGBoost itself (pred_contribs=True),
which are the same numbers the `shap` library gives for tree models.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.features import FEATURE_LABELS, FIRE_FEATURES, FLOOD_FEATURES, fire_row, flood_row, reason_text

from ..config import get_settings

log = logging.getLogger(__name__)


class ModelNotReady(RuntimeError):
    pass


def _band(p: float, threshold: float, uncertain_from: float) -> str:
    if p >= threshold:
        return "high"
    if p >= uncertain_from:
        return "uncertain"
    return "low"  # never called "safe" in the UI


def _message(hazard: str, p: float, band: str) -> str:
    pct = round(p * 100)
    if hazard == "fire":
        base = f"{pct}% chance this fire grows past 200 ha"
    else:
        base = f"{pct}% chance this station crosses its flood level within 48 h"
    return {
        "high": f"{base}. HIGH risk - act first.",
        "uncertain": f"{base}. UNCERTAIN - monitor closely, the model is not sure.",
        "low": f"{base}. Lower risk, NOT safe - keep monitoring and follow official orders.",
    }[band]


@lru_cache
def load_bundle(name: str) -> dict:
    path: Path = get_settings().models_dir / name
    if not path.exists():
        raise ModelNotReady(
            f"Model file {path.name} not found. Train it first: python -m ml.train_wildfire "
            "(or python -m ml.train_flood)."
        )
    bundle = joblib.load(path)
    log.info("Loaded model %s version %s", name, bundle.get("version"))
    return bundle


def _shap_reasons(model, X: pd.DataFrame, top_k: int = 3) -> list[dict]:
    booster = model.get_booster()
    import xgboost as xgb

    contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]  # last col = bias
    order = np.argsort(-np.abs(contribs))[:top_k]
    reasons = []
    for i in order:
        feat = X.columns[i]
        val = X.iloc[0, i]
        val = float(val) if not pd.isna(val) else None
        reasons.append(
            {
                "feature": FEATURE_LABELS.get(feat, feat),
                "value": val,
                "impact": round(float(contribs[i]), 4),
                "text": reason_text(feat, val if val is not None else float("nan"), float(contribs[i])),
            }
        )
    return reasons


def predict_fire(inputs: dict) -> dict:
    b = load_bundle("wildfire_model.joblib")
    X = pd.DataFrame([fire_row(inputs)])[FIRE_FEATURES]
    p = float(b["model"].predict_proba(X)[0, 1])
    band = _band(p, b["threshold"], b["uncertain_from"])
    return {
        "hazard": "fire",
        "target_id": inputs.get("target_id"),
        "probability": round(p, 4),
        "band": band,
        "threshold": b["threshold"],
        "message": _message("fire", p, band),
        "top_reasons": _shap_reasons(b["model"], X),
        "model_version": b["version"],
    }


def predict_flood(inputs: dict) -> dict:
    b = load_bundle("flood_model.joblib")
    X = pd.DataFrame([flood_row(inputs)])[FLOOD_FEATURES]
    p = float(b["model"].predict_proba(X)[0, 1])
    band = _band(p, b["threshold"], b["uncertain_from"])
    return {
        "hazard": "flood",
        "target_id": inputs.get("station_id"),
        "probability": round(p, 4),
        "band": band,
        "threshold": b["threshold"],
        "message": _message("flood", p, band),
        "top_reasons": _shap_reasons(b["model"], X),
        "model_version": b["version"],
    }
