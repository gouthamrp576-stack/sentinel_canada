"""/health, /feeds/live, /predict/fire, /predict/flood, /insights"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, select, text
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Fire, Prediction, RiverReading, WeatherAlert
from ..schemas import FeedItem, FeedOut, FireInput, FloodInput, PredictionOut
from ..services import predictor

router = APIRouter()
log = logging.getLogger(__name__)


@router.get("/health", tags=["system"])
def health(db: Session = Depends(get_db)):
    """App + database status, and which models are loaded."""
    try:
        db.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception as e:  # noqa: BLE001
        log.error("Health check DB error: %s", e)
        db_status = "down"
    models_dir = get_settings().models_dir
    return {
        "status": "ok" if db_status == "ok" else "degraded",
        "database": db_status,
        "models": {
            "wildfire": (models_dir / "wildfire_model.joblib").exists(),
            "flood": (models_dir / "flood_model.joblib").exists(),
        },
        "time": datetime.now(timezone.utc),
    }


def fire_item(f: Fire, with_prediction: bool = True) -> FeedItem:
    prob = band = None
    reasons: list = []
    if with_prediction and f.features:
        try:
            p = predictor.predict_fire({**f.features, "lat": f.lat, "lon": f.lon, "date": f.detected_at,
                                        "cause": f.cause or "unknown"})
            prob, band, reasons = p["probability"], p["band"], [r["text"] for r in p["top_reasons"]]
        except predictor.ModelNotReady:
            pass
    return FeedItem(
        id=f"fire-{f.id}", hazard="fire", lat=f.lat, lon=f.lon,
        label=f"Fire #{f.id} ({f.cause or 'unknown'} cause)", observed_at=f.detected_at,
        probability=prob, band=band,
        details={"fire_id": f.id, "frp_mw": f.frp, "source": f.source, "reasons": reasons,
                 "final_size_ha": f.final_size_ha, "fwi": (f.features or {}).get("fwi")},
    )


def river_item(r: RiverReading) -> FeedItem:
    ratio = (r.level_m / r.flood_level_m) if (r.level_m and r.flood_level_m) else None
    return FeedItem(
        id=f"river-{r.station_id}", hazard="flood", lat=r.lat or 0, lon=r.lon or 0,
        label=r.station_name or r.station_id, observed_at=r.observed_at,
        details={"station_id": r.station_id, "level_m": r.level_m, "flood_level_m": r.flood_level_m,
                 "flow": r.flow, "level_ratio": round(ratio, 3) if ratio else None},
    )


@router.get("/feeds/live", response_model=FeedOut, tags=["feeds"])
def live_feed(hazard: str = Query("fire", pattern="^(fire|flood|weather)$"), db: Session = Depends(get_db)):
    """Latest live readings for the map, coloured by predicted risk."""
    now = datetime.now(timezone.utc)
    if hazard == "fire":
        fires = db.scalars(select(Fire).where(Fire.event_id.is_(None), Fire.detected_at >= now - timedelta(days=3))
                           .order_by(desc(Fire.detected_at)).limit(500)).all()
        items = [fire_item(f) for f in fires]
    elif hazard == "flood":
        rows = db.scalars(select(RiverReading).where(RiverReading.event_id.is_(None))
                          .order_by(desc(RiverReading.observed_at)).limit(2000)).all()
        latest: dict[str, RiverReading] = {}
        for r in rows:
            latest.setdefault(r.station_id, r)
        items = [river_item(r) for r in latest.values()]
        for it in items:  # attach the latest flood prediction if one exists
            p = db.scalars(select(Prediction).where(Prediction.hazard == "flood", Prediction.target_id == it.details["station_id"])
                           .order_by(desc(Prediction.created_at)).limit(1)).first()
            if p:
                it.probability, it.band = p.probability, p.band
    else:
        alerts = db.scalars(select(WeatherAlert).where(WeatherAlert.issued_at >= now - timedelta(days=2))
                            .order_by(desc(WeatherAlert.issued_at)).limit(300)).all()
        items = [FeedItem(id=f"alert-{a.id}", hazard="weather", lat=a.lat or 0, lon=a.lon or 0, label=a.headline,
                          observed_at=a.issued_at, band="high" if (a.severity or "").lower() == "warning" else "uncertain",
                          details={"region": a.region, "severity": a.severity})
                 for a in alerts if a.lat is not None]
    return FeedOut(hazard=hazard, as_of=now, mode="live", count=len(items), items=items)


@router.post("/predict/fire", response_model=PredictionOut, tags=["predict"])
def predict_fire(body: FireInput, db: Session = Depends(get_db)):
    """Escape probability (> 200 ha) and top 3 reasons for one fire."""
    try:
        out = predictor.predict_fire(body.model_dump())
    except predictor.ModelNotReady as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    db.add(Prediction(hazard="fire", target_id=body.target_id or "manual", probability=out["probability"],
                      band=out["band"], top_reasons=out["top_reasons"], model_version=out["model_version"]))
    db.commit()
    return out


@router.post("/predict/flood", response_model=PredictionOut, tags=["predict"])
def predict_flood(body: FloodInput, db: Session = Depends(get_db)):
    """48 h flood risk for one river station."""
    if body.level_m >= body.flood_level_m:
        raise HTTPException(status_code=422, detail="Station is already at or above its flood level - this is a current flood, not a forecast.")
    try:
        out = predictor.predict_flood(body.model_dump())
    except predictor.ModelNotReady as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    db.add(Prediction(hazard="flood", target_id=body.station_id, probability=out["probability"], band=out["band"],
                      top_reasons=out["top_reasons"], model_version=out["model_version"]))
    db.commit()
    return out


@router.get("/insights", tags=["models"])
def insights():
    """Evaluation, threshold, SHAP and agent test results for the Model Insights screen."""
    d = get_settings().models_dir
    out = {}
    for key, name in [("wildfire", "wildfire_metrics.json"), ("flood", "flood_metrics.json"), ("agent", "agent_eval.json")]:
        p = d / name
        out[key] = json.loads(p.read_text()) if p.exists() else None
    if not any(out.values()):
        raise HTTPException(status_code=404, detail="No evaluation results yet. Run python -m ml.train_wildfire first.")
    return out
