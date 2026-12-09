"""Time Machine: /events and /replay/{event_id}?hour=N"""
from __future__ import annotations

import math
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Event, Fire, RiverReading, WeatherObs
from ..schemas import EventOut, FeedItem, ReplayOut
from .core import fire_item, river_item

router = APIRouter()


@router.get("/events", response_model=list[EventOut], tags=["replay"])
def list_events(db: Session = Depends(get_db)):
    return db.scalars(select(Event).order_by(Event.start)).all()


@router.get("/replay/{event_id}", response_model=ReplayOut, tags=["replay"])
def replay(event_id: int, hour: int = Query(0, ge=0, le=24 * 60), db: Session = Depends(get_db)):
    """What Sentinel knew `hour` hours after the event started - only data available at that moment."""
    ev = db.get(Event, event_id)
    if not ev:
        raise HTTPException(status_code=404, detail=f"Event {event_id} not found")
    total = math.ceil((ev.end - ev.start).total_seconds() / 3600)
    if hour > total:
        raise HTTPException(status_code=422, detail=f"hour must be between 0 and {total} for this event")
    as_of = ev.start + timedelta(hours=hour)
    items: list[FeedItem] = []
    timeline: list[dict] = []
    summary: dict = {}

    if ev.hazard == "fire":
        fires = db.scalars(select(Fire).where(Fire.event_id == ev.id)).all()
        visible = [f for f in fires if f.detected_at <= as_of]
        items = [fire_item(f) for f in visible]
        scored = [i for i in items if i.probability is not None]
        truth = [i for i in scored if i.details.get("final_size_ha") is not None]
        tp = sum(1 for i in truth if i.band == "high" and i.details["final_size_ha"] > 200)
        fn = sum(1 for i in truth if i.band != "high" and i.details["final_size_ha"] > 200)
        fp = sum(1 for i in truth if i.band == "high" and i.details["final_size_ha"] <= 200)
        summary = {"fires_visible": len(visible), "fires_total": len(fires), "escaped_caught": tp,
                   "escaped_missed": fn, "false_alarms": fp}
        by_day: dict[str, int] = {}
        for f in fires:
            k = f.detected_at.date().isoformat()
            by_day[k] = by_day.get(k, 0) + 1
        timeline = [{"date": k, "new_fires": v} for k, v in sorted(by_day.items())]
    elif ev.hazard == "flood":
        rows = db.scalars(select(RiverReading).where(RiverReading.event_id == ev.id).order_by(RiverReading.observed_at)).all()
        latest: dict[str, RiverReading] = {}
        for r in rows:
            if r.observed_at <= as_of:
                latest[r.station_id] = r
        items = [river_item(r) for r in latest.values()]
        timeline = [{"date": r.observed_at.isoformat(), "station_id": r.station_id, "level_m": r.level_m,
                     "flood_level_m": r.flood_level_m, "known": r.observed_at <= as_of} for r in rows]
        peak = max((r for r in rows if r.level_m is not None), key=lambda r: r.level_m, default=None)
        if peak:
            summary = {"peak_level_m": peak.level_m, "peak_at": peak.observed_at.isoformat(),
                       "flood_level_m": peak.flood_level_m}
    else:
        obs = db.scalars(select(WeatherObs).where(WeatherObs.location.like(f"event{ev.id}:%"))
                         .order_by(WeatherObs.observed_at)).all()
        timeline = [{"date": o.observed_at.isoformat(), "location": o.location.split(":", 1)[1], "wind": o.wind,
                     "precip": o.precip, "temp": o.temp, "known": o.observed_at <= as_of} for o in obs]
        latest_w: dict[str, WeatherObs] = {}
        for o in obs:
            if o.observed_at <= as_of:
                latest_w[o.location] = o
        items = [FeedItem(id=f"wx-{o.id}", hazard="weather", lat=o.lat, lon=o.lon, label=o.location.split(":", 1)[1],
                          observed_at=o.observed_at, band="high" if (o.wind or 0) >= 70 else ("uncertain" if (o.wind or 0) >= 50 else "low"),
                          details={"wind_gust_kmh": o.wind, "precip_mm": o.precip, "temp_c": o.temp})
                 for o in latest_w.values()]
        summary = {"max_gust_kmh": max((o.wind or 0 for o in obs), default=None)}
    return ReplayOut(event=EventOut.model_validate(ev), hour=hour, as_of=as_of, total_hours=total,
                     items=items, timeline=timeline, summary=summary)
