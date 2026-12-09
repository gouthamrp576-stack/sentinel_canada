"""The Commander's tools. Every tool takes a `reason` argument: the agent must say WHY it
calls the tool, and that sentence is shown to the user next to the tool name.

Tools never write free-form SQL (query_history uses fixed, parameterised queries) and
never send alerts (draft_alert only saves a plan as `pending` for human approval).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ml.features import haversine_km

from ..models import Approval, Community, Event, Fire, Plan, Prediction, RiverReading, WeatherAlert
from ..services import predictor, rag

log = logging.getLogger(__name__)
REASON = Field(..., description="One sentence: why you are calling this tool. Shown to the user.")


@dataclass
class AgentContext:
    db: Session
    as_of: datetime | None = None  # set in Time Machine replay
    event_id: int | None = None
    trace: list[dict] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    plan_id: int | None = None

    @property
    def now(self) -> datetime:
        return self.as_of or datetime.now(timezone.utc)


def _dump(obj, limit: int = 3500) -> str:
    s = json.dumps(obj, default=str)
    return s if len(s) <= limit else s[:limit] + '..."(truncated)"'


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# ---------------- argument schemas ----------------
class AreaArgs(BaseModel):
    reason: str = REASON
    lat: float | None = Field(None, description="Latitude of the area of interest (omit for all of Canada)")
    lon: float | None = Field(None, description="Longitude of the area of interest")
    radius_km: float = Field(150, ge=1, le=2000)


class PointArgs(BaseModel):
    reason: str = REASON
    lat: float = Field(..., ge=41, le=84)
    lon: float = Field(..., ge=-141.5, le=-52)


class FireGrowthArgs(BaseModel):
    reason: str = REASON
    fire_ids: list[int] | None = Field(None, description="Fire ids from get_live_hotspots; omit to rank all current fires")
    top_n: int = Field(5, ge=1, le=20)


class StationArgs(BaseModel):
    reason: str = REASON
    station_id: str | None = Field(None, description="Water Survey station id, e.g. 02KF005 (Ottawa River)")
    lat: float | None = None
    lon: float | None = None


class CommunityArgs(BaseModel):
    reason: str = REASON
    lat: float = Field(..., ge=41, le=84)
    lon: float = Field(..., ge=-141.5, le=-52)
    radius_km: float = Field(30, ge=1, le=300)


class GuideArgs(BaseModel):
    reason: str = REASON
    query: str = Field(..., min_length=3, description="What procedure or guidance to look up")


class HistoryArgs(BaseModel):
    reason: str = REASON
    kind: str = Field(..., description="One of: recent_plans, past_predictions, river_history, event_fires, events")
    station_id: str | None = None
    days: int = Field(14, ge=1, le=365)


class DraftAlertArgs(BaseModel):
    reason: str = REASON
    hazard: str = Field(..., description="fire, flood or weather")
    summary: str = Field(..., min_length=10, description="One-paragraph situation summary for the approver")
    alert_text: str = Field(..., min_length=20, description="The public alert text, plain language, max ~120 words")
    communities: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list, description="Source documents/pages and tools behind the alert")


# ---------------- implementations ----------------
def build_tools(ctx: AgentContext) -> list[StructuredTool]:
    db = ctx.db

    def record(tool: str, reason: str, args: dict, result, summary: str) -> str:
        ctx.trace.append({"tool": tool, "why": reason, "args": args, "result_summary": summary})
        return _dump(result)

    def current_fires(lat=None, lon=None, radius_km=150.0) -> list[Fire]:
        q = select(Fire)
        if ctx.event_id:
            q = q.where(Fire.event_id == ctx.event_id, Fire.detected_at <= ctx.now)
        else:
            q = q.where(Fire.detected_at >= ctx.now - timedelta(days=3), Fire.event_id.is_(None))
        fires = db.scalars(q.order_by(desc(Fire.detected_at)).limit(2000)).all()
        if lat is not None and lon is not None:
            fires = [f for f in fires if haversine_km(lat, lon, f.lat, f.lon) <= radius_km]
        return fires

    # 1
    def get_live_hotspots(reason: str, lat=None, lon=None, radius_km=150.0) -> str:
        fires = current_fires(lat, lon, radius_km)
        items = [{"fire_id": f.id, "lat": round(f.lat, 3), "lon": round(f.lon, 3), "detected_at": f.detected_at,
                  "cause": f.cause, "frp_mw": f.frp, "province": f.province} for f in fires[:50]]
        mode = "replay as of " + ctx.now.isoformat() if ctx.event_id else "live, last 3 days"
        return record("get_live_hotspots", reason, {"lat": lat, "lon": lon, "radius_km": radius_km},
                      {"mode": mode, "count": len(fires), "fires": items}, f"{len(fires)} fires ({mode})")

    # 2
    def get_fire_weather(reason: str, lat: float, lon: float) -> str:
        from ml import weather

        try:
            if ctx.event_id:
                day = ctx.now.date()
                tbl = weather.historical_fwi(lat, lon, weather.spinup_start(day), day + timedelta(days=2))
            else:
                tbl = weather.live_fwi(lat, lon, past_days=60, forecast_days=3)
            today = ctx.now.date()
            rows = tbl[(tbl["date"] >= today) & (tbl["date"] <= today + timedelta(days=2))]
            days = [{"date": r.date, "temp_c": round(r.temp, 1), "rh_pct": round(r.rh), "wind_kmh": round(r.wind),
                     "rain_mm": round(r.rain, 1), "fwi": round(r.fwi, 1), "isi": round(r.isi, 1), "bui": round(r.bui, 1)}
                    for r in rows.itertuples()]
            res = {"location": [lat, lon], "days": days, "source": "Open-Meteo weather, FWI computed with CFFDRS equations"}
            summ = f"FWI today {days[0]['fwi']}" if days else "no weather rows"
        except Exception as e:  # network failure must not crash the agent
            res, summ = {"error": f"weather unavailable: {e.__class__.__name__}"}, "weather unavailable"
        ctx.sources.append({"document": "Open-Meteo forecast / archive (FWI computed in-house)", "page": None,
                            "url": "https://open-meteo.com"})
        return record("get_fire_weather", reason, {"lat": lat, "lon": lon}, res, summ)

    # 3
    def predict_fire_growth(reason: str, fire_ids=None, top_n: int = 5) -> str:
        fires = current_fires()
        if fire_ids:
            fires = [f for f in fires if f.id in set(fire_ids)]
        ranked, skipped = [], 0
        for f in fires[:200]:
            if not f.features:
                skipped += 1
                continue
            try:
                p = predictor.predict_fire({**f.features, "lat": f.lat, "lon": f.lon,
                                            "date": f.detected_at, "cause": f.cause or "unknown"})
            except predictor.ModelNotReady as e:
                return record("predict_fire_growth", reason, {"fire_ids": fire_ids}, {"error": str(e)}, "model not trained")
            db.add(Prediction(hazard="fire", target_id=str(f.id), probability=p["probability"], band=p["band"],
                              top_reasons=p["top_reasons"], model_version=p["model_version"]))
            ranked.append({"fire_id": f.id, "lat": round(f.lat, 3), "lon": round(f.lon, 3),
                           "probability": p["probability"], "band": p["band"],
                           "top_reasons": [r["text"] for r in p["top_reasons"]]})
        db.commit()
        ranked.sort(key=lambda d: -d["probability"])
        res = {"ranked": ranked[:top_n], "n_scored": len(ranked), "n_without_features": skipped,
               "note": "Probability that the fire grows past 200 ha. 'low' never means safe."}
        top = f"top fire #{ranked[0]['fire_id']} at {ranked[0]['probability']:.0%}" if ranked else "no fires to score"
        ctx.sources.append({"document": "Sentinel wildfire escape model (XGBoost, SHAP reasons)", "page": None, "url": None})
        return record("predict_fire_growth", reason, {"fire_ids": fire_ids, "top_n": top_n}, res, f"{len(ranked)} scored; {top}")

    # 4
    def get_river_levels(reason: str, station_id=None, lat=None, lon=None) -> str:
        q = select(RiverReading)
        if ctx.event_id:
            q = q.where(RiverReading.event_id == ctx.event_id, RiverReading.observed_at <= ctx.now)
        if station_id:
            q = q.where(RiverReading.station_id == station_id)
        rows = db.scalars(q.order_by(desc(RiverReading.observed_at)).limit(3000)).all()
        latest: dict[str, RiverReading] = {}
        for r in rows:
            latest.setdefault(r.station_id, r)
        items = [{"station_id": r.station_id, "name": r.station_name, "level_m": r.level_m, "flood_level_m": r.flood_level_m,
                  "observed_at": r.observed_at, "lat": r.lat, "lon": r.lon} for r in latest.values()]
        if lat is not None and lon is not None:
            items = [i for i in items if i["lat"] and haversine_km(lat, lon, i["lat"], i["lon"]) <= 200]
        ctx.sources.append({"document": "Water Survey of Canada real-time hydrometric data (ECCC)", "page": None,
                            "url": "https://wateroffice.ec.gc.ca"})
        return record("get_river_levels", reason, {"station_id": station_id}, {"stations": items}, f"{len(items)} stations")

    # 5
    def predict_flood(reason: str, station_id=None, lat=None, lon=None) -> str:
        if not station_id:
            return record("predict_flood", reason, {}, {"error": "station_id is required"}, "missing station_id")
        q = select(RiverReading).where(RiverReading.station_id == station_id)
        if ctx.event_id:
            q = q.where(RiverReading.event_id == ctx.event_id, RiverReading.observed_at <= ctx.now)
        rows = db.scalars(q.order_by(desc(RiverReading.observed_at)).limit(400)).all()
        if not rows or rows[0].level_m is None:
            return record("predict_flood", reason, {"station_id": station_id}, {"error": "no readings for station"}, "no readings")
        now_r = rows[0]
        past = [r for r in rows if r.observed_at <= now_r.observed_at - timedelta(days=3) and r.level_m is not None]
        change = now_r.level_m - past[0].level_m if past else 0.0
        precip = 0.0
        try:
            from ml.weather import FORECAST_URL, _get

            js = _get(FORECAST_URL, {"latitude": now_r.lat, "longitude": now_r.lon, "daily": "precipitation_sum",
                                     "forecast_days": 3, "timezone": "auto"})
            precip = float(sum(js["daily"]["precipitation_sum"][1:3]))
        except Exception:
            pass
        try:
            p = predictor.predict_flood({"station_id": station_id, "level_m": now_r.level_m,
                                         "flood_level_m": now_r.flood_level_m or now_r.level_m * 1.1,
                                         "change_3d_m": change, "precip_forecast_48h": precip,
                                         "snowmelt_forecast_48h": 0.0, "month": now_r.observed_at.month})
        except predictor.ModelNotReady as e:
            return record("predict_flood", reason, {"station_id": station_id}, {"error": str(e)}, "model not trained")
        db.add(Prediction(hazard="flood", target_id=station_id, probability=p["probability"], band=p["band"],
                          top_reasons=p["top_reasons"], model_version=p["model_version"]))
        db.commit()
        res = {"station_id": station_id, "name": now_r.station_name, "level_m": now_r.level_m,
               "flood_level_m": now_r.flood_level_m, "change_3d_m": round(change, 3), "probability": p["probability"],
               "band": p["band"], "top_reasons": [r["text"] for r in p["top_reasons"]]}
        return record("predict_flood", reason, {"station_id": station_id}, res, f"{p['probability']:.0%} ({p['band']})")

    # 6
    def get_weather_alerts(reason: str, lat=None, lon=None, radius_km=300.0) -> str:
        q = select(WeatherAlert)
        if ctx.event_id:
            ev = db.get(Event, ctx.event_id)
            q = q.where(WeatherAlert.issued_at.between(ev.start - timedelta(days=1), ctx.now))
        else:
            q = q.where(WeatherAlert.issued_at >= ctx.now - timedelta(days=2))
        alerts = db.scalars(q.order_by(desc(WeatherAlert.issued_at)).limit(200)).all()
        if lat is not None and lon is not None:
            alerts = [a for a in alerts if a.lat is None or haversine_km(lat, lon, a.lat, a.lon) <= radius_km]
        items = [{"region": a.region, "headline": a.headline, "severity": a.severity, "issued_at": a.issued_at} for a in alerts[:20]]
        ctx.sources.append({"document": "Environment and Climate Change Canada weather alerts", "page": None,
                            "url": "https://weather.gc.ca/warnings/index_e.html"})
        return record("get_weather_alerts", reason, {"lat": lat, "lon": lon}, {"alerts": items}, f"{len(items)} active alerts")

    # 7
    def communities_at_risk(reason: str, lat: float, lon: float, radius_km: float = 30) -> str:
        box = radius_km / 111.0 + 0.5
        cands = db.scalars(select(Community).where(Community.lat.between(lat - box, lat + box),
                                                   Community.lon.between(lon - box * 2, lon + box * 2))).all()
        out = []
        for c in cands:
            d = haversine_km(lat, lon, c.lat, c.lon)
            if d <= radius_km:
                # Slower-to-evacuate communities rank higher (seniors, remote access, First Nations)
                vuln = 1 + 2 * c.seniors_share + (1.5 if c.remote_access else 0) + (1.0 if c.first_nation else 0)
                priority = round(vuln * (1 - d / (radius_km * 1.5)), 3)
                out.append({"name": c.name, "province": c.province, "distance_km": round(d, 1), "population": c.population,
                            "seniors_share": c.seniors_share, "remote_access": c.remote_access,
                            "first_nation": c.first_nation, "priority_score": priority})
        out.sort(key=lambda d: -d["priority_score"])
        ctx.sources.append({"document": "Community risk layer (GeoNames places + StatCan 2021 census 65+ share)", "page": None,
                            "url": "https://www150.statcan.gc.ca/n1/daily-quotidien/220427/mc-a004-eng.htm"})
        return record("communities_at_risk", reason, {"lat": lat, "lon": lon, "radius_km": radius_km},
                      {"communities": out[:15], "count": len(out)}, f"{len(out)} communities within {radius_km:.0f} km")

    # 8
    def search_guides(reason: str, query: str) -> str:
        try:
            hits = rag.search(db, query)
        except Exception as e:
            log.exception("search_guides failed")
            db.rollback()
            return record("search_guides", reason, {"query": query}, {"error": f"RAG unavailable: {e}"},
                          f"RAG error: {e.__class__.__name__}")
        if not hits:
            return record("search_guides", reason, {"query": query}, {"result": rag.NO_MATCH}, "no match")
        for h in hits:
            ctx.sources.append({"document": h["document"], "page": h["page"], "url": h["url"], "snippet": h["text"][:240]})
        return record("search_guides", reason, {"query": query},
                      {"chunks": [{"document": h["document"], "page": h["page"], "similarity": h["similarity"],
                                   "text": h["text"][:900]} for h in hits]},
                      f"{len(hits)} passages (best {hits[0]['similarity']})")

    # 9
    def query_history(reason: str, kind: str, station_id=None, days: int = 14) -> str:
        since = ctx.now - timedelta(days=days)
        if kind == "recent_plans":
            rows = db.scalars(select(Plan).order_by(desc(Plan.created_at)).limit(20)).all()
            data = [{"id": p.id, "hazard": p.hazard, "status": p.status, "created_at": p.created_at,
                     "summary": p.summary[:200]} for p in rows]
            data_appr = [{"plan_id": a.plan_id, "decision": a.decision, "by": a.approved_by, "at": a.decided_at}
                         for a in db.scalars(select(Approval).order_by(desc(Approval.decided_at)).limit(20))]
            result = {"plans": data, "approvals": data_appr}
        elif kind == "past_predictions":
            rows = db.scalars(select(Prediction).where(Prediction.created_at >= since)
                              .order_by(desc(Prediction.created_at)).limit(50)).all()
            result = {"predictions": [{"hazard": p.hazard, "target": p.target_id, "probability": p.probability,
                                       "band": p.band, "at": p.created_at} for p in rows]}
        elif kind == "river_history" and station_id:
            rows = db.scalars(select(RiverReading).where(RiverReading.station_id == station_id,
                                                         RiverReading.observed_at >= since)
                              .order_by(RiverReading.observed_at)).all()
            result = {"station_id": station_id, "readings": [{"at": r.observed_at, "level_m": r.level_m} for r in rows[-60:]]}
        elif kind == "events":
            result = {"events": [{"id": e.id, "name": e.name, "hazard": e.hazard, "start": e.start, "outcome": e.outcome}
                                 for e in db.scalars(select(Event))]}
        elif kind == "event_fires" and ctx.event_id:
            ev = db.get(Event, ctx.event_id)
            result = {"event": ev.name, "outcome": ev.outcome,
                      "fires": len(db.scalars(select(Fire).where(Fire.event_id == ev.id)).all())}
        else:
            result = {"error": "unknown kind or missing station_id. Use recent_plans, past_predictions, river_history, events, event_fires"}
        ctx.sources.append({"document": "Sentinel database (fixed queries)", "page": None, "url": None})
        return record("query_history", reason, {"kind": kind, "station_id": station_id, "days": days}, result, kind)

    # 10
    def draft_alert(reason: str, hazard: str, summary: str, alert_text: str, communities=None, sources=None) -> str:
        plan = Plan(hazard=hazard, summary=summary, alert_text=alert_text, communities=communities or [],
                    sources=sources or [], status="pending")
        db.add(plan)
        db.commit()
        ctx.plan_id = plan.id
        return record("draft_alert", reason, {"hazard": hazard, "communities": communities},
                      {"plan_id": plan.id, "status": "pending approval - NOT sent. A human must approve it on the Action Plans screen."},
                      f"plan #{plan.id} saved as pending")

    specs = [
        (get_live_hotspots, AreaArgs, "Current (or replayed) fire detections, optionally near a point."),
        (get_fire_weather, PointArgs, "Fire Weather Index and 3-day weather forecast for a location."),
        (predict_fire_growth, FireGrowthArgs, "Runs the wildfire model: probability each fire grows past 200 ha, ranked, with top SHAP reasons."),
        (get_river_levels, StationArgs, "Latest river level per Water Survey station, with its flood level."),
        (predict_flood, StationArgs, "48-hour flood risk for one river station (needs station_id)."),
        (get_weather_alerts, AreaArgs, "Active Environment Canada weather warnings near a point."),
        (communities_at_risk, CommunityArgs, "Communities within a radius with population and vulnerability flags, ranked by who needs warning first."),
        (search_guides, GuideArgs, "Searches official emergency and evacuation guides (RAG). Returns passages with document and page, or 'No matching guidance'."),
        (query_history, HistoryArgs, "Past plans, approvals, predictions, river history and Time Machine events from our database."),
        (draft_alert, DraftAlertArgs, "Saves a drafted public alert as a PENDING plan for human approval. Never sends anything."),
    ]
    return [StructuredTool.from_function(func=f, name=f.__name__, description=d, args_schema=s) for f, s, d in specs]


TOOL_NAMES = [
    "get_live_hotspots", "get_fire_weather", "predict_fire_growth", "get_river_levels", "predict_flood",
    "get_weather_alerts", "communities_at_risk", "search_guides", "query_history", "draft_alert",
]
