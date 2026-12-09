"""API: health, validation errors, predictions, approval flow, replay."""
from datetime import datetime, timezone

from backend.app.models import Event, Plan, RiverReading

FIRE = {"lat": 54.2, "lon": -121.1, "date": "2025-07-15T14:00:00", "cause": "lightning", "temp": 31, "rh": 18,
        "wind": 28, "precip_3d": 0, "ffmc": 93, "dmc": 85, "dc": 520, "isi": 16, "bui": 120, "fwi": 38}


def test_health_reports_database_and_models(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["database"] == "ok" and body["models"]["wildfire"] is True


def test_predict_fire_rejects_bad_input_with_clear_message(client):
    r = client.post("/predict/fire", json={**FIRE, "lat": 12.0, "rh": 150})
    assert r.status_code == 422
    fields = {e["field"] for e in r.json()["errors"]}
    assert {"lat", "rh"} <= fields


def test_predict_fire_returns_probability_band_and_reasons(client):
    r = client.post("/predict/fire", json=FIRE)
    assert r.status_code == 200
    b = r.json()
    assert 0 <= b["probability"] <= 1
    assert b["band"] in {"high", "uncertain", "low"}
    assert len(b["top_reasons"]) == 3
    assert "safe" not in b["message"].lower().replace("not safe", "")


def test_predict_flood_refuses_station_already_flooded(client):
    r = client.post("/predict/flood", json={"station_id": "02KF005", "level_m": 60.0, "flood_level_m": 59.0,
                                            "change_3d_m": 0.2, "month": 5})
    assert r.status_code == 422


def test_plan_needs_human_approval_and_logs_decision(client, db):
    plan = Plan(hazard="fire", summary="Fire 7 near two communities", alert_text="Prepare to evacuate. Follow official orders.",
                communities=["Town A"], sources=[], status="pending")
    db.add(plan)
    db.commit()
    assert client.get("/plans", params={"status": "pending"}).json()[0]["status"] == "pending"
    r = client.post(f"/plans/{plan.id}/approve", json={"decision": "approved", "approved_by": "Duty Officer",
                                                       "edited_alert_text": "Edited: prepare to evacuate."})
    assert r.status_code == 200
    assert r.json()["status"] == "approved"
    assert r.json()["delivery"]["slack"].startswith("skipped")  # no webhook in tests: nothing sent
    again = client.post(f"/plans/{plan.id}/approve", json={"decision": "approved", "approved_by": "Someone"})
    assert again.status_code == 409


def test_replay_only_shows_data_known_at_that_hour(client, db):
    ev = Event(name="Test flood", hazard="flood", start=datetime(2019, 4, 15, tzinfo=timezone.utc),
               end=datetime(2019, 4, 20, tzinfo=timezone.utc), region="Ottawa", center_lat=45.4, center_lon=-75.8)
    db.add(ev)
    db.flush()
    for day, lvl in [(15, 58.0), (16, 58.5), (18, 59.5)]:
        db.add(RiverReading(station_id="02KF005", station_name="Ottawa R.", lat=45.37, lon=-75.8,
                            observed_at=datetime(2019, 4, day, tzinfo=timezone.utc), level_m=lvl, flood_level_m=59.0,
                            event_id=ev.id))
    db.commit()
    r = client.get(f"/replay/{ev.id}", params={"hour": 30})  # Apr 16 06:00
    assert r.status_code == 200
    body = r.json()
    assert body["items"][0]["details"]["level_m"] == 58.5
    assert client.get(f"/replay/{ev.id}", params={"hour": 9999}).status_code == 422
