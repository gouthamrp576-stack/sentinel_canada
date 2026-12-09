"""/agent/ask, /plans, /plans/{id}/approve"""
from __future__ import annotations

import logging
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Approval, Event, Plan
from ..schemas import ApproveInput, ApproveOut, AskInput, AskOut, PlanOut
from ..services import alerts

router = APIRouter()
log = logging.getLogger(__name__)


@router.post("/agent/ask", response_model=AskOut, tags=["agent"])
def agent_ask(body: AskInput, db: Session = Depends(get_db)):
    """Ask the Commander. Returns the answer, every tool it used and why, sources and confidence."""
    from ..agent import commander

    as_of = None
    if body.replay_event_id is not None:
        ev = db.get(Event, body.replay_event_id)
        if not ev:
            raise HTTPException(status_code=404, detail=f"Event {body.replay_event_id} not found")
        as_of = ev.start + timedelta(hours=body.replay_hour or 0)
    try:
        return commander.ask(db, body.question, as_of=as_of, event_id=body.replay_event_id)
    except RuntimeError as e:  # missing API key etc.
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        log.exception("Agent failed")
        msg = getattr(e, "message", None) or str(e)
        raise HTTPException(status_code=502, detail=f"The AI agent failed: {e.__class__.__name__}: {msg[:400]}") from e


@router.get("/plans", response_model=list[PlanOut], tags=["plans"])
def list_plans(status: str | None = Query(None, pattern="^(pending|approved|rejected)$"), db: Session = Depends(get_db)):
    """Plans by status (pending ones wait for a human)."""
    q = select(Plan).order_by(desc(Plan.created_at))
    if status:
        q = q.where(Plan.status == status)
    return db.scalars(q.limit(200)).all()


@router.post("/plans/{plan_id}/approve", response_model=ApproveOut, tags=["plans"])
def approve_plan(plan_id: int, body: ApproveInput, db: Session = Depends(get_db)):
    """Human approval step. Approve -> alert goes to Slack + email. Every decision is logged."""
    plan = db.get(Plan, plan_id)
    if not plan:
        raise HTTPException(status_code=404, detail=f"Plan {plan_id} not found")
    if plan.status != "pending":
        raise HTTPException(status_code=409, detail=f"Plan {plan_id} is already {plan.status}")
    if body.edited_alert_text:
        plan.alert_text = body.edited_alert_text
    delivery: dict = {}
    if body.decision == "approved":
        title = f"Sentinel Canada - {plan.hazard} alert" + (f": {', '.join(plan.communities[:3])}" if plan.communities else "")
        text = f"{plan.alert_text}\n\n*Approved by:* {body.approved_by}"
        delivery = alerts.deliver(text, title)
    plan.status = body.decision
    db.add(Approval(plan_id=plan.id, approved_by=body.approved_by, decision=body.decision, note=body.note, delivery=delivery))
    db.commit()
    log.info("Plan %s %s by %s, delivery=%s", plan.id, body.decision, body.approved_by, delivery)
    return ApproveOut(plan_id=plan.id, status=plan.status, delivery=delivery)
