"""Request / response models. Pydantic validates every input and returns clear 422 errors."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Hazard = Literal["fire", "flood", "weather"]


# ---------- predictions ----------
class FireInput(BaseModel):
    """Everything known about a fire on the day it starts (no leakage)."""

    lat: float = Field(..., ge=41.0, le=84.0, description="Latitude inside Canada")
    lon: float = Field(..., ge=-141.5, le=-52.0, description="Longitude inside Canada")
    date: datetime = Field(..., description="Detection date/time")
    cause: Literal["lightning", "human", "unknown"] = "unknown"
    temp: float = Field(..., ge=-50, le=50, description="Noon temperature, deg C")
    rh: float = Field(..., ge=0, le=100, description="Noon relative humidity, %")
    wind: float = Field(..., ge=0, le=150, description="Noon wind speed, km/h")
    precip_3d: float = Field(0.0, ge=0, le=500, description="Rain over the past 3 days, mm")
    ffmc: float = Field(..., ge=0, le=101)
    dmc: float = Field(..., ge=0, le=500)
    dc: float = Field(..., ge=0, le=1500)
    isi: float = Field(..., ge=0, le=150)
    bui: float = Field(..., ge=0, le=500)
    fwi: float = Field(..., ge=0, le=200)
    dist_community_km: float | None = Field(None, ge=0, le=3000)
    target_id: str | None = Field(None, max_length=40, description="Fire id to log the prediction against")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "lat": 54.2, "lon": -121.1, "date": "2025-07-15T14:00:00",
                "cause": "lightning", "temp": 31, "rh": 18, "wind": 28, "precip_3d": 0,
                "ffmc": 93, "dmc": 85, "dc": 520, "isi": 16, "bui": 120, "fwi": 38,
            }
        }
    )


class FloodInput(BaseModel):
    station_id: str = Field(..., min_length=3, max_length=20, pattern=r"^[0-9A-Z]+$")
    level_m: float = Field(..., ge=-10, le=500)
    flood_level_m: float = Field(..., ge=-10, le=500)
    change_3d_m: float = Field(..., ge=-50, le=50)
    precip_forecast_48h: float = Field(0.0, ge=0, le=500)
    snowmelt_forecast_48h: float = Field(0.0, ge=0, le=500)
    month: int = Field(..., ge=1, le=12)


class Reason(BaseModel):
    feature: str
    value: float | str | None
    impact: float
    text: str


class PredictionOut(BaseModel):
    hazard: Hazard
    target_id: str | None
    probability: float
    band: Literal["high", "uncertain", "low"]
    threshold: float
    message: str
    top_reasons: list[Reason]
    model_version: str


# ---------- agent ----------
class AskInput(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    replay_event_id: int | None = Field(None, description="Answer as of a Time Machine event")
    replay_hour: int | None = Field(None, ge=0, le=720)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()


class ToolCall(BaseModel):
    tool: str
    why: str
    args: dict
    result_summary: str


class Source(BaseModel):
    document: str
    page: int | None = None
    url: str | None = None
    snippet: str | None = None


class AskOut(BaseModel):
    answer: str
    tools_used: list[ToolCall]
    sources: list[Source]
    confidence: Literal["high", "medium", "low"]
    plan_id: int | None = None
    prompt_version: str
    latency_ms: int


# ---------- plans ----------
class PlanOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    hazard: str
    summary: str
    alert_text: str
    communities: list
    sources: list
    status: str
    created_at: datetime


class ApproveInput(BaseModel):
    decision: Literal["approved", "rejected"]
    approved_by: str = Field(..., min_length=2, max_length=80)
    edited_alert_text: str | None = Field(None, max_length=4000)
    note: str | None = Field(None, max_length=1000)


class ApproveOut(BaseModel):
    plan_id: int
    status: str
    delivery: dict


# ---------- feeds / replay ----------
class FeedItem(BaseModel):
    id: str
    hazard: Hazard
    lat: float
    lon: float
    label: str
    observed_at: datetime | None
    probability: float | None = None
    band: str | None = None
    details: dict = {}


class FeedOut(BaseModel):
    hazard: Hazard
    as_of: datetime
    mode: Literal["live", "replay"]
    count: int
    items: list[FeedItem]


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    hazard: str
    start: datetime
    end: datetime
    region: str
    center_lat: float
    center_lon: float
    outcome: str | None


class ReplayOut(BaseModel):
    event: EventOut
    hour: int
    as_of: datetime
    total_hours: int
    items: list[FeedItem]
    timeline: list[dict] = []
    summary: dict = {}
