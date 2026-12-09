"""Database schema (SQLAlchemy 2). One class = one table. See docs/schema.md."""
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import TypeDecorator

from .db import Base

EMBED_DIM = 1024  # voyage-4 default output size


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Embedding(TypeDecorator):
    """pgvector `vector(1024)` on PostgreSQL; plain JSON list on SQLite (tests)."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            from pgvector.sqlalchemy import Vector

            return dialect.type_descriptor(Vector(EMBED_DIM))
        return dialect.type_descriptor(JSON())


class Fire(Base):
    """A fire detection (satellite hotspot or reported fire)."""

    __tablename__ = "fires"
    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(String(40))  # FIRMS_VIIRS, CWFIS, REPLAY
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    cause: Mapped[str | None] = mapped_column(String(20))  # lightning / human / unknown
    frp: Mapped[float | None] = mapped_column(Float)  # fire radiative power (MW)
    province: Mapped[str | None] = mapped_column(String(4))
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id"), index=True)
    # Day-1 model inputs (weather + FWI codes + distance), filled by the collector / replay loader
    features: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Ground truth for Time Machine events only (final size from NFDB) - never a model input
    final_size_ha: Mapped[float | None] = mapped_column(Float, nullable=True)


class RiverReading(Base):
    __tablename__ = "river_readings"
    id: Mapped[int] = mapped_column(primary_key=True)
    station_id: Mapped[str] = mapped_column(String(20), index=True)
    station_name: Mapped[str | None] = mapped_column(String(120))
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    level_m: Mapped[float | None] = mapped_column(Float)
    flow: Mapped[float | None] = mapped_column(Float)
    flood_level_m: Mapped[float | None] = mapped_column(Float)
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id"), index=True)


class WeatherObs(Base):
    __tablename__ = "weather_obs"
    id: Mapped[int] = mapped_column(primary_key=True)
    location: Mapped[str] = mapped_column(String(80), index=True)
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    temp: Mapped[float | None] = mapped_column(Float)
    humidity: Mapped[float | None] = mapped_column(Float)
    wind: Mapped[float | None] = mapped_column(Float)
    precip: Mapped[float | None] = mapped_column(Float)
    fwi: Mapped[float | None] = mapped_column(Float)
    is_forecast: Mapped[bool] = mapped_column(Boolean, default=False)


class WeatherAlert(Base):
    __tablename__ = "weather_alerts"
    id: Mapped[int] = mapped_column(primary_key=True)
    region: Mapped[str] = mapped_column(String(120))
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    headline: Mapped[str] = mapped_column(Text)
    severity: Mapped[str | None] = mapped_column(String(30))
    issued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    hazard: Mapped[str] = mapped_column(String(20), index=True)  # fire / flood
    target_id: Mapped[str] = mapped_column(String(40))
    probability: Mapped[float] = mapped_column(Float)
    band: Mapped[str] = mapped_column(String(10))  # high / uncertain / low
    top_reasons: Mapped[list] = mapped_column(JSON, default=list)
    model_version: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Community(Base):
    __tablename__ = "communities"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    province: Mapped[str] = mapped_column(String(4))
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    population: Mapped[int] = mapped_column(Integer)
    seniors_share: Mapped[float] = mapped_column(Float)  # share aged 65+
    remote_access: Mapped[bool] = mapped_column(Boolean, default=False)  # one road out / fly-in
    first_nation: Mapped[bool] = mapped_column(Boolean, default=False)


class Plan(Base):
    __tablename__ = "plans"
    id: Mapped[int] = mapped_column(primary_key=True)
    hazard: Mapped[str] = mapped_column(String(20))
    summary: Mapped[str] = mapped_column(Text)
    alert_text: Mapped[str] = mapped_column(Text)
    communities: Mapped[list] = mapped_column(JSON, default=list)
    sources: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Approval(Base):
    __tablename__ = "approvals"
    id: Mapped[int] = mapped_column(primary_key=True)
    plan_id: Mapped[int] = mapped_column(ForeignKey("plans.id"), index=True)
    approved_by: Mapped[str] = mapped_column(String(80))
    decision: Mapped[str] = mapped_column(String(10))  # approved / rejected
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    note: Mapped[str | None] = mapped_column(Text)
    delivery: Mapped[dict] = mapped_column(JSON, default=dict)  # {"slack": "sent", "email": "skipped"}


class AgentLog(Base):
    __tablename__ = "agent_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    question: Mapped[str] = mapped_column(Text)
    tools_called: Mapped[list] = mapped_column(JSON, default=list)
    answer: Mapped[str] = mapped_column(Text)
    latency_ms: Mapped[int] = mapped_column(Integer)
    prompt_version: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Event(Base):
    """Time Machine catalogue: real past events we can replay."""

    __tablename__ = "events"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    hazard: Mapped[str] = mapped_column(String(20))
    start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    region: Mapped[str] = mapped_column(String(80))
    center_lat: Mapped[float] = mapped_column(Float)
    center_lon: Mapped[float] = mapped_column(Float)
    outcome: Mapped[str | None] = mapped_column(Text)  # what really happened


class GuideChunk(Base):
    """RAG store: chunks of official emergency guides with their embedding."""

    __tablename__ = "guide_chunks"
    id: Mapped[int] = mapped_column(primary_key=True)
    document: Mapped[str] = mapped_column(String(200), index=True)
    page: Mapped[int] = mapped_column(Integer)
    url: Mapped[str | None] = mapped_column(String(400))
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list] = mapped_column(Embedding)
