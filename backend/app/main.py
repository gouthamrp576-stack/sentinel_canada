"""Sentinel Canada API.  Run from the repo root:  uvicorn backend.app.main:app --reload"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import get_settings
from .routers import agent_plans, core, replay

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("sentinel")


@asynccontextmanager
async def lifespan(app: FastAPI):
    scheduler = None
    if settings.enable_scheduler:
        try:
            from .collectors.scheduler import start_scheduler

            scheduler = start_scheduler()
        except Exception as e:  # the API must still start if a collector fails
            log.error("Scheduler not started: %s", e)
    yield
    if scheduler:
        scheduler.shutdown(wait=False)


app = FastAPI(
    title="Sentinel Canada API",
    description="AI early warning for Canadian climate disasters. Decision support only.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """Clear, field-by-field messages instead of a raw stack."""
    errors = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "Invalid input", "errors": errors})


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal error - it has been logged."})


app.include_router(core.router)
app.include_router(agent_plans.router)
app.include_router(replay.router)
