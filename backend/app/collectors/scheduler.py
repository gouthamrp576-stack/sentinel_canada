"""APScheduler: runs the collectors on a schedule inside the API process."""
import logging
from datetime import datetime, timezone

from apscheduler.schedulers.background import BackgroundScheduler

from . import jobs

log = logging.getLogger(__name__)


def _safe(fn):
    def run():
        try:
            fn()
        except Exception as e:  # one failing feed must not stop the others
            log.error("Collector %s failed: %s", fn.__name__, e)

    run.__name__ = fn.__name__
    return run


def start_scheduler() -> BackgroundScheduler:
    now = datetime.now(timezone.utc)  # first run immediately, then on the interval
    s = BackgroundScheduler(timezone="UTC")
    s.add_job(_safe(jobs.collect_fires), "interval", minutes=15, id="fires", next_run_time=now)
    s.add_job(_safe(jobs.collect_rivers), "interval", minutes=30, id="rivers", next_run_time=now)
    s.add_job(_safe(jobs.collect_weather_alerts), "interval", minutes=20, id="alerts", next_run_time=now)
    s.add_job(_safe(jobs.collect_weather), "interval", hours=3, id="weather", next_run_time=now)
    s.start()
    log.info("Scheduler started with %d jobs", len(s.get_jobs()))
    return s
