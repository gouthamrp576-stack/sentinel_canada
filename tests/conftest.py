"""Test setup: SQLite database, no scheduler, a tiny XGBoost model trained on synthetic data."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = f"sqlite:///{ROOT / 'tests' / 'test.db'}"
os.environ["ENABLE_SCHEDULER"] = "false"
os.environ["SLACK_WEBHOOK_URL"] = ""
os.environ["SMTP_HOST"] = ""

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from backend.app import models  # noqa: E402,F401
from backend.app.config import get_settings  # noqa: E402
from backend.app.db import Base, SessionLocal, engine  # noqa: E402
from ml.features import FIRE_FEATURES, FLOOD_FEATURES  # noqa: E402


def _tiny_model(features, path: Path, signal: str):
    from xgboost import XGBClassifier

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, len(features))), columns=features)
    y = (X[signal] + rng.normal(scale=0.5, size=400) > 1.0).astype(int)
    m = XGBClassifier(n_estimators=30, max_depth=3).fit(X, y)
    joblib.dump({"model": m, "features": features, "threshold": 0.5, "uncertain_from": 0.25, "version": "test-0"}, path)


@pytest.fixture(scope="session", autouse=True)
def setup_env(tmp_path_factory):
    models_dir = tmp_path_factory.mktemp("models")
    _tiny_model(FIRE_FEATURES, models_dir / "wildfire_model.joblib", "fwi")
    _tiny_model(FLOOD_FEATURES, models_dir / "flood_model.joblib", "level_ratio")
    get_settings().models_dir = models_dir
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)


@pytest.fixture
def db():
    s = SessionLocal()
    yield s
    s.close()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from backend.app.main import app

    with TestClient(app) as c:
        yield c
