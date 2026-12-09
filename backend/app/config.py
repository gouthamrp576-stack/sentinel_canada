"""App settings, read from environment variables / .env (never hard-coded)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]  # repo root


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    database_url: str = "postgresql+psycopg://sentinel:sentinel@localhost:5433/sentinel"

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-5-5"
    voyage_api_key: str = ""
    voyage_model: str = "voyage-4"
    firms_map_key: str = ""

    slack_webhook_url: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    alert_email_to: str = ""

    enable_scheduler: bool = True
    rag_min_similarity: float = 0.45
    log_level: str = "INFO"

    models_dir: Path = ROOT / "ml" / "models"
    prompts_dir: Path = ROOT / "prompts"
    commander_prompt: str = "commander_v3.md"


@lru_cache
def get_settings() -> Settings:
    return Settings()
