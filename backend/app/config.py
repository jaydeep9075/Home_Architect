"""Application settings loaded from the environment.

Single source of truth for database URLs, LLM credentials and knowledge-base
paths. Nothing else in the codebase should read ``os.environ`` directly.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "floorplan-backend"
    environment: str = "development"

    database_url: str = "postgresql+psycopg://floorplan:floorplan@db:5432/floorplan"

    # Knowledge base root (YAML rule files for vaastu + building standards).
    knowledge_base_path: Path = Path("/knowledge-base")

    # LLM is used for requirement parsing ONLY -- never in the geometry path.
    anthropic_api_key: str | None = None
    parser_model: str = "claude-sonnet-5"


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings singleton."""
    return Settings()
