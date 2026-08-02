"""
Platform Settings — centralised, typed configuration.

Reads from environment variables (.env file) and YAML config files.
Nothing is hardcoded — every tunable parameter lives here.

Usage:
    from config.settings import Settings
    settings = Settings()  # reads .env automatically
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file safely. Returns empty dict if the file does not exist."""
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings(BaseSettings):
    """
    Central configuration for the AI Content Intelligence Platform.

    Environment variables (and the .env file) are the authoritative source
    for secrets. YAML files (feeds, thresholds, models) supply non-secret
    operational config and are loaded in the model_validator below.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── OpenRouter ──────────────────────────────────────────────────────
    openrouter_api_key: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # ── Email (Gmail SMTP) ──────────────────────────────────────────────
    email_from: str
    email_to: str
    gmail_app_password: str
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587

    # ── Database ────────────────────────────────────────────────────────
    db_path: str = "data/content_radar.db"

    # ── HTTP / LLM timeouts ─────────────────────────────────────────────
    request_timeout: int = 30
    llm_timeout: int = 90
    max_retries: int = 3

    # ── Logging ─────────────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── Workflow control ────────────────────────────────────────────────
    dry_run: bool = False

    # ── GitHub (optional — raises API rate limit from 60→5000/hr) ───────
    github_token: str = ""

    # ── YAML-loaded config (populated by model_validator) ───────────────
    # These are not read from env; they come from their respective YAML files.
    feeds: dict[str, Any] = {}
    thresholds: dict[str, Any] = {}
    models: dict[str, Any] = {}

    # ── Computed from thresholds.yaml ───────────────────────────────────
    priority_threshold: float = 7.0

    @model_validator(mode="after")
    def load_yaml_configs(self) -> "Settings":
        """Load YAML configuration files after env vars are resolved."""
        self.feeds = _load_yaml("config/feeds.yaml")
        raw_thresholds = _load_yaml("config/thresholds.yaml")
        self.thresholds = raw_thresholds
        self.priority_threshold = float(
            raw_thresholds.get("priority", {}).get("threshold", 7.0)
        )
        self.models = _load_yaml("config/models.yaml")
        return self

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level must be one of {valid}, got '{v}'")
        return upper

    @field_validator("smtp_port")
    @classmethod
    def validate_smtp_port(cls, v: int) -> int:
        if v not in (25, 465, 587):
            raise ValueError(f"smtp_port must be 25, 465, or 587, got {v}")
        return v
