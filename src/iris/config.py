"""Application settings loaded from environment variables via Pydantic BaseSettings."""

from __future__ import annotations

from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Iris pipeline configuration — loaded from .env or environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Anthropic
    anthropic_api_key: str
    claude_model: str = "claude-sonnet-4-5"
    claude_max_tokens: int = 2048
    claude_timeout_seconds: int = 30

    # Google Cloud Vision
    google_application_credentials: str = ""

    # Vision API feature flags
    vision_features: str = (
        "TEXT_DETECTION,OBJECT_LOCALIZATION,LABEL_DETECTION,"
        "IMAGE_PROPERTIES,SAFE_SEARCH_DETECTION,LANDMARK_DETECTION"
    )
    vision_max_results: int = 20
    vision_language_hints: str = ""

    # Pipeline
    max_concurrent_images: int = 4

    # Cache
    cache_backend: Literal["disk", "none"] = "disk"
    cache_dir: str = ".iris_cache"

    # Output
    report_output_dir: str = "./reports"

    @field_validator("anthropic_api_key")
    @classmethod
    def _anthropic_key_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("ANTHROPIC_API_KEY must be set and non-empty")
        return v

    @property
    def vision_feature_list(self) -> list[str]:
        """Return the configured Vision features as a list of strings."""
        return [f.strip() for f in self.vision_features.split(",") if f.strip()]
