from __future__ import annotations

import logging
import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql://memory:memory@localhost:5432/memory"
    memory_auth_token: str = ""

    llm_provider: str = "openai"
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    extraction_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_base_url: str = "https://api.anthropic.com/v1"

    log_level: str = "INFO"

    # Retrieval knobs.
    recall_top_k_per_channel: int = 20
    recall_final_k: int = 12
    rrf_k: int = 60
    high_priority_keys: tuple[str, ...] = (
        "name",
        "location",
        "employment",
        "occupation",
        "family",
        "pet",
        "allergy",
        "diet",
        "health",
        "language",
        "communication_style",
    )


@lru_cache
def settings() -> Settings:
    s = Settings()
    logging.basicConfig(
        level=getattr(logging, s.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    return s


def has_llm() -> bool:
    s = settings()
    if s.llm_provider == "openai":
        return bool(s.openai_api_key)
    if s.llm_provider == "anthropic":
        return bool(s.anthropic_api_key)
    return False


def has_embeddings() -> bool:
    """Return True when a real embedding provider is reachable."""
    s = settings()
    # We currently only support OpenAI embeddings remotely; everything else
    # falls back to a deterministic hash-based embedding.
    return bool(s.openai_api_key) and s.embedding_model.startswith("text-embedding")


# Useful for tests.
def reload_settings() -> Settings:
    settings.cache_clear()
    return settings()


# Make sure os.environ overrides apply on first import.
_ = settings()
