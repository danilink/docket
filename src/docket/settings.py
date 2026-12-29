"""Docket configuration.

Values come, in this order, from environment variables (`DOCKET_TIMEOUT`),
from a `.env` file and from the defaults here. They are validated at startup.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCKET_", env_file=".env", extra="ignore", frozen=True
    )

    timeout: float = Field(default=10.0, gt=0)
    """Seconds to wait for the extractor's reply on each attempt."""

    concurrency: int = Field(default=20, ge=1, le=200)
    """Extractor calls that can be in flight at the same time."""

    attempts: int = Field(default=3, ge=1)
    """Times the extractor is called before a document is given up as failed."""

    backoff: float = Field(default=1.0, ge=0)
    """Seconds to wait before the second attempt; it doubles on each one."""

    max_documents: int = Field(default=100, ge=1)
    """Documents accepted in a single extraction request."""

    simulated_latency: float = Field(default=0.05, ge=0)
    """Seconds the simulated extractor takes, until there is a real model."""
