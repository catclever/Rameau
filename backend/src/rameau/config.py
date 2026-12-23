"""Application configuration loaded from environment variables (RAMEAU_ prefix)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Rameau API server and background worker."""

    model_config = SettingsConfigDict(
        env_prefix="RAMEAU_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8000
    data_dir: Path = Path("../data")
    db_path: Path = Path("../data/rameau.db")
    openvino_device: str = "GPU"
    worker_poll_interval: float = Field(default=1.0, gt=0.0)
    job_lease_seconds: int = Field(default=300, gt=0)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    @property
    def songs_dir(self) -> Path:
        """Directory storing per-song stems, analysis artifacts, and exports."""
        return self.data_dir / "songs"

    def ensure_dirs(self) -> None:
        """Ensure runtime data, song asset, and database parent directories exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.songs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a Settings instance populated from the current environment."""
    return Settings()
