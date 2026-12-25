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
    models_dir: Path = Path("../models")
    crepe_model_path: Path | None = None
    vocal_sep_model_path: Path | None = None
    basic_pitch_model_path: Path | None = None
    openvino_device: str = "GPU"
    onnx_intra_threads: int = Field(default=4, gt=0)
    worker_poll_interval: float = Field(default=1.0, gt=0.0)
    job_lease_seconds: int = Field(default=300, gt=0)
    frontend_dist_dir: Path = Path("../frontend/dist")
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    lx_music_api_url: str = "http://172.16.51.7:9510"
    qq_music_api_url: str = "http://172.16.51.7:9502"
    netease_api_url: str = "http://172.16.51.7:9501"
    lx_default_quality: str = "320k"
    music_http_timeout: float = Field(default=15.0, gt=0.0)

    @property
    def songs_dir(self) -> Path:
        """Directory storing per-song stems, analysis artifacts, and exports."""
        return self.data_dir / "songs"

    @property
    def downloads_dir(self) -> Path:
        """Directory storing standalone downloaded tracks and optional lyrics."""
        return self.data_dir / "downloads"

    @property
    def resolved_crepe_model_path(self) -> Path:
        """Resolved CREPE ONNX model path, defaulting to `<models_dir>/crepe-tiny.onnx`."""
        return (
            self.crepe_model_path
            if self.crepe_model_path is not None
            else (self.models_dir / "crepe-tiny.onnx")
        )

    @property
    def resolved_vocal_sep_model_path(self) -> Path:
        """Resolved MDX ONNX model path, defaulting to `<models_dir>/Kim_Vocal_2.onnx`."""
        return (
            self.vocal_sep_model_path
            if self.vocal_sep_model_path is not None
            else (self.models_dir / "Kim_Vocal_2.onnx")
        )

    @property
    def resolved_basic_pitch_model_path(self) -> Path:
        """Resolved Basic Pitch ONNX model path, defaulting to `<models_dir>/basic_pitch_nmp.onnx`."""
        return (
            self.basic_pitch_model_path
            if self.basic_pitch_model_path is not None
            else (self.models_dir / "basic_pitch_nmp.onnx")
        )

    def ensure_dirs(self) -> None:
        """Ensure runtime data, song asset, downloads, and database parent directories exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.songs_dir.mkdir(parents=True, exist_ok=True)
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a Settings instance populated from the current environment."""
    return Settings()
