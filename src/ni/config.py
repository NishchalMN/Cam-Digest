"""
Configuration management using Pydantic Settings.

Why Pydantic Settings:
- Validates config at startup (fail fast if camera URL is missing, not 2 hours into a run)
- Type coercion (YAML string "5" → int 5)
- Environment variable overrides (NI_STREAM__TARGET_FPS=10 overrides YAML)
- Nested models for structured config sections

Config loading priority (highest wins):
  1. Environment variables (NI_ prefix)
  2. cameras.yaml (camera-specific)
  3. default.yaml (base defaults)
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class StreamConfig(BaseModel):
    """Settings for camera stream ingestion."""

    target_fps: int = Field(
        default=5,
        ge=1,
        le=30,
        description="Frames per second after decimation",
    )
    transport: str = Field(default="tcp", pattern="^(tcp|udp)$")
    buffer_size: int = Field(default=3, ge=1, le=100, description="Ring buffer size per camera")
    reconnect_delay: float = Field(default=5.0, ge=0)
    max_reconnect_attempts: int = Field(default=-1, description="-1 for infinite retries")
    hwaccel: bool = Field(default=True, description="Use GPU-accelerated decoding")


class InferenceConfig(BaseModel):
    """Settings for model inference (Phase 1+)."""

    triton_url: str = "localhost:8001"
    batch_size: int = Field(default=1, ge=1)


class StorageConfig(BaseModel):
    """Settings for event storage."""

    db_path: str = "data/events.db"
    media_path: str = "data/media"


class LoggingConfig(BaseModel):
    """Logging settings."""

    level: str = "INFO"
    file: str | None = "logs/ni.log"


class CameraConfig(BaseModel):
    """Per-camera configuration."""

    id: str
    url: str
    target_fps: int | None = None  # None = inherit from StreamConfig
    resolution: tuple[int, int] | None = None  # None = auto-detect via ffprobe


class AppConfig(BaseSettings):
    """
    Root application configuration.

    Loads from YAML files, overridable by env vars prefixed with NI_.
    Example: NI_STREAM__TARGET_FPS=10 overrides stream.target_fps
    """

    model_config = SettingsConfigDict(
        env_prefix="NI_",
        env_nested_delimiter="__",
    )

    stream: StreamConfig = StreamConfig()
    inference: InferenceConfig = InferenceConfig()
    storage: StorageConfig = StorageConfig()
    logging: LoggingConfig = LoggingConfig()
    cameras: list[CameraConfig] = []


def load_config(
    default_path: str | Path = "configs/default.yaml",
    cameras_path: str | Path = "configs/cameras.yaml",
) -> AppConfig:
    """
    Load configuration from YAML files.

    Reads default.yaml for base settings, cameras.yaml for camera list,
    then merges them. Environment variables override everything.
    """
    config_data: dict = {}

    # Load default config
    default_file = Path(default_path)
    if default_file.exists():
        with open(default_file) as f:
            config_data = yaml.safe_load(f) or {}

    # Load camera list
    cameras_file = Path(cameras_path)
    if cameras_file.exists():
        with open(cameras_file) as f:
            cam_data = yaml.safe_load(f) or {}
            if "cameras" in cam_data:
                config_data["cameras"] = cam_data["cameras"]

    return AppConfig(**config_data)
