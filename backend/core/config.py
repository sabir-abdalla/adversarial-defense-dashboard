"""Application settings, read from the environment with sane local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = BACKEND_DIR / "ml" / "saved_models"


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Comma-separated environment value, e.g. ``CORS_ORIGINS=a,b``."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for the FastAPI service."""

    model_dir: Path = field(
        default_factory=lambda: Path(os.getenv("MODEL_DIR", str(DEFAULT_MODEL_DIR))).resolve()
    )
    default_epsilon: float = field(default_factory=lambda: _env_float("DEFAULT_EPSILON", 0.03))
    max_epsilon: float = field(default_factory=lambda: _env_float("MAX_EPSILON", 0.10))
    max_upload_bytes: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_BYTES", 8 * 1024 * 1024))
    max_upload_pixels: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_PIXELS", 40_000_000))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: _env_list(
            "CORS_ORIGINS",
            (
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:4173",
                "http://127.0.0.1:4173",
            ),
        )
    )
    allowed_image_types: tuple[str, ...] = ("image/png", "image/jpeg", "image/webp", "image/bmp")
    torch_threads: int = field(default_factory=lambda: _env_int("TORCH_THREADS", 0))
    rate_limit_per_minute: int = field(default_factory=lambda: _env_int("RATE_LIMIT_PER_MINUTE", 30))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "info"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
