"""Loads both checkpoints into memory once and exposes them to the API layer."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch

from core.config import Settings
from ml.model import build_model

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """Raised when the checkpoints needed to serve requests are missing."""


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        return default
    except json.JSONDecodeError as exc:  # pragma: no cover - corrupted artefact
        logger.warning("Ignoring unreadable %s: %s", path, exc)
        return default


class ModelRegistry:
    """Owns the standard and hardened classifiers plus their metadata."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base: torch.nn.Module | None = None
        self.hardened: torch.nn.Module | None = None
        self.classes: list[str] = []
        self.meta: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.samples: list[dict[str, Any]] = []
        self.device = torch.device("cpu")
        self.loaded_at: str | None = None
        self.load_error: str | None = None

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    @property
    def ready(self) -> bool:
        return self.base is not None and self.hardened is not None

    def load(self) -> None:
        """Read checkpoints and metadata from disk. Safe to call more than once."""
        if self.settings.torch_threads:
            torch.set_num_threads(self.settings.torch_threads)
        if torch.cuda.is_available():  # pragma: no cover - GPU is a bonus, not a requirement
            self.device = torch.device("cuda")

        model_dir = self.settings.model_dir
        base_path = model_dir / "base_model.pt"
        hardened_path = model_dir / "hardened_model.pt"
        missing = [path.name for path in (base_path, hardened_path) if not path.exists()]
        if missing:
            self.load_error = (
                f"Missing checkpoint(s) {', '.join(missing)} in {model_dir}. "
                "Train them with `python -m ml.train_base` and `python -m ml.defense`."
            )
            raise ModelNotReadyError(self.load_error)

        self.meta = _read_json(model_dir / "model_meta.json", {})
        self.metrics = _read_json(model_dir / "metrics.json", {})
        self.samples = list(_read_json(model_dir / "samples.json", {}).get("samples", []))
        self.classes = list(self.meta.get("classes") or self.metrics.get("classes") or [])

        if not self.classes:
            self.load_error = f"No class list found in {model_dir / 'model_meta.json'}."
            raise ModelNotReadyError(self.load_error)

        base = build_model(len(self.classes))
        base.load_state_dict(torch.load(base_path, map_location="cpu", weights_only=True))
        base.eval().to(self.device)

        hardened = build_model(len(self.classes))
        hardened.load_state_dict(torch.load(hardened_path, map_location="cpu", weights_only=True))
        hardened.eval().to(self.device)

        self.base = base
        self.hardened = hardened
        self.load_error = None
        self.loaded_at = self.meta.get("base", {}).get("trained_at")
        logger.info(
            "Loaded %s model pair (%d classes) from %s on %s",
            self.meta.get("dataset", "unknown"),
            len(self.classes),
            model_dir,
            self.device,
        )
