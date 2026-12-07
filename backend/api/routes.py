"""HTTP endpoints for the Adversarial Defense Dashboard."""

from __future__ import annotations

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from starlette.concurrency import run_in_threadpool

from core.config import Settings, get_settings
from core.inference import analyse
from core.model_loader import ModelRegistry
from ml.image_ops import ImageDecodeError, decode_image, to_tensor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["dashboard"])


def get_registry(request: Request) -> ModelRegistry:
    """FastAPI dependency returning the loaded model registry."""
    registry: ModelRegistry | None = getattr(request.app.state, "registry", None)
    if registry is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The model registry is not initialised yet.",
        )
    return registry


def get_ready_registry(registry: Annotated[ModelRegistry, Depends(get_registry)]) -> ModelRegistry:
    """Like :func:`get_registry`, but refuses to serve without both checkpoints."""
    if not registry.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=registry.load_error or "Models are still loading. Try again in a moment.",
        )
    return registry


RegistryDep = Annotated[ModelRegistry, Depends(get_ready_registry)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.get("/health", summary="Service status")
async def health(registry: Annotated[ModelRegistry, Depends(get_registry)]) -> dict[str, object]:
    """Report whether the checkpoints are loaded and which device is in use."""
    return {
        "status": "ok" if registry.ready else "degraded",
        "device": str(registry.device),
        "classes": registry.classes,
        "models": {
            "base": registry.base is not None,
            "hardened": registry.hardened is not None,
        },
        "dataset": registry.meta.get("dataset"),
        "loaded_at": registry.loaded_at,
        "error": registry.load_error,
    }


@router.get("/metrics", summary="Precomputed robustness metrics")
async def metrics(registry: RegistryDep) -> dict[str, object]:
    """Clean and under-attack accuracy for both models, produced by ``ml.evaluate``."""
    if not registry.metrics:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Metrics have not been generated yet. Run `python -m ml.evaluate`.",
        )
    return registry.metrics


@router.get("/samples", summary="Ready-to-try sample images")
async def samples(registry: RegistryDep) -> dict[str, object]:
    """A handful of test images that the standard model misclassifies under FGSM."""
    return {"samples": registry.samples}


@router.post("/analyze", summary="Attack an image and defend it")
async def analyze(
    registry: RegistryDep,
    settings: SettingsDep,
    file: UploadFile = File(..., description="Image to classify (PNG, JPEG, WebP or BMP)."),
    epsilon: float = Form(0.03, description="L-infinity perturbation budget in [0, 1]."),
    true_label: str | None = Form(None, description="Optional ground-truth class name."),
) -> dict[str, object]:
    """Run the full demonstration: classify, attack with FGSM, classify with the defence."""
    if epsilon < 0 or epsilon > settings.max_epsilon:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"epsilon must be between 0 and {settings.max_epsilon:.3f}.",
        )

    content_type = (file.content_type or "").lower()
    if content_type and content_type not in settings.allowed_image_types and content_type != "application/octet-stream":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type '{content_type}'. Upload a PNG, JPEG, WebP or BMP image.",
        )

    raw = await file.read(settings.max_upload_bytes + 1)
    if not raw:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="The uploaded file is empty.")
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB limit.",
        )

    try:
        image = decode_image(raw)
        tensor = to_tensor(image)
    except ImageDecodeError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    label = (true_label or "").strip().lower()
    if label not in registry.classes:
        label = None
    reference_index = registry.classes.index(label) if label else None

    result = await run_in_threadpool(
        analyse,
        registry,
        tensor,
        epsilon=epsilon,
        true_label=label,
        reference_index=reference_index,
    )

    logger.info(
        "analyzed %s (%.1f KB, eps=%.3f): clean=%s -> adversarial=%s -> hardened=%s",
        file.filename or "upload",
        len(raw) / 1024,
        epsilon,
        result["predictions"]["clean"]["label"],
        result["predictions"]["adversarial"]["label"],
        result["predictions"]["hardened"]["label"],
    )

    return {
        "request_id": str(uuid.uuid4()),
        "epsilon": epsilon,
        "dataset": registry.meta.get("dataset", "unknown"),
        "image_size": int(tensor.shape[-1]),
        "classes": registry.classes,
        **result,
    }
