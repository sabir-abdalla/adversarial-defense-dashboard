"""FastAPI entry point for the Adversarial Defense Dashboard.

Run locally with::

    uvicorn main:app --reload --port 8000

Interactive API docs are served at ``/docs``.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from core.config import get_settings
from core.model_loader import ModelNotReadyError, ModelRegistry
from core.ratelimit import RateLimitMiddleware

logger = logging.getLogger("adversarial_defense")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both checkpoints once, before the first request is served."""
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    registry = ModelRegistry(settings)
    app.state.registry = registry
    try:
        registry.load()
    except ModelNotReadyError as exc:
        # Serve anyway: /api/health reports the degraded state with a fix hint,
        # and /api/analyze answers 503 instead of crashing the process.
        logger.error("Starting without models: %s", exc)
    yield


settings = get_settings()

app = FastAPI(
    title="Adversarial Defense Dashboard API",
    version="1.0.0",
    summary="Demonstrates FGSM attacks and adversarial-training defences on CIFAR-10.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Public deployment guard: cap analysis requests per IP.
app.add_middleware(RateLimitMiddleware, limit=settings.rate_limit_per_minute)

app.include_router(router)


@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    """Small landing payload for people poking at the API root."""
    return {
        "service": "Adversarial Defense Dashboard API",
        "docs": "/docs",
        "health": "/api/health",
        "analyze": "POST /api/analyze (multipart: file, epsilon)",
    }


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=bool(os.getenv("RELOAD")),
    )
