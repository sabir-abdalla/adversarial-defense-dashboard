"""Dependency-free per-IP rate limiting for the public demo API.

The dashboard is meant to be reachable by anyone, which also means anyone can
post images at it. Classification is cheap but not free (one forward pass plus
one gradient per request), so the expensive endpoints get a simple fixed-window
budget per client. In-memory on purpose: the deployment is a single small
instance, and losing the counters on restart is harmless.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Allow ``limit`` requests per ``window_seconds`` per client IP."""

    def __init__(self, app, *, limit: int, window_seconds: float = 60.0) -> None:  # noqa: ANN001
        super().__init__(app)
        self.limit = max(1, limit)
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    @staticmethod
    def _client_key(request: Request) -> str:
        # Render terminates TLS and forwards the original address.
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def _prune(self, bucket: deque[float], now: float) -> None:
        while bucket and now - bucket[0] > self.window_seconds:
            bucket.popleft()

    async def dispatch(self, request: Request, call_next) -> Response:  # noqa: ANN001
        # Only mutating API calls are metered; reads stay free.
        if request.method == "POST" and request.url.path.startswith("/api/"):
            now = time.monotonic()
            bucket = self._hits[self._client_key(request)]
            self._prune(bucket, now)
            if len(bucket) >= self.limit:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])))
                return JSONResponse(
                    {"detail": "Too many analysis requests. Please wait a moment and try again."},
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                )
            bucket.append(now)

            # Keep the table from growing without bound on a busy instance.
            if len(self._hits) > 4096:
                self._hits = {key: value for key, value in self._hits.items() if value}

        return await call_next(request)
