# CPU-only inference image for the dashboard API.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_DIR=/app/ml/saved_models

WORKDIR /app

# Dependencies first so code edits do not invalidate the wheel cache layer.
COPY requirements.txt .
# Install the CPU-only torch build explicitly: the default PyPI wheel bundles
# CUDA libraries and would balloon the image by a couple of gigabytes.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install -r requirements.txt

# Run as an unprivileged user: this service is public and only reads its files.
RUN useradd --create-home --uid 1000 appuser
COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).read()" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
