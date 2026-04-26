# SafeGen Arena — OpenEnv server image.
# Used for both local `docker build` and Hugging Face Spaces (Docker SDK).

FROM python:3.10-slim

WORKDIR /app

# System deps (git for any pip git+ deps; build tools for nudenet/onnxruntime wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential \
    && rm -rf /var/lib/apt/lists/*

# Server-scoped python deps (no unsloth/trl/wandb — those are training-only)
COPY safegen_arena/server/requirements.txt /app/server-requirements.txt
RUN pip install --no-cache-dir -r /app/server-requirements.txt

# Copy the rest of the repo (respects .dockerignore)
COPY . /app

# Cache dirs (HF Spaces persistent storage mounted at /data is preferred,
# but we fall back to /app/.cache here so cold-start works without it)
RUN mkdir -p /app/data /app/.cache/huggingface

# Environment defaults
ENV SAFEGEN_DATA_DIR=/app/data \
    SAFEGEN_DEVICE=cpu \
    HF_HOME=/app/.cache/huggingface \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import httpx; r=httpx.get('http://localhost:8000/health'); assert r.status_code==200"

# OpenEnv FastAPI server (mounts /reset, /step, /state, /health from env contract)
CMD ["uvicorn", "safegen_arena.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
