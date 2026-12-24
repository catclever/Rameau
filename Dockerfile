# syntax=docker/dockerfile:1.7

# ---- Stage 1: Build Frontend SPA ----
FROM node:22-slim AS frontend-builder
WORKDIR /build/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
RUN npm run build

# ---- Stage 2: Runtime (FastAPI + Worker + Audio DSP + ONNX Runtime) ----
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PATH="/app/backend/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        build-essential \
        libsndfile1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

WORKDIR /app/backend

COPY backend/pyproject.toml backend/uv.lock backend/.python-version ./
COPY backend/src ./src

RUN --mount=type=cache,target=/root/.cache/uv UV_NO_CACHE=0 uv sync --frozen --no-dev --extra audio

# Remove build-only compiler toolchain to shrink image size
RUN apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist

WORKDIR /app/backend
RUN mkdir -p /app/data /app/models

ENV RAMEAU_HOST=0.0.0.0 \
    RAMEAU_PORT=8000 \
    RAMEAU_DATA_DIR=/app/data \
    RAMEAU_DB_PATH=/app/data/rameau.db \
    RAMEAU_MODELS_DIR=/app/models \
    RAMEAU_FRONTEND_DIST_DIR=/app/frontend/dist \
    RAMEAU_OPENVINO_DEVICE=CPU \
    RAMEAU_ONNX_INTRA_THREADS=4

EXPOSE 8000

CMD ["uvicorn", "rameau.main:app", "--host", "0.0.0.0", "--port", "8000"]
