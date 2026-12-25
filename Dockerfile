# ==============================================================================
# Stage 1: Build React / Vite Frontend
# ==============================================================================
FROM node:20-alpine AS frontend-builder

WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Production Python Backend (FastAPI + TensorFlow CPU + MediaPipe)
# ==============================================================================
FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    PORT=8000

# System libraries required by OpenCV & MediaPipe on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libxcb1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install production Python dependencies first for better Docker layer caching
COPY requirements-prod.txt ./
RUN pip install --no-cache-dir -r requirements-prod.txt

# Copy backend source code
COPY backend/ ./backend/

# Copy trained models (static A-Z + dynamic emergency words + scalers + labels + metrics)
COPY models/ ./models/

# Copy verified Gesture Library images (all 34 images) and attribution/stats metadata
COPY data/library/ ./data/library/
COPY data/ATTRIBUTIONS.md ./data/ATTRIBUTIONS.md
COPY data/dataset_manifest.json ./data/dataset_manifest.json
COPY data/processed/dataset_stats.json ./data/processed/dataset_stats.json

# Copy built React SPA from Stage 1
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Ensure non-root runtime user for safer container operation
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Container health check hitting FastAPI /api/health
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/api/health" || exit 1

# Single worker preserves in-memory multi-frame prediction smoothing state per process
# and keeps memory usage lean on Render instances.
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
