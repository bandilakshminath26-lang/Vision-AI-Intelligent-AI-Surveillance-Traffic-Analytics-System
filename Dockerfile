# VisionGuard AI — Production NVIDIA CUDA FastAPI + GPU Worker Image
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    VISIONGUARD_DEPLOY_MODE=cloud \
    VISIONGUARD_REQUIRE_AUTH=true \
    VISIONGUARD_ACCEL_BACKEND=AUTO \
    VISIONGUARD_HOST=0.0.0.0 \
    VISIONGUARD_PORT=8000 \
    VISIONGUARD_MODEL_DIR=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-production.txt /app/requirements-production.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements-production.txt

COPY src /app/src
COPY backend /app/backend
COPY pyproject.toml /app/pyproject.toml
COPY start_cloud_backend.sh /app/start_cloud_backend.sh
RUN chmod +x /app/start_cloud_backend.sh

# Create non-root runtime user while preserving mounted volume flexibility
RUN useradd -m -u 10001 visionguard && \
    mkdir -p /app/models /app/datasets /app/results /app/data && \
    chown -R visionguard:visionguard /app

USER visionguard

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${VISIONGUARD_PORT}/api/health || exit 1

CMD ["/app/start_cloud_backend.sh"]
