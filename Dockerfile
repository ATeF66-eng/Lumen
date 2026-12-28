# Lumen application containers.
#
# CPU-only by default so it can run on Render/Fly/Railway without a GPU.
# For GPU hosts, replace the CPU torch install with the matching CUDA wheel.

FROM python:3.11-slim AS runtime

# Pre-download the default detector weights at build time. Set to 0 for an
# offline build; under privacy_locked, runtime downloads are blocked and
# locally staged weights are required for enabled YOLO stages.
ARG PRELOAD_MODELS=1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    LUMEN_DATABASE_URL=sqlite:////data/lumen.db \
    LUMEN_OUTPUT_DIR=/data/outputs \
    LUMEN_DEMO_MODE=normal \
    LUMEN_DEPLOYMENT_PROFILE=container \
    LUMEN_AUTH_ENABLED=1 \
    LUMEN_ALLOW_HEAD_BLUR_DISABLE=0 \
    YOLO_CONFIG_DIR=/data/ultralytics

WORKDIR /app

# OpenCV, video decoding, and privilege-drop support.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        gosu \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU torch first so ultralytics does not pull CUDA wheels.
# hadolint ignore=DL3013
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY demo ./demo
COPY docs/features.yaml ./docs/features.yaml
COPY src/lumen/dashboard/.streamlit /app/.streamlit
COPY deploy/entrypoint.sh /app/deploy/entrypoint.sh

RUN pip install . \
    && sed -i 's/\r$//' /app/deploy/entrypoint.sh \
    && chmod +x /app/deploy/entrypoint.sh

# Preload the default and preset weights (custom weights under models/ are
# excluded), then create the unprivileged runtime user.
RUN mkdir -p /data/outputs /data/ultralytics \
    && if [ "$PRELOAD_MODELS" = "1" ]; then \
        python -c "from ultralytics import YOLO; [YOLO(name) for name in ('yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt', 'yolo11n-pose.pt')]"; \
    fi \
    && useradd --create-home --uid 10001 lumen \
    && ln -s /data/outputs /app/outputs \
    && chown -R lumen:lumen /data /app

# The entrypoint starts as root only to fix ownership of the mounted volume,
# then drops to the unprivileged `lumen` user before starting Streamlit.

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/_stcore/health' % os.environ.get('PORT', '8501'), timeout=3)"]

CMD ["/app/deploy/entrypoint.sh"]

FROM runtime AS compose-app

# Seed the named volume on its first mount. Both services run as the same
# unprivileged user and keep the SQLite files and their sidecars together.
COPY deploy/compose-entrypoint.sh /app/deploy/compose-entrypoint.sh
RUN mkdir -p /data/configs \
    && mv /app/configs/zones /data/configs/zones \
    && ln -s /data/configs/zones /app/configs/zones \
    && chown -R lumen:lumen /data \
    && chmod 0700 /data \
    && chmod 0755 /app/deploy/compose-entrypoint.sh
USER 10001
ENTRYPOINT ["/app/deploy/compose-entrypoint.sh"]
CMD ["/app/deploy/entrypoint.sh"]

FROM caddy:2.11.9-alpine AS compose-proxy
COPY deploy/Caddyfile /etc/caddy/Caddyfile
RUN mkdir -p /data/caddy /config/caddy \
    && chown -R 10001:10001 /data /config \
    && chmod 0700 /data /config
USER 10001:10001

# Preserve the default image used by the standalone dashboard and demo hosts.
FROM runtime AS standalone-dashboard
