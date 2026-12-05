#!/bin/sh
set -eu

PORT="${PORT:-8501}"
MAX_UPLOAD_MB="${MAX_UPLOAD_MB:-200}"
OUTPUT_DIR="${LUMEN_OUTPUT_DIR:-/data/outputs}"
YOLO_DIR="${YOLO_CONFIG_DIR:-/data/ultralytics}"

# Persistent volumes are usually mounted as root. Fix ownership, then drop
# privileges so the dashboard never runs as root.
if [ "$(id -u)" = "0" ]; then
    mkdir -p "$OUTPUT_DIR" "$YOLO_DIR" /data/configs/zones

    # Keep zone YAMLs authored in Draw Zones on the persistent volume. Built-in
    # example zones are copied once; later writes go straight to /data.
    if [ -d /app/configs/zones ] && [ ! -L /app/configs/zones ]; then
        cp -an /app/configs/zones/. /data/configs/zones/
        rm -rf /app/configs/zones
    fi
    if [ ! -e /app/configs/zones ] && [ ! -L /app/configs/zones ]; then
        ln -s /data/configs/zones /app/configs/zones
    fi

    chown lumen:lumen /data "$OUTPUT_DIR" "$YOLO_DIR" 2>/dev/null || true
    chown -R lumen:lumen /data/configs/zones
    exec gosu lumen "$0" "$@"
fi

if [ "${LUMEN_REQUIRE_DASHBOARD_AUTH:-0}" = "1" ] && [ -z "${LUMEN_DASHBOARD_PASSWORD:-}" ]; then
    echo "ERROR: LUMEN_DASHBOARD_PASSWORD must be set when LUMEN_REQUIRE_DASHBOARD_AUTH=1." >&2
    echo "Set a strong shared password, or set LUMEN_REQUIRE_DASHBOARD_AUTH=0 only for private local use." >&2
    exit 1
fi

echo "Starting Lumen dashboard on 0.0.0.0:${PORT} (max upload ${MAX_UPLOAD_MB} MB)" >&2
if [ -z "${LUMEN_DASHBOARD_PASSWORD:-}" ]; then
    echo "WARNING: dashboard authentication is disabled. Do not expose this service publicly." >&2
fi

exec streamlit run /app/src/lumen/dashboard/app.py \
    --server.address 0.0.0.0 \
    --server.port "${PORT}" \
    --server.headless true \
    --server.maxUploadSize "${MAX_UPLOAD_MB}"
