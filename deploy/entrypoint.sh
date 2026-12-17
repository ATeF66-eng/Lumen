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

_trim_lower() {
    printf '%s' "$1" | awk '{s=(NR==1?$0:s "\n" $0)} END{gsub(/^[[:space:]]+|[[:space:]]+$/, "", s); printf "%s", tolower(s)}'
}

if [ -z "${LUMEN_DEMO_MODE+x}" ]; then
    echo "ERROR: LUMEN_DEMO_MODE must be set to 'normal' or 'public'." >&2
    exit 1
fi

DEMO_MODE_NORMALIZED="$(_trim_lower "${LUMEN_DEMO_MODE}")"
case "$DEMO_MODE_NORMALIZED" in
    normal|public) ;;
    "")
        echo "ERROR: LUMEN_DEMO_MODE must not be blank; expected 'normal' or 'public'." >&2
        exit 1
        ;;
    *)
        echo "ERROR: invalid LUMEN_DEMO_MODE='${LUMEN_DEMO_MODE}'. Expected 'normal' or 'public'." >&2
        exit 1
        ;;
esac

# Deployment profile defaults to `container` for this image. Production and
# container profiles must never enable the local unauthenticated API opt-in.
PROFILE_RAW="${LUMEN_DEPLOYMENT_PROFILE-container}"
PROFILE_NORMALIZED="$(_trim_lower "$PROFILE_RAW")"
case "$PROFILE_NORMALIZED" in
    local|production|container) ;;
    "")
        echo "ERROR: LUMEN_DEPLOYMENT_PROFILE must not be blank; expected 'local', 'production', or 'container'." >&2
        exit 1
        ;;
    *)
        echo "ERROR: invalid LUMEN_DEPLOYMENT_PROFILE='${LUMEN_DEPLOYMENT_PROFILE}'. Expected 'local', 'production', or 'container'." >&2
        exit 1
        ;;
esac

if [ -z "${LUMEN_REQUIRE_DASHBOARD_AUTH+x}" ]; then
    if [ "$DEMO_MODE_NORMALIZED" = "normal" ]; then
        AUTH_REQUIRE_NORMALIZED="1"
    else
        AUTH_REQUIRE_NORMALIZED="0"
    fi
else
    AUTH_REQUIRE_NORMALIZED="$(_trim_lower "${LUMEN_REQUIRE_DASHBOARD_AUTH}")"
    case "$AUTH_REQUIRE_NORMALIZED" in
        0|1) ;;
        "")
            echo "ERROR: LUMEN_REQUIRE_DASHBOARD_AUTH must not be blank; expected '0' or '1'." >&2
            exit 1
            ;;
        *)
            echo "ERROR: invalid LUMEN_REQUIRE_DASHBOARD_AUTH='${LUMEN_REQUIRE_DASHBOARD_AUTH}'. Expected '0' or '1'." >&2
            exit 1
            ;;
    esac
fi

PASSWORD_TRIMMED="$(_trim_lower "${LUMEN_DASHBOARD_PASSWORD:-}")"
AUTH_ENABLED_TRIMMED="$(_trim_lower "${LUMEN_AUTH_ENABLED:-}")"
AUTH_SECRET_TRIMMED="$(_trim_lower "${LUMEN_AUTH_SECRET:-}")"

BOOTSTRAP_CONFIGURED=0
if [ -n "${LUMEN_BOOTSTRAP_ADMIN_USERNAME:-}" ] \
    || [ -n "${LUMEN_BOOTSTRAP_ADMIN_PASSWORD:-}" ] \
    || [ -n "${LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE:-}" ]; then
    BOOTSTRAP_CONFIGURED=1
fi

# `auth_secret` alone activates per-user authentication in Settings, so treat it
# as an explicit RBAC request even when LUMEN_AUTH_ENABLED is unset.
case "$AUTH_ENABLED_TRIMMED" in
    1|true|yes|on)
        AUTH_MODE="enabled"
        ;;
    0|false|no|off)
        AUTH_MODE="disabled"
        ;;
    "")
        if [ -n "$AUTH_SECRET_TRIMMED" ]; then
            AUTH_MODE="enabled"
        else
            AUTH_MODE="unset"
        fi
        ;;
    *)
        echo "ERROR: invalid LUMEN_AUTH_ENABLED='${LUMEN_AUTH_ENABLED}'." >&2
        exit 1
        ;;
esac

if [ "$AUTH_MODE" = "enabled" ]; then
    if [ -z "$AUTH_SECRET_TRIMMED" ] || [ "${#AUTH_SECRET_TRIMMED}" -lt 32 ]; then
        echo "ERROR: LUMEN_AUTH_SECRET (at least 32 characters) must be set when per-user authentication is enabled." >&2
        exit 1
    fi
fi

if [ "$DEMO_MODE_NORMALIZED" = "normal" ]; then
    if [ "$AUTH_MODE" = "enabled" ]; then
        if [ -n "$PASSWORD_TRIMMED" ]; then
            echo "ERROR: LUMEN_DASHBOARD_PASSWORD is a legacy shared-password setting and must not be combined with per-user RBAC." >&2
            exit 1
        fi
        # Validate runtime configuration, bootstrap only when explicitly
        # configured, and fail closed unless a usable administrator exists.
        if ! lumen auth startup-check; then
            echo "ERROR: authentication startup check failed; refusing to start the dashboard." >&2
            exit 1
        fi
        # Do not pass one-time bootstrap credentials to the long-running
        # dashboard process after the first-start check has completed.
        unset LUMEN_BOOTSTRAP_ADMIN_USERNAME \
            LUMEN_BOOTSTRAP_ADMIN_PASSWORD \
            LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE \
            LUMEN_BOOTSTRAP_ADMIN_EMAIL \
            LUMEN_BOOTSTRAP_ADMIN_DISPLAY_NAME
    else
        if [ "$PROFILE_NORMALIZED" != "local" ]; then
            echo "ERROR: LUMEN_DEPLOYMENT_PROFILE=${PROFILE_NORMALIZED} requires LUMEN_AUTH_ENABLED=1 with LUMEN_AUTH_SECRET and per-user RBAC in normal mode." >&2
            echo "The legacy shared-password gate is local-only compatibility and is not a production authentication method." >&2
            exit 1
        fi
        if [ "$BOOTSTRAP_CONFIGURED" = "1" ]; then
            echo "ERROR: administrator bootstrap variables require LUMEN_AUTH_ENABLED=1." >&2
            exit 1
        fi
        if [ "$AUTH_MODE" = "disabled" ] && [ "$AUTH_REQUIRE_NORMALIZED" = "1" ]; then
            echo "ERROR: LUMEN_AUTH_ENABLED=0 conflicts with LUMEN_REQUIRE_DASHBOARD_AUTH=1." >&2
            exit 1
        fi
        if [ "$AUTH_REQUIRE_NORMALIZED" = "1" ] && [ -z "$PASSWORD_TRIMMED" ]; then
            echo "ERROR: LUMEN_DASHBOARD_PASSWORD must be set when LUMEN_DEMO_MODE=normal and LUMEN_REQUIRE_DASHBOARD_AUTH=1." >&2
            echo "Set a strong legacy password for private local use, or use LUMEN_AUTH_ENABLED=1 with per-user RBAC." >&2
            exit 1
        fi
        if [ -z "$PASSWORD_TRIMMED" ]; then
            echo "WARNING: dashboard authentication is disabled in normal mode. Do not expose this service publicly." >&2
        else
            echo "WARNING: legacy shared-password authentication is active (local compatibility only)." >&2
        fi
    fi
    echo "Starting Lumen dashboard in normal mode (${PROFILE_NORMALIZED} profile) on 0.0.0.0:${PORT} (max upload ${MAX_UPLOAD_MB} MB)" >&2
else
    if [ "$BOOTSTRAP_CONFIGURED" = "1" ]; then
        echo "ERROR: administrator bootstrap is disabled in public read-only synthetic demo mode." >&2
        exit 1
    fi
    echo "Starting Lumen dashboard in public read-only synthetic demo mode on 0.0.0.0:${PORT}" >&2
    if [ "$AUTH_REQUIRE_NORMALIZED" = "1" ] && [ -z "$PASSWORD_TRIMMED" ]; then
        echo "NOTE: LUMEN_REQUIRE_DASHBOARD_AUTH=1 does not require a password in public read-only synthetic demo mode because operational storage and write routes are disabled." >&2
    fi
fi

DASHBOARD_SCRIPT=/app/src/lumen/dashboard/app.py
if [ "$DEMO_MODE_NORMALIZED" = "normal" ] && [ "$AUTH_MODE" = "enabled" ]; then
    DASHBOARD_SCRIPT=/app/src/lumen/dashboard/compose_app.py
fi

exec streamlit run "$DASHBOARD_SCRIPT" \
    --server.address 0.0.0.0 \
    --server.port "${PORT}" \
    --server.headless true \
    --server.maxUploadSize "${MAX_UPLOAD_MB}"
