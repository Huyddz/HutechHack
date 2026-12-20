#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
API_LABEL="com.productmatch.api"
TUNNEL_LABEL="com.productmatch.cloudflared"
OLD_NGROK_LABEL="com.productmatch.ngrok"
API_PLIST="$HOME/Library/LaunchAgents/${API_LABEL}.plist"
TUNNEL_PLIST="$HOME/Library/LaunchAgents/${TUNNEL_LABEL}.plist"
UVICORN="/opt/anaconda3/envs/productmatch/bin/uvicorn"
CLOUDFLARED_BIN="$HOME/.local/bin/cloudflared"
if [ ! -x "$CLOUDFLARED_BIN" ]; then
  CLOUDFLARED_BIN="$(command -v cloudflared || echo "$HOME/.local/bin/cloudflared")"
fi
LOG_DIR="${APP_DIR}/data/artifacts"
mkdir -p "$HOME/Library/LaunchAgents" "$LOG_DIR"

cmd="${1:-status}"

case "$cmd" in
  install)
    cat > "$API_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${API_LABEL}</string>
  <key>WorkingDirectory</key><string>${APP_DIR}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${UVICORN}</string>
    <string>app:app</string>
    <string>--host</string><string>127.0.0.1</string>
    <string>--port</string><string>8000</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>${LOG_DIR}/api.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/api.err.log</string>
</dict>
</plist>
EOF
    cat > "$TUNNEL_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${TUNNEL_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${CLOUDFLARED_BIN}</string>
    <string>tunnel</string>
    <string>--url</string><string>http://127.0.0.1:8000</string>
    <string>--no-autoupdate</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>${LOG_DIR}/cloudflared.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/cloudflared.err.log</string>
</dict>
</plist>
EOF
    # Remove old ngrok LaunchAgent if present
    launchctl bootout "gui/$(id -u)/${OLD_NGROK_LABEL}" >/dev/null 2>&1 || true
    rm -f "$HOME/Library/LaunchAgents/${OLD_NGROK_LABEL}.plist"
    launchctl bootout "gui/$(id -u)/${API_LABEL}" >/dev/null 2>&1 || true
    launchctl bootout "gui/$(id -u)/${TUNNEL_LABEL}" >/dev/null 2>&1 || true
    launchctl bootstrap "gui/$(id -u)" "$API_PLIST"
    launchctl bootstrap "gui/$(id -u)" "$TUNNEL_PLIST"
    echo "Installed and started ${API_LABEL} & ${TUNNEL_LABEL}"
    ;;
  restart)
    launchctl kickstart -k "gui/$(id -u)/${API_LABEL}"
    launchctl kickstart -k "gui/$(id -u)/${TUNNEL_LABEL}"
    echo "Restarted ${API_LABEL} & ${TUNNEL_LABEL}"
    ;;
  stop)
    launchctl bootout "gui/$(id -u)/${API_LABEL}" >/dev/null 2>&1 || true
    launchctl bootout "gui/$(id -u)/${TUNNEL_LABEL}" >/dev/null 2>&1 || true
    launchctl bootout "gui/$(id -u)/${OLD_NGROK_LABEL}" >/dev/null 2>&1 || true
    echo "Stopped services"
    ;;
  url)
    grep -hoE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "${LOG_DIR}/cloudflared.err.log" "${LOG_DIR}/cloudflared.log" 2>/dev/null | tail -n 1 || echo "no tunnel url yet"
    ;;
  status)
    echo "=== ${API_LABEL} ==="
    launchctl print "gui/$(id -u)/${API_LABEL}" 2>/dev/null | grep -E "state =|pid =" | head -n 4 || echo "not loaded"
    echo "=== ${TUNNEL_LABEL} ==="
    launchctl print "gui/$(id -u)/${TUNNEL_LABEL}" 2>/dev/null | grep -E "state =|pid =" | head -n 4 || echo "not loaded"
    ;;
  *)
    echo "Usage: ./service.sh {install|restart|stop|status|url}" >&2
    exit 1
    ;;
esac
