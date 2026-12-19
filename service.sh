#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
LABEL="com.productmatch.api"
PLIST="$HOME/Library/LaunchAgents/${LABEL}.plist"
UVICORN="/opt/anaconda3/envs/productmatch/bin/uvicorn"
LOG_DIR="${APP_DIR}/data/artifacts"
mkdir -p "$HOME/Library/LaunchAgents" "$LOG_DIR"

cmd="${1:-status}"

case "$cmd" in
  install)
    cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${LABEL}</string>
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
    launchctl bootout "gui/$(id -u)/${LABEL}" >/dev/null 2>&1 || true
    launchctl bootstrap "gui/$(id -u)" "$PLIST"
    echo "Installed and started ${LABEL} via launchd (logs: ${LOG_DIR}/api.err.log)"
    ;;
  restart)
    launchctl kickstart -k "gui/$(id -u)/${LABEL}"
    echo "Restarted ${LABEL}"
    ;;
  stop)
    launchctl bootout "gui/$(id -u)/${LABEL}" >/dev/null 2>&1 || true
    echo "Stopped ${LABEL}"
    ;;
  status)
    launchctl print "gui/$(id -u)/${LABEL}" 2>/dev/null | head -n 20 || echo "${LABEL} is not loaded"
    ;;
  *)
    echo "Usage: ./service.sh {install|restart|stop|status}" >&2
    exit 1
    ;;
esac
