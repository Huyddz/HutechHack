#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
API_LABEL="com.productmatch.api"
NGROK_LABEL="com.productmatch.ngrok"
API_PLIST="$HOME/Library/LaunchAgents/${API_LABEL}.plist"
NGROK_PLIST="$HOME/Library/LaunchAgents/${NGROK_LABEL}.plist"
UVICORN="/opt/anaconda3/envs/productmatch/bin/uvicorn"
NGROK_BIN="$(command -v ngrok || echo /usr/local/bin/ngrok)"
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
    cat > "$NGROK_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>${NGROK_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${NGROK_BIN}</string>
    <string>http</string>
    <string>http://127.0.0.1:8000</string>
    <string>--log=stdout</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>${LOG_DIR}/ngrok.log</string>
  <key>StandardErrorPath</key><string>${LOG_DIR}/ngrok.err.log</string>
</dict>
</plist>
EOF
    launchctl bootout "gui/$(id -u)/${API_LABEL}" >/dev/null 2>&1 || true
    launchctl bootout "gui/$(id -u)/${NGROK_LABEL}" >/dev/null 2>&1 || true
    launchctl bootstrap "gui/$(id -u)" "$API_PLIST"
    launchctl bootstrap "gui/$(id -u)" "$NGROK_PLIST"
    echo "Installed and started ${API_LABEL} & ${NGROK_LABEL}"
    ;;
  restart)
    launchctl kickstart -k "gui/$(id -u)/${API_LABEL}"
    launchctl kickstart -k "gui/$(id -u)/${NGROK_LABEL}"
    echo "Restarted ${API_LABEL} & ${NGROK_LABEL}"
    ;;
  stop)
    launchctl bootout "gui/$(id -u)/${API_LABEL}" >/dev/null 2>&1 || true
    launchctl bootout "gui/$(id -u)/${NGROK_LABEL}" >/dev/null 2>&1 || true
    echo "Stopped ${API_LABEL} & ${NGROK_LABEL}"
    ;;
  url)
    curl -sS http://127.0.0.1:4040/api/tunnels | python3 -c "import sys,json; print('\n'.join(t['public_url'] for t in json.load(sys.stdin).get('tunnels',[])))"
    ;;
  status)
    echo "=== ${API_LABEL} ==="
    launchctl print "gui/$(id -u)/${API_LABEL}" 2>/dev/null | grep -E "state =|pid =" | head -n 4 || echo "not loaded"
    echo "=== ${NGROK_LABEL} ==="
    launchctl print "gui/$(id -u)/${NGROK_LABEL}" 2>/dev/null | grep -E "state =|pid =" | head -n 4 || echo "not loaded"
    ;;
  *)
    echo "Usage: ./service.sh {install|restart|stop|status|url}" >&2
    exit 1
    ;;
esac
