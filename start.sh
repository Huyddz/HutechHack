#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
URL="http://${HOST}:${PORT}"

if [ -x "/opt/anaconda3/envs/productmatch/bin/uvicorn" ]; then
  UVICORN="/opt/anaconda3/envs/productmatch/bin/uvicorn"
  PY="/opt/anaconda3/envs/productmatch/bin/python"
elif command -v uvicorn >/dev/null 2>&1; then
  UVICORN="$(command -v uvicorn)"
  PY="$(command -v python3)"
else
  echo "Không tìm thấy uvicorn. Hãy kích hoạt môi trường conda productmatch hoặc cài requirements.txt." >&2
  exit 1
fi

(
  # Wait until models finish loading and /api/status responds before opening the browser
  for _ in $(seq 1 90); do
    if "$PY" -c "import urllib.request; urllib.request.urlopen('${URL}/api/status', timeout=2)" >/dev/null 2>&1; then
      if command -v open >/dev/null 2>&1; then
        open "$URL" >/dev/null 2>&1 || true
      elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$URL" >/dev/null 2>&1 || true
      fi
      break
    fi
    sleep 1
  done
) &

echo "Đang nạp mô hình và khởi động ProductMatch tại ${URL} (lần đầu mất khoảng 15-30 giây trên CPU)..."
exec "$UVICORN" app:app --host "$HOST" --port "$PORT"
