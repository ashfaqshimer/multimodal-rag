#!/usr/bin/env bash
# Local development: start Qdrant, the API (:8000) and the UI (:3000) together.
# Ctrl+C stops the API and UI; Qdrant keeps running (stop it with `docker compose down`).
# Assumes one-time setup from README.md "Run" is done (venv, .env, index built).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# venv layout differs: Windows uses Scripts/, macOS/Linux use bin/
if [ -x "$ROOT/rag/.venv/Scripts/python" ]; then
  PY="$ROOT/rag/.venv/Scripts/python"
elif [ -x "$ROOT/rag/.venv/bin/python" ]; then
  PY="$ROOT/rag/.venv/bin/python"
else
  echo "No Python venv at rag/.venv. Do the setup in README.md first." >&2
  exit 1
fi

[ -f "$ROOT/rag/.env" ] || { echo "Missing rag/.env (copy rag/.env.example and add keys)." >&2; exit 1; }
[ -f "$ROOT/web/.env.local" ] || cp "$ROOT/web/.env.example" "$ROOT/web/.env.local"
[ -d "$ROOT/web/node_modules" ] || (cd "$ROOT/web" && npm install)

for port in 8000 3000; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "Port $port is already in use (is the app already running?). Stop that process first." >&2
    exit 1
  fi
done

echo "==> Qdrant"
docker compose -f "$ROOT/docker-compose.yml" up -d

PIDS=()
stop_all() {
  echo
  echo "==> Stopping API and UI"
  for pid in "${PIDS[@]}"; do
    # On Git Bash, kill the whole Windows process tree (npm -> node children)
    if [ -r "/proc/$pid/winpid" ]; then
      taskkill //F //T //PID "$(cat "/proc/$pid/winpid")" >/dev/null 2>&1 || true
    else
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}
trap stop_all EXIT
trap 'exit 130' INT TERM

echo "==> API  http://localhost:8000  (health: /health)"
(cd "$ROOT/rag" && exec "$PY" -m uvicorn app.server:app --port 8000 --reload) &
PIDS+=($!)

echo "==> UI   http://localhost:3000"
(cd "$ROOT/web" && exec npm run dev) &
PIDS+=($!)

echo "==> Running. Press Ctrl+C to stop."
# Exit (and clean up the other one) as soon as either process dies
wait -n
