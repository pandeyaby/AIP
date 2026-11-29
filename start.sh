#!/bin/bash
# AI Industrial Revolution Portfolio — Start Server
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8765}"
echo "🤖 AI Industrial Revolution Portfolio"
echo "   http://localhost:${PORT}"
echo ""

if [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="python3"
else
  echo "Error: python3 not found. Create a venv with: python3 -m venv .venv" >&2
  exit 1
fi

exec "$PYTHON" app.py
