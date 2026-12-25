#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
VENV_PY="./engine/ComfyUI/.venv/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Free, Local & Uncensored AI Studio engine is not installed yet!"
  echo "Run ./install.sh first (or follow the manual steps in README.md)."
  exit 1
fi

exec "$VENV_PY" app/server.py --open-browser "$@"
