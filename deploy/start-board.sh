#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${LOCALDRAW_PYTHON:-}" ]]; then
  PY="$LOCALDRAW_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif [[ -x /opt/ComfyUI/venv/bin/python ]]; then
  PY=/opt/ComfyUI/venv/bin/python
else
  PY="$(command -v python3)"
fi

export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-LAZY}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export LOCALDRAW_HOST="${LOCALDRAW_HOST:-0.0.0.0}"
export LOCALDRAW_PORT="${LOCALDRAW_PORT:-18257}"
export LOCALDRAW_VAE_MODE="${LOCALDRAW_VAE_MODE:-auto}"
export LOCALDRAW_MIN_FREE_GIB="${LOCALDRAW_MIN_FREE_GIB:-2.2}"

exec "$PY" -Bu "$ROOT/core/server.py" "$@"
