#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export UV_CACHE_DIR="$ROOT/.uv-cache"
export TORCH_HOME="$ROOT/models/torch"

CONFIG="${1:-configs/detector_v1_pilot.yaml}"
test -f "$CONFIG" || { echo "Missing $CONFIG. Run truthfor.training.preflight first." >&2; exit 1; }

if command -v tmux >/dev/null; then
  mkdir -p runs
  if [[ -n "${TRACKING:-}" ]]; then
    exec tmux new-session -s truthfor-pilot ".venv/bin/python -m truthfor.training.train --config '$CONFIG' --device cuda --tracking '$TRACKING' 2>&1 | tee runs/pilot.log"
  fi
  exec tmux new-session -s truthfor-pilot ".venv/bin/python -m truthfor.training.train --config '$CONFIG' --device cuda 2>&1 | tee runs/pilot.log"
fi

mkdir -p runs
if [[ -n "${TRACKING:-}" ]]; then
  set -- --tracking "$TRACKING"
else
  set --
fi
exec .venv/bin/python -m truthfor.training.train --config "$CONFIG" --device cuda "$@" 2>&1 | tee runs/pilot.log
