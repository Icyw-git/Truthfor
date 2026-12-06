#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${FAL_REPO:-$ROOT/third_party/FALdetector}"
HF_BASE="${FAL_HF_BASE:-https://huggingface.co/radames/FALdetector/resolve/main}"

if [[ ! -f "$DEST/networks/drn_seg.py" ]]; then
  mkdir -p "$(dirname "$DEST")"
  if [[ -d "$DEST" ]]; then
    git -C "$DEST" pull --ff-only
  else
    git clone --depth 1 https://github.com/PeterWang512/FALdetector.git "$DEST"
  fi
fi

mkdir -p "$DEST/weights"
for name in global local; do
  target="$DEST/weights/$name.pth"
  if [[ -s "$target" ]]; then
    echo "skip $target"
    continue
  fi
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -x8 -s8 -k1M --file-allocation=none \
      --dir="$DEST/weights" --out="$name.pth" \
      --console-log-level=warn --summary-interval=10 "$HF_BASE/$name.pth"
  else
    curl -L --retry 3 --continue-at - "$HF_BASE/$name.pth" -o "$target"
  fi
done

python - "$DEST/weights/global.pth" <<'PY'
import sys

import torch

state = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
tensors = state.get("model", state)
assert any(key.startswith("base.") for key in tensors), "unexpected FALdetector checkpoint"
print(f"ok: {sys.argv[1]}")
PY
