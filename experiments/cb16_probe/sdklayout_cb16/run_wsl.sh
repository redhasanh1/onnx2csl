#!/usr/bin/env bash
set -euo pipefail
WIN="/mnt/c/Documents In C local/project1"
DEST="/tmp/cb16_sdklayout_probe"
rm -rf "$DEST"; mkdir -p "$DEST"
cp "$WIN/experiments/cb16_probe/sdklayout_cb16/gv.csl"   "$DEST/gv.csl"
cp "$WIN/experiments/cb16_probe/sdklayout_cb16/probe.py" "$DEST/probe.py"
cd "$DEST"
echo "[run cb16 SdkLayout probe]"
timeout 240 cs_python probe.py 2>&1 | tail -25
