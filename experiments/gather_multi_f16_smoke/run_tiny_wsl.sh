#!/usr/bin/env bash
set -euo pipefail
WIN="/mnt/c/Documents In C local/project1"
DEST=/tmp/d18_gather_multi_tiny
cp "$WIN/experiments/gather_multi_f16_smoke/run_smoke.py" "$DEST/run_smoke.py"
cd "$DEST"
echo "[run] Day 18-2 smoke"
timeout 180 cs_python run_smoke.py --V 64 --D 32 --N 8 --P_col 4 --bindir out 2>&1 | tail -8
