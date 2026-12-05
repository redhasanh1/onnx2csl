#!/usr/bin/env bash
set -euo pipefail
WIN="/mnt/c/Documents In C local/project1"
DEST=/tmp/d16_mlp_2d_tiny
cp "$WIN/experiments/mlp_block_2d_smoke/run_smoke.py" "$DEST/run_smoke.py"
cd "$DEST"
echo "[run] Day 16-1 stub smoke"
timeout 180 cs_python run_smoke.py --H 16 --I 32 --B 4 --P_row 2 --P_col 2 --bindir out 2>&1 | tail -10
