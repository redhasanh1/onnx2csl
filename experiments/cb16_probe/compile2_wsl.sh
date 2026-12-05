#!/usr/bin/env bash
set -euo pipefail
WIN="/mnt/c/Documents In C local/project1"
DEST="/tmp/cb16_probe2"
rm -rf "$DEST"; mkdir -p "$DEST"
cp "$WIN/experiments/cb16_probe/probe2_arith.csl"  "$DEST/pe_program.csl"
cp "$WIN/experiments/cb16_probe/probe2_layout.csl" "$DEST/layout.csl"
cd "$DEST"
echo "[probe2 cb16 arith compile]"
timeout 120 cslc layout.csl --memcpy --channels=1 --arch=wse2 \
  --fabric-dims=8,3 --fabric-offsets=4,1 -o out 2>&1 | tail -25
