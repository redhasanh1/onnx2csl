#!/usr/bin/env bash
# Day 18-1: compile gather_multi_f16 at tiny shape (V=64 D=32 N=8 P_col=4).
set -euo pipefail
WIN="/mnt/c/Documents In C local/project1"
V=${V:-64}
D=${D:-32}
N=${N:-8}
P_COL=${P_COL:-4}
V_PER_PE=$((V / P_COL))
FABRIC_X=$((P_COL + 7))
DEST=/tmp/d18_gather_multi_tiny

rm -rf "$DEST"; mkdir -p "$DEST"
cp "$WIN/onnx2csl/kernels/gather_multi_f16.csl"        "$DEST/pe_program.csl"
cp "$WIN/onnx2csl/kernels/gather_multi_f16_layout.csl" "$DEST/layout.csl"
cd "$DEST"

echo "[compile] V=$V D=$D N=$N P_col=$P_COL V_per_pe=$V_PER_PE fabric=${FABRIC_X},3"
timeout 240 cslc layout.csl \
  --params=V:${V},D:${D},N:${N},V_per_pe:${V_PER_PE},P_col:${P_COL} \
  --memcpy --channels=1 --arch=wse2 \
  --fabric-dims=${FABRIC_X},3 --fabric-offsets=4,1 \
  -o out 2>&1 | tail -10
