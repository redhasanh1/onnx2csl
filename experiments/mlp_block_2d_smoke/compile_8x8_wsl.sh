#!/usr/bin/env bash
# Day 16-4: measure cycle count at intermediate 8x8 grid (64 PEs).
# 32x32 simfab was too slow on this dev box; 8x8 is the largest tractable
# shape that exercises both row + col reductions across non-trivial grid.
set -euo pipefail
WIN="/mnt/c/Documents In C local/project1"

# H must be divisible by P_row, I by P_col.
# Pick H=64 I=128 B=4 P_row=8 P_col=8 -> H_per_pe=8 I_per_pe=16.
# Per-PE storage stays small so we don't risk OOM at the bigger comm grid.
H=64
I=128
B=4
P_ROW=8
P_COL=8
H_PER_PE=$((H / P_ROW))
I_PER_PE=$((I / P_COL))
FABRIC_X=$((P_COL + 7))
FABRIC_Y=$((P_ROW + 2))
DEST=/tmp/d16_mlp_2d_8x8

rm -rf "$DEST"; mkdir -p "$DEST"
cp "$WIN/onnx2csl/kernels/mlp_block_2d_f16.csl"        "$DEST/pe_program.csl"
cp "$WIN/onnx2csl/kernels/mlp_block_2d_f16_layout.csl" "$DEST/layout.csl"
cp "$WIN/experiments/mlp_block_2d_smoke/run_smoke.py"  "$DEST/run_smoke.py"
cd "$DEST"

echo "[compile] H=$H I=$I B=$B P_row=$P_ROW P_col=$P_COL  fabric=${FABRIC_X},${FABRIC_Y}"
timeout 240 cslc layout.csl \
  --params=HIDDEN:${H},INTER:${I},H_per_pe:${H_PER_PE},I_per_pe:${I_PER_PE},B:${B},P_row:${P_ROW},P_col:${P_COL} \
  --memcpy --channels=1 --arch=wse2 \
  --fabric-dims=${FABRIC_X},${FABRIC_Y} --fabric-offsets=4,1 \
  -o out 2>&1 | tail -5

echo ""
echo "[run] 8x8 smoke"
timeout 300 cs_python run_smoke.py --H $H --I $I --B $B --P_row $P_ROW --P_col $P_COL --bindir out 2>&1 | tail -15
