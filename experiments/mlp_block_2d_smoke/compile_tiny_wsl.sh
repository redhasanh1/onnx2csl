#!/usr/bin/env bash
# Day 16-1: compile 2D-grid MLP at TINY shape to validate scaffolding.
# Reduces are STUBS so each PE computes its local Gemm1+ReLU+Gemm2 and
# the output reflects the local-shard-only path (will not match numpy at
# this stage — that's expected; Day 16-2/3 fix it).
set -euo pipefail
WIN="/mnt/c/Documents In C local/project1"

H=${H:-16}
I=${I:-32}
B=${B:-4}
P_ROW=${P_ROW:-2}
P_COL=${P_COL:-2}
H_PER_PE=$((H / P_ROW))
I_PER_PE=$((I / P_COL))

# fabric must be at least (P_col + 7, P_row + 1) to fit memcpy halo
FABRIC_X=$((P_COL + 7))
FABRIC_Y=$((P_ROW + 2))
DEST=/tmp/d16_mlp_2d_tiny

rm -rf "$DEST"; mkdir -p "$DEST"
cp "$WIN/onnx2csl/kernels/mlp_block_2d_f16.csl"        "$DEST/pe_program.csl"
cp "$WIN/onnx2csl/kernels/mlp_block_2d_f16_layout.csl" "$DEST/layout.csl"
cd "$DEST"

echo "[compile] H=$H I=$I B=$B P_row=$P_ROW P_col=$P_COL  H_per_pe=$H_PER_PE I_per_pe=$I_PER_PE fabric=${FABRIC_X},${FABRIC_Y}"
timeout 240 cslc layout.csl \
  --params=HIDDEN:${H},INTER:${I},H_per_pe:${H_PER_PE},I_per_pe:${I_PER_PE},B:${B},P_row:${P_ROW},P_col:${P_COL} \
  --memcpy --channels=1 --arch=wse2 \
  --fabric-dims=${FABRIC_X},${FABRIC_Y} --fabric-offsets=4,1 \
  -o out 2>&1 | tail -15
