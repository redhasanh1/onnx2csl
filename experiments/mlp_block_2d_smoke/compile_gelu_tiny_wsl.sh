#!/usr/bin/env bash
# Day 18 #1c Phase 2: compile 2D-grid MLP with GELU at tiny shape.
set -euo pipefail
WIN="/mnt/c/Documents In C local/project1"

H=${H:-16}
I=${I:-32}
B=${B:-4}
P_ROW=${P_ROW:-2}
P_COL=${P_COL:-2}
H_PER_PE=$((H / P_ROW))
I_PER_PE=$((I / P_COL))
FABRIC_X=$((P_COL + 7))
FABRIC_Y=$((P_ROW + 2))
DEST=/tmp/d18_mlp_2d_gelu_tiny

# Day 10 polynomial coefficient bits (from cnn_emitter._gelu_coeff_bits)
Q0=1061961879
Q1=3188192363
Q2=1017172652
Q3=3138365315
Q4=960060539
Q5=3072321092
Q6=883021198
Q7=2978959616

rm -rf "$DEST"; mkdir -p "$DEST"
cp "$WIN/onnx2csl/kernels/mlp_block_2d_f16_gelu.csl"        "$DEST/pe_program.csl"
cp "$WIN/onnx2csl/kernels/mlp_block_2d_f16_gelu_layout.csl" "$DEST/layout.csl"
cd "$DEST"

echo "[compile] GELU variant at H=$H I=$I B=$B grid=${P_ROW}x${P_COL}"
timeout 240 cslc layout.csl \
  --params=HIDDEN:${H},INTER:${I},H_per_pe:${H_PER_PE},I_per_pe:${I_PER_PE},B:${B},P_row:${P_ROW},P_col:${P_COL},q0_bits:${Q0},q1_bits:${Q1},q2_bits:${Q2},q3_bits:${Q3},q4_bits:${Q4},q5_bits:${Q5},q6_bits:${Q6},q7_bits:${Q7} \
  --memcpy --channels=1 --arch=wse2 \
  --fabric-dims=${FABRIC_X},${FABRIC_Y} --fabric-offsets=4,1 \
  -o out 2>&1 | tail -10
