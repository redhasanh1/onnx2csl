#!/usr/bin/env bash
# Day 16-4: compile + run 2D-grid MLP at DistilBERT FFN shape.
set -euo pipefail
WIN="/mnt/c/Documents In C local/project1"

H=768
I=3072
B=16
P_ROW=32
P_COL=32
H_PER_PE=$((H / P_ROW))   # 48
I_PER_PE=$((I / P_COL))   # 96
FABRIC_X=$((P_COL + 7))   # 39
FABRIC_Y=$((P_ROW + 2))   # 18
DEST=/tmp/d16_mlp_2d_distilbert

rm -rf "$DEST"; mkdir -p "$DEST"
cp "$WIN/onnx2csl/kernels/mlp_block_2d_f16.csl"        "$DEST/pe_program.csl"
cp "$WIN/onnx2csl/kernels/mlp_block_2d_f16_layout.csl" "$DEST/layout.csl"
cp "$WIN/experiments/mlp_block_2d_smoke/run_smoke.py"  "$DEST/run_smoke.py"
cd "$DEST"

echo "[compile] H=$H I=$I B=$B P_row=$P_ROW P_col=$P_COL  H_per_pe=$H_PER_PE I_per_pe=$I_PER_PE fabric=${FABRIC_X},${FABRIC_Y}"
timeout 360 cslc layout.csl \
  --params=HIDDEN:${H},INTER:${I},H_per_pe:${H_PER_PE},I_per_pe:${I_PER_PE},B:${B},P_row:${P_ROW},P_col:${P_COL} \
  --memcpy --channels=1 --arch=wse2 \
  --fabric-dims=${FABRIC_X},${FABRIC_Y} --fabric-offsets=4,1 \
  -o out 2>&1 | tail -20

echo ""
echo "[run] DistilBERT-shape smoke"
timeout 1200 cs_python run_smoke.py --H $H --I $I --B $B --P_row $P_ROW --P_col $P_COL --bindir out 2>&1 | tail -10
