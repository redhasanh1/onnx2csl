#!/usr/bin/env bash
# v1.65 Day 16 probe: does the existing mlp_block_multi_f16 1D-sharded
# kernel compile at DistilBERT FFN shape with high width?
set -euo pipefail
WIN="/mnt/c/Documents In C local/project1"

# DistilBERT FFN: HIDDEN=768, INTER=3072
HIDDEN=768
INTER=3072
WIDTH=${WIDTH:-256}
M_PER_PE=$((INTER / WIDTH))
M2_PER_PE=$((HIDDEN / WIDTH))
FABRIC_X=$((WIDTH + 7))
DEST=/tmp/d16_mlp_multi_distilbert

rm -rf "$DEST"; mkdir -p "$DEST"
cp "$WIN/onnx2csl/kernels/mlp_block_multi_f16.csl"        "$DEST/pe_program.csl"
cp "$WIN/onnx2csl/kernels/mlp_block_multi_f16_layout.csl" "$DEST/layout.csl"
cd "$DEST"

echo "[compile] WIDTH=$WIDTH HIDDEN=$HIDDEN INTER=$INTER M_per_pe=$M_PER_PE M2_per_pe=$M2_PER_PE fabric=${FABRIC_X},3"
timeout 360 cslc layout.csl \
  --params=HIDDEN:${HIDDEN},INTER:${INTER},M_per_pe:${M_PER_PE},M2_per_pe:${M2_PER_PE},width:${WIDTH} \
  --memcpy --channels=1 --arch=wse2 \
  --fabric-dims=${FABRIC_X},3 --fabric-offsets=4,1 \
  -o out 2>&1 | tail -15
