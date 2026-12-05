#!/usr/bin/env bash
# Baseline: layernorm_f16 alone at same shape as ln_add_f16 for delta.
set -euo pipefail

WIN_PROJ="/mnt/c/Documents In C local/project1"
N="${N:-4}"
D="${D:-128}"
DEST="${DEST:-/tmp/d11_lnbase}"
FABRIC_X=$((N + 7))

rm -rf "$DEST"
mkdir -p "$DEST"
cp "$WIN_PROJ/onnx2csl/kernels/layernorm_f16.csl"        "$DEST/pe_program.csl"
cp "$WIN_PROJ/onnx2csl/kernels/layernorm_f16_layout.csl" "$DEST/layout.csl"
cp "$WIN_PROJ/experiments/layernorm_f16_smoke/run_smoke.py" "$DEST/run_smoke.py"
cd "$DEST"

echo "[compile] LN baseline N=$N D=$D fabric=${FABRIC_X},3"
timeout 240 cslc layout.csl \
  --params=N:${N},D:${D},eps_bits:925353900 \
  --memcpy --channels=1 --arch=wse2 \
  --fabric-dims=${FABRIC_X},3 --fabric-offsets=4,1 \
  -o out 2>&1 | grep -E "Compilation|FATAL|error" | head -3

echo "[run] LN baseline"
timeout 120 cs_python run_smoke.py --N $N --D $D --bindir out --out-json "$DEST/result.json"
echo "[result]"
cat "$DEST/result.json"
