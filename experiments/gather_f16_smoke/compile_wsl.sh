#!/usr/bin/env bash
set -euo pipefail

WIN_PROJ="/mnt/c/Documents In C local/project1"
V="${V:-128}"
D="${D:-64}"
N="${N:-16}"
DEST="${DEST:-/tmp/d12_gather}"

rm -rf "$DEST"
mkdir -p "$DEST"
cp "$WIN_PROJ/onnx2csl/kernels/gather_f16.csl"        "$DEST/pe_program.csl"
cp "$WIN_PROJ/onnx2csl/kernels/gather_f16_layout.csl" "$DEST/layout.csl"
cp "$WIN_PROJ/experiments/gather_f16_smoke/run_smoke.py" "$DEST/run_smoke.py"
cd "$DEST"

echo "[compile] V=$V D=$D N=$N"
timeout 240 cslc layout.csl \
  --params=V:${V},D:${D},N:${N} \
  --memcpy --channels=1 --arch=wse2 \
  --fabric-dims=8,3 --fabric-offsets=4,1 \
  -o out 2>&1 | grep -E "Compilation|FATAL|error" | head -5

echo "[run]"
timeout 120 cs_python run_smoke.py --V $V --D $D --N $N --bindir out --out-json "$DEST/result.json"
echo "[result]"
cat "$DEST/result.json"
