#!/usr/bin/env bash
# Compile ln_add_f16 under WSL/apptainer for simfab.
set -euo pipefail

WIN_PROJ="/mnt/c/Documents In C local/project1"
N="${N:-4}"
D="${D:-128}"
EPS_BITS="${EPS_BITS:-925353900}"   # bit pattern for f32(1e-5)
DEST="${DEST:-/tmp/d11_lnadd}"

# Fabric must be (N + 7, 3) for the N-PE strip per the layernorm_f16
# smoke pattern (memcpy adds ~7 PE halo).
FABRIC_X=$((N + 7))

rm -rf "$DEST"
mkdir -p "$DEST"
cp "$WIN_PROJ/onnx2csl/kernels/ln_add_f16.csl"        "$DEST/pe_program.csl"
cp "$WIN_PROJ/onnx2csl/kernels/ln_add_f16_layout.csl" "$DEST/layout.csl"
cp "$WIN_PROJ/experiments/ln_add_f16_smoke/run_smoke.py" "$DEST/run_smoke.py"

cd "$DEST"
echo "[compile] N=$N D=$D fabric=${FABRIC_X},3"
timeout 240 cslc layout.csl \
  --params=N:${N},D:${D},eps_bits:${EPS_BITS} \
  --memcpy --channels=1 --arch=wse2 \
  --fabric-dims=${FABRIC_X},3 --fabric-offsets=4,1 \
  -o out
echo "[compile] OK"
