#!/usr/bin/env bash
# v1.62 Day 2: validate rect SUMMA kernel at SQUARE grids 2x2, 4x4.
# Non-square configurations skip until Day 3 (algorithm redesign).

set -eu
SRC="/mnt/c/Documents In C local/project1"
OUT="${OUT:-/tmp/summa_rect_d2}"
RES="${OUT}/results"
mkdir -p "${OUT}" "${RES}"
cp "${SRC}/onnx2csl/kernels/summa_gemm_f16_rect.csl"        "${OUT}/pe_program.csl"
cp "${SRC}/onnx2csl/kernels/summa_gemm_f16_rect_layout.csl" "${OUT}/layout.csl"
cp "${SRC}/experiments/summa_rect_smoke/run_smoke.py"       "${OUT}/run_smoke.py"
cd "${OUT}"

# Configs: (P_row, P_col, Mt, Kt, Nt, fabric_w, fabric_h)
declare -a CONFIGS=(
  "2 2 8 8 8 9 4"
  "4 4 8 8 8 11 6"
)

for CFG in "${CONFIGS[@]}"; do
  read -r Pr Pc Mt Kt Nt FW FH <<< "$CFG"
  TAG="${Pr}x${Pc}_${Mt}_${Kt}_${Nt}"
  BUILD="build_${TAG}"
  RESULT="${RES}/${TAG}.json"
  rm -rf "${BUILD}"
  echo
  echo "=== P_row=${Pr} P_col=${Pc} Mt=${Mt} Kt=${Kt} Nt=${Nt} (fabric ${FW}x${FH}) ==="
  timeout 240 cslc layout.csl \
      --params=P_row:${Pr},P_col:${Pc},Mt:${Mt},Kt:${Kt},Nt:${Nt} \
      --memcpy --channels=1 --arch=wse2 \
      --fabric-dims=${FW},${FH} --fabric-offsets=4,1 \
      -o "${BUILD}" \
    || { echo "  compile FAILED at ${TAG}"; pkill -f cslc || true; continue; }
  timeout 240 cs_python run_smoke.py \
      --P_row ${Pr} --P_col ${Pc} --Mt ${Mt} --Kt ${Kt} --Nt ${Nt} \
      --bindir "${BUILD}" --out-json "${RESULT}" --allow-square-only \
    || { echo "  run FAILED at ${TAG}"; pkill -f cs_python || true; continue; }
  pkill -f cs_python || true
  sleep 1
done

echo
echo "=== Day 2 sweep complete. results in ${RES}/ ==="
ls -la "${RES}"
