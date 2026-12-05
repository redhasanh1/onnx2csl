#!/usr/bin/env bash
# v1.70 Day 4: 2-Gemm chain per slice, sweep B in {1,2,4,8} at FIXED
# square shape (K = M for chain composition). Reuses the existing
# pe_program_batched_gemm.csl kernel; the chain happens at the host
# level via two launches per inference.

set -eu

SRC="/mnt/c/Documents In C local/project1/experiments/batched_gemm"
OUT_DIR="${OUT_DIR:-/tmp/batched_gemm_chain2}"
RESULTS="${OUT_DIR}/results"
mkdir -p "${OUT_DIR}" "${RESULTS}"
cd "${OUT_DIR}"
cp "${SRC}/layout.csl" "${SRC}/pe_program.csl" "${SRC}/run_chain2.py" .

# Square shape K=M=64 (W=2 -> M_per_pe=32). Per-PE storage ~4.2 KB.
WIDTH=2
MP=32
K=64           # = M_per_pe * width = M, required for chain composition
FABRIC_X=9     # WIDTH + 7 halo

for B in 1 2 4 8; do
  FABRIC_Y=$((B + 2))
  BUILD="build_B${B}"
  RESULT="${RESULTS}/B${B}.json"
  rm -rf "${BUILD}"

  echo
  echo "=== B=${B}  fabric=${FABRIC_X}x${FABRIC_Y}  M_per_pe=${MP}  K=M=${K} (square)  width=${WIDTH} ==="

  echo "  compiling..."
  timeout 300 cslc layout.csl \
      --params=batch_size:${B},width:${WIDTH},M_per_pe:${MP},K:${K} \
      --memcpy --channels=1 --arch=wse2 \
      --fabric-dims=${FABRIC_X},${FABRIC_Y} --fabric-offsets=4,1 \
      -o "${BUILD}" \
    || { echo "  compile FAILED at B=${B}"; pkill -f cs_python || true; pkill -f cslc || true; exit 1; }

  echo "  running chain2..."
  timeout 300 cs_python run_chain2.py \
      --batch-size ${B} --width ${WIDTH} \
      --M_per_pe ${MP} --K ${K} \
      --bindir "${BUILD}" \
      --json-out "${RESULT}" \
    || { echo "  run FAILED at B=${B}"; pkill -f cs_python || true; exit 1; }

  pkill -f cs_python || true
  sleep 1
done

echo
echo "=== chain2 sweep complete. results in ${RESULTS}/ ==="
ls -la "${RESULTS}"
