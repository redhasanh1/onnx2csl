#!/usr/bin/env bash
# v1.70 Day 3: sweep batch_size in {1,2,4,8} at FIXED compute shape
# (M_per_pe, K, width all held constant). Run under WSL Ubuntu because
# apptainer can't handle Windows paths with spaces.
#
# Usage (from WSL bash):
#   cd /tmp && rm -rf batched_gemm_sweep && mkdir batched_gemm_sweep
#   cd batched_gemm_sweep
#   bash /mnt/c/Documents\ In\ C\ local/project1/experiments/batched_gemm/run_sweep_in_wsl.sh

set -eu

SRC="/mnt/c/Documents In C local/project1/experiments/batched_gemm"
OUT_DIR="${OUT_DIR:-/tmp/batched_gemm_sweep}"
RESULTS="${OUT_DIR}/results"
mkdir -p "${OUT_DIR}" "${RESULTS}"
cd "${OUT_DIR}"
cp "${SRC}/layout.csl" "${SRC}/pe_program.csl" "${SRC}/run_smoke.py" .

# Compute shape: matches v1.49 matmul_f16 small-shape feasibility window.
# M=64 K=128 W=2 -> M_per_pe=32. Per-PE storage:
#   W: 32*128*2 = 8192 B
#   b: 32*2     = 64 B
#   x: 128*2    = 256 B
#   y: 32*2     = 64 B
#   total ~8.4 KB / 48 KB -> tons of headroom even at B=8.
WIDTH=2
MP=32
K=128

# fabric: width must be >= WIDTH + 7 (memcpy halo + offset), height >= B + 2.
FABRIC_X=9      # WIDTH(2) + 7 halo
# FABRIC_Y is per-B (set inside the loop).

for B in 1 2 4 8; do
  FABRIC_Y=$((B + 2))
  BUILD="build_B${B}"
  RESULT="${RESULTS}/B${B}.json"
  rm -rf "${BUILD}"

  echo
  echo "=== B=${B}  fabric=${FABRIC_X}x${FABRIC_Y}  M_per_pe=${MP}  K=${K}  width=${WIDTH} ==="

  echo "  compiling..."
  timeout 300 cslc layout.csl \
      --params=batch_size:${B},width:${WIDTH},M_per_pe:${MP},K:${K} \
      --memcpy --channels=1 --arch=wse2 \
      --fabric-dims=${FABRIC_X},${FABRIC_Y} --fabric-offsets=4,1 \
      -o "${BUILD}" \
    || { echo "  compile FAILED at B=${B}"; pkill -f cs_python || true; pkill -f cslc || true; exit 1; }

  echo "  running..."
  timeout 300 cs_python run_smoke.py \
      --batch-size ${B} --width ${WIDTH} \
      --M_per_pe ${MP} --K ${K} \
      --bindir "${BUILD}" \
      --json-out "${RESULT}" \
    || { echo "  run FAILED at B=${B}"; pkill -f cs_python || true; exit 1; }

  # Apptainer hygiene per auto-memory rule: kill any cs_python zombies.
  pkill -f cs_python || true
  sleep 1
done

echo
echo "=== sweep complete. results in ${RESULTS}/ ==="
ls -la "${RESULTS}"
