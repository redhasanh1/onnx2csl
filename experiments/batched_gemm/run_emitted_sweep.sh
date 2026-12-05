#!/usr/bin/env bash
# v1.70 Day 5b: drive emit_cnn-generated wafer-parallel build dirs at
# varying batch_size. Each B value gets its OWN emit (different fabric
# height) and its own run. Total inputs N fixed across the sweep so we
# can compare throughput.
#
# Expects emitted build dirs at /tmp/day5_sweep/B{B}/ (caller stages
# them; this script doesn't emit — it only compiles + runs).
#
# Usage (from WSL):
#   bash /mnt/c/.../experiments/batched_gemm/run_emitted_sweep.sh

set -eu

SWEEP_ROOT="${SWEEP_ROOT:-/tmp/day5_sweep}"
RUNNER="${RUNNER:-/mnt/c/Documents In C local/project1/experiments/batched_gemm/run_emitted_dir.py}"
N_TOTAL="${N_TOTAL:-32}"
RESULTS="${SWEEP_ROOT}/results"
mkdir -p "${RESULTS}"

for B in 2 4 8 16; do
  DIR="${SWEEP_ROOT}/B${B}"
  if [ ! -d "${DIR}" ]; then
    echo "  skipping B=${B}: ${DIR} missing (caller should have staged it)"
    continue
  fi
  echo
  echo "=== B=${B}  build dir ${DIR} ==="
  cd "${DIR}"
  rm -rf out
  echo "  compiling..."
  timeout 300 bash commands.sh \
    || { echo "  compile FAILED at B=${B}"; pkill -f cslc || true; continue; }
  echo "  running N=${N_TOTAL}..."
  RESULT="${RESULTS}/B${B}.json"
  cp "${RUNNER}" "${DIR}/run_emitted_dir.py"
  timeout 300 cs_python run_emitted_dir.py \
       --bindir "${DIR}" --N "${N_TOTAL}" \
       --json-out "${RESULT}" \
    || { echo "  run FAILED at B=${B}"; pkill -f cs_python || true; continue; }
  pkill -f cs_python || true
  sleep 1
done

echo
echo "=== Day 5b sweep complete. results in ${RESULTS}/ ==="
ls -la "${RESULTS}"
