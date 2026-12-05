#!/usr/bin/env bash
# Stage both build dirs to WSL /tmp, compile each layer kernel, run
# the wall-time measurement.
set -euo pipefail

WIN_PROJ="/mnt/c/Documents In C local/project1"
WORK="/tmp/d11_5_measurement"
LEGACY="$WORK/build_legacy"
FUSED="$WORK/build_fused"

rm -rf "$WORK"
mkdir -p "$WORK"
cp -r "$WIN_PROJ/experiments/ln_add_measurement/build_legacy" "$LEGACY"
cp -r "$WIN_PROJ/experiments/ln_add_measurement/build_fused"  "$FUSED"
cp    "$WIN_PROJ/experiments/ln_add_measurement/tiny_addln.onnx" "$WORK/"
cp    "$WIN_PROJ/experiments/ln_add_measurement/measure.py"      "$WORK/"
cp    "$WIN_PROJ/experiments/ln_add_measurement/build_tiny_addln_onnx.py" "$WORK/"

compile_in() {
  local d="$1"
  if [ -d "$d" ] && [ -f "$d/commands.sh" ]; then
    echo "[compile] $d"
    ( cd "$d" && timeout 240 bash commands.sh ) 2>&1 | tail -3
  fi
}

# Compile every layer dir that has commands.sh (gemm_*, layernorm_*/n*,
# fused_ln_add_*/n*).
for build in "$LEGACY" "$FUSED"; do
  echo "===== compile $build ====="
  for d in "$build"/gemm_*; do compile_in "$d"; done
  for d in "$build"/layernorm_*/n*; do compile_in "$d"; done
  for d in "$build"/fused_ln_add_*/n*; do compile_in "$d"; done
done

echo "===== run measurement ====="
cd "$WORK"
timeout 600 python3 measure.py --D 64 \
  --legacy-dir "$LEGACY" --fused-dir "$FUSED" \
  --workdir "$WORK" \
  --out-json "$WORK/result.json"
echo "===== done ====="
cat "$WORK/result.json"
# Copy result back to Windows side.
cp "$WORK/result.json" "$WIN_PROJ/benchmarks/v165_day11_5_ln_add_measurement.json"
echo "wrote: $WIN_PROJ/benchmarks/v165_day11_5_ln_add_measurement.json"
