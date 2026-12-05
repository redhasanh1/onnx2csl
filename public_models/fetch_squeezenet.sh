#!/usr/bin/env bash
# Fetch SqueezeNet 1.1 (opset 7) from the public ONNX Model Zoo.
# 4.7 MB; not tracked in git.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
URL="https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx"
OUT="$HERE/squeezenet1.1-7.onnx"
if [ -f "$OUT" ]; then
  echo "already have $OUT"
  exit 0
fi
curl -L --fail -o "$OUT" "$URL"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
