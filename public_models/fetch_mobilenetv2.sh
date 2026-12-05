#!/usr/bin/env bash
# Fetch MobileNetV2 v1.0 (opset 12) from the public ONNX Model Zoo.
# 13.3 MB; not tracked in git.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
URL="https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx"
OUT="$HERE/mobilenetv2-12.onnx"
if [ -f "$OUT" ]; then
  echo "already have $OUT"
  exit 0
fi
curl -L --fail -o "$OUT" "$URL"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
