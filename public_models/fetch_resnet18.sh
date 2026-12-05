#!/usr/bin/env bash
# Fetch ResNet-18 v1.7 from the public ONNX Model Zoo.
# 46.8 MB; not tracked in git.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
URL="https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet18-v1-7.onnx"
OUT="$HERE/resnet18-v1-7.onnx"
if [ -f "$OUT" ]; then
  echo "already have $OUT"
  exit 0
fi
curl -L --fail -o "$OUT" "$URL"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
