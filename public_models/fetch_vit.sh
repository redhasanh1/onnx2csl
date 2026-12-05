#!/usr/bin/env bash
# Fetch ViT-Base/16 (image classifier) from HuggingFace's Xenova
# mirror. 347 MB raw. Then onnx-simplifier with fixed input
# [1, 3, 224, 224]; the default 50-iter limit is enough.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
URL="https://huggingface.co/Xenova/vit-base-patch16-224/resolve/main/onnx/model.onnx"
RAW="$HERE/vit.onnx"
SIMP="$HERE/vit_simp.onnx"
if [ ! -f "$RAW" ]; then
  curl -L --fail -o "$RAW" "$URL"
fi
ONNXSIM_FIXED_POINT_ITERS=200 python -c "
import os; os.environ['ONNXSIM_FIXED_POINT_ITERS'] = '200'
import onnxsim, onnx
m = onnx.load('$RAW')
m, ok = onnxsim.simplify(m, overwrite_input_shapes={'pixel_values': [1, 3, 224, 224]})
assert ok
onnx.save(m, '$SIMP')
print('simplified -> $SIMP')
"
echo "wrote $RAW ($(du -h "$RAW" | cut -f1))"
echo "wrote $SIMP ($(du -h "$SIMP" | cut -f1))"
