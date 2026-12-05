#!/usr/bin/env bash
# Fetch GPT-2 small (decoder-only LM) from HuggingFace's Xenova mirror.
# 499 MB raw. Then onnx-simplifier with a fixed seq_len + 200 iter
# fixed-point (default 50 isn't enough — causal-mask Slice doesn't fold).
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
URL="https://huggingface.co/Xenova/gpt2/resolve/main/onnx/decoder_model.onnx"
RAW="$HERE/gpt2.onnx"
SIMP="$HERE/gpt2_simp.onnx"
if [ ! -f "$RAW" ]; then
  curl -L --fail -o "$RAW" "$URL"
fi
SEQ_LEN="${1:-16}"
ONNXSIM_FIXED_POINT_ITERS=200 python -c "
import os; os.environ['ONNXSIM_FIXED_POINT_ITERS'] = '200'
import onnxsim, onnx
m = onnx.load('$RAW')
m, ok = onnxsim.simplify(m, overwrite_input_shapes={'input_ids': [1, $SEQ_LEN], 'attention_mask': [1, $SEQ_LEN]})
assert ok
onnx.save(m, '$SIMP')
print('simplified to seq_len=$SEQ_LEN ->', '$SIMP')
"
echo "wrote $RAW ($(du -h "$RAW" | cut -f1))"
echo "wrote $SIMP ($(du -h "$SIMP" | cut -f1))"
