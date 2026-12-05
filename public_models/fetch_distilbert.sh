#!/usr/bin/env bash
# Fetch DistilBERT (uncased, masked-LM head) from HuggingFace's
# Xenova mirror. Then run onnx-simplifier with a fixed seq_len so
# all dynamic shape compute folds to constants — that's what our
# transpiler parses.
# Original: 256 MB; simplified: ~256 MB.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
URL="https://huggingface.co/Xenova/distilbert-base-uncased/resolve/main/onnx/model.onnx"
RAW="$HERE/distilbert.onnx"
SIMP="$HERE/distilbert_simp.onnx"
if [ ! -f "$RAW" ]; then
  curl -L --fail -o "$RAW" "$URL"
fi
SEQ_LEN="${1:-16}"
python -c "
import onnxsim, onnx
m = onnx.load('$RAW')
m, ok = onnxsim.simplify(m, overwrite_input_shapes={'input_ids': [1, $SEQ_LEN], 'attention_mask': [1, $SEQ_LEN]})
assert ok
onnx.save(m, '$SIMP')
print('simplified to seq_len=$SEQ_LEN ->', '$SIMP')
"
echo "wrote $RAW ($(du -h "$RAW" | cut -f1))"
echo "wrote $SIMP ($(du -h "$SIMP" | cut -f1))"
