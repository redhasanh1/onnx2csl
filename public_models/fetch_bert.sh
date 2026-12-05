#!/usr/bin/env bash
# Fetch BERT-base-uncased (masked-LM head) from HuggingFace.
# Then run onnx-simplifier with a fixed seq_len so all dynamic shape
# compute folds to constants — that's what our transpiler parses.
# Original: ~430 MB; simplified: ~430 MB.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
URL="https://huggingface.co/Xenova/bert-base-uncased/resolve/main/onnx/model.onnx"
RAW="$HERE/bert.onnx"
SIMP="$HERE/bert_simp.onnx"
if [ ! -f "$RAW" ]; then
  curl -L --fail -o "$RAW" "$URL"
fi
SEQ_LEN="${1:-16}"
python -c "
import onnxsim, onnx
m = onnx.load('$RAW')
m, ok = onnxsim.simplify(m, overwrite_input_shapes={'input_ids': [1, $SEQ_LEN], 'attention_mask': [1, $SEQ_LEN], 'token_type_ids': [1, $SEQ_LEN]})
assert ok
onnx.save(m, '$SIMP')
print('simplified to seq_len=$SEQ_LEN ->', '$SIMP')
"
echo "wrote $RAW ($(du -h "$RAW" | cut -f1))"
echo "wrote $SIMP ($(du -h "$SIMP" | cut -f1))"
