#!/usr/bin/env bash
# Fetch SmolLM-135M from HuggingFace (KV-cache-merged decoder export).
# Then run onnx-simplifier with past_seq_len=0 + fixed input seq_len so
# the autoregressive decoding-step graph collapses into a prefill graph
# we can parse statically. ~514MB raw, ~1.9k nodes after simp.
#
# Note: the simplified graph still contains ScatterND in attention-mask
# construction, which our parser doesn't yet handle — full bit-exact
# verification through the transpiler is pending. The synthetic
# `tiny_rmsnorm` test (examples/) covers the RMSNorm pattern itself.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
URL="https://huggingface.co/HuggingFaceTB/SmolLM-135M/resolve/main/onnx/model.onnx"
RAW="$HERE/smollm.onnx"
SIMP="$HERE/smollm_simp.onnx"
if [ ! -f "$RAW" ]; then
  curl -L --fail -o "$RAW" "$URL"
fi
SEQ_LEN="${1:-16}"
python -c "
import onnxsim, onnx
m = onnx.load('$RAW')
overrides = {
    'input_ids': [1, $SEQ_LEN],
    'attention_mask': [1, $SEQ_LEN],
    'position_ids': [1, $SEQ_LEN],
}
# SmolLM-135M: 30 layers, n_kv_heads=3, head_dim=64
for i in range(30):
    overrides[f'past_key_values.{i}.key']   = [1, 3, 0, 64]
    overrides[f'past_key_values.{i}.value'] = [1, 3, 0, 64]
m, ok = onnxsim.simplify(m, overwrite_input_shapes=overrides)
assert ok
onnx.save(m, '$SIMP')
print('simplified to seq_len=$SEQ_LEN, past_seq_len=0 ->', '$SIMP')
"
echo "wrote $RAW ($(du -h "$RAW" | cut -f1))"
echo "wrote $SIMP ($(du -h "$SIMP" | cut -f1))"
