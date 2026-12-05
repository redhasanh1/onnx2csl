# Weight Streaming (v1.65 Day 18 / #11) — design

**Status:** DESIGN DOC only. Not implemented in this commit. Documents
what the path looks like for models whose weights don't fit fabric
SRAM.

## What "weight streaming" means here

K2.6 flagged that "weight streaming" is overloaded in Cerebras
materials. There are two distinct meanings; this doc is about the
first.

**Option A — SDK memcpy streaming (host → fabric weight pipeline).**
For inference of models where the total weight count exceeds wafer
SRAM capacity at the planned shard, host pre-fetches the NEXT layer's
weights while the CURRENT layer's compute is running. Done via
`memcpy_h2d(..., streaming=True, nonblock=True)` per the SDK examples
(`sdkstuff/csl-extras-202604101435-6-d2f7d96e/examples/benchmarks/
gemv-checkerboard-pattern/run.py`). This is what onnx2csl would build.

**Option B — Cerebras ML Weight Streaming (training mode).** Cerebras
Graph Compiler's mode for training LLMs that don't fit any single
device. Weights live on a separate "MemoryX" service; layers are
streamed to the WSE one at a time. NOT a public SDK feature, NOT
reachable from the CSL toolchain. Mentioned only to disambiguate.

This doc covers Option A.

## When weight streaming is needed for inference

Today's emit_cnn stages ALL weights at session-load time. For
DistilBERT (~66M params * 2 B = 132 MB) at the per-layer sharded
budget, this fits across the wafer's ~40 MB usable SRAM... but
barely. Real-world models that don't fit:

| Model              | Params | Weights f16 | Sharding required |
|--------------------|--------|-------------|-------------------|
| DistilBERT-base    | 66M    | 132 MB      | per-Gemm shard ok |
| BERT-base          | 110M   | 220 MB      | tight |
| GPT-2 small (124M) | 124M   | 248 MB      | tight |
| LLaMA-7B           | 7B     | 14 GB       | **doesn't fit at all** |
| LLaMA-13B          | 13B    | 26 GB       | **doesn't fit at all** |

LLaMA-class is the headline target for weight streaming. The
WSE-2's ~40 MB total SRAM can hold maybe 20M f16 parameters total;
the rest must stream from host RAM during inference.

## How weight streaming would work in onnx2csl

### Layer scheduling

Today every Gemm/MatMul stages its full weight matrix at session load.
For a streamable layer, the emit_cnn would instead:

1. **Reserve SRAM tile slots** on each PE for the active layer's
   weight shard (e.g. for Gemm at width=W, each PE reserves
   `K * (M_per_pe)` f16 = a few KB).
2. **Just-in-time memcpy** before each layer launch. The
   orchestrator's per-step dispatch (today: `call_kernel_session(layer_dir, x)`)
   would be wrapped:
     ```
     for step in manifest:
         if step.streamed:
             stage_weights_to_fabric(step.weight_path)  # async memcpy_h2d streaming=True
         x = call_kernel_session(step.layer_dir, x)
     ```
3. **Overlap** the streaming-memcpy with the previous layer's compute.
   The SDK's `nonblock=True` returns immediately; the next launch
   waits on its own data via fabric backpressure.

### Compile-time vs runtime weight selection

Two emit modes:

**Resident mode** (current): every Gemm has its weights staged at
session load. Fast per-launch, big SRAM footprint, models cap at
wafer capacity.

**Streamed mode** (new): every Gemm's weights live on host disk
(weights.npz). Pool's `_load_*_fp16` opens the weights but does NOT
memcpy them; the per-call `_run_*_fp16` does the memcpy_h2d as part
of the launch. Slower per-launch (an extra host->fabric DMA each
time), but the wafer holds only the currently-executing layer's
weights.

Mixed mode: small layers stay resident, big ones stream. Picker logic
similar to `_pick_width_fused_mlp`'s budget formula. The same `--auto`
flag (v1.65 Day 17 #2) would call into the picker.

### Where this lands in the toolchain

- `parser.py` unchanged — IR doesn't care.
- `cnn_emitter.py`:
  - new `_emit_streamed_gemm_layer` (or extension of existing
    `_emit_gemm_layer_for_cnn`)
  - new pool funcs `_load_gemm_streamed_fp16` /
    `_run_gemm_streamed_fp16` that defer the weight memcpy
  - `_emit_manifest` records `streamed=true` per step
- `__main__.py`: `--stream-weights` flag (force) or `--auto` picks
  per-layer.

### Estimated effort

- Design alignment with `pipelined_emitter_v2` (v1.65 Day 18 #7)
  so they don't conflict in fabric routing: 1 day
- New emit path + pool funcs: 2 days
- Picker integration with `--auto`: 1 day
- LLaMA-7B end-to-end smoke (compile only — full simfab at this
  scale is impractical): 1 day

~5 days total. Same shape as a Day 16-style 5-phase sprint.

## Why not pursued now

1. **No customer model in the local public_models/ list needs it.**
   Everything we have today (ResNet, MobileNet, SqueezeNet,
   DistilBERT, BERT-base, GPT-2, ViT, SmolLM) fits the resident path
   at sensible shards.
2. **LLaMA-class is a single fixed target** — the right time to do
   weight streaming is when the LLaMA bring-up sprint is funded; this
   project is currently a transpiler for the encoder-decoder regime.
3. **The pipeline parallelism design (#7) is the prereq** for
   maximum benefit. Streaming alone helps memory; pipeline alone helps
   latency; together they're the LLaMA path.

## Related items

- `pipelined_emitter.py` — v0.9.x tiny-MLP pipeline (resident weights)
- `docs/pipeline_parallelism_design.md` — companion design (v1.65 Day 18 #7)
- SDK reference: `sdkstuff/csl-extras-202604101435-6-d2f7d96e/examples/
  benchmarks/gemv-checkerboard-pattern/run.py` (streaming memcpy
  example)
- `experiments/cb16_probe/sdklayout_cb16/` — has working SdkLayout
  examples that the new emit path would extend

---

Author: redhasanh1
Date: 2026-05-11
