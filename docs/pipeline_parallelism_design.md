# Pipeline Parallelism (v1.65 Day 18 / #7) — design

**Status:** DESIGN DOC, no implementation yet. ~1-2 weeks of work to
land if pursued. Captured here so the architecture is in the repo
when the actual sprint starts.

## Problem

Today's emit_cnn orchestrator runs each layer as a separate fabric
launch — kernel mounts once via the persistent pool (good), but every
inference call walks the full layer list sequentially:

```
for step in manifest.steps:
    x = call_kernel_session(step.layer_dir, x)
    activations[step.output] = x
```

Each `call_kernel_session` is:
1. host -> fabric memcpy_h2d (input activations)
2. launch kernel
3. fabric -> host memcpy_d2h (output activations)

Then the next layer starts step 1 over. Even with mount cost amortized
by the persistent pool, the **inter-layer host roundtrip** is paid once
per step. For DistilBERT-shape (182 steps), that's ~50+ ms of pure
serialization overhead at simfab; real silicon roundtrip is much smaller
but non-zero.

## What pipeline parallelism would unlock

If layer N's output were sent directly to layer N+1's input fabric
ports (no host hop), N+1 could start computing as soon as the first
wavelet arrives — overlapping layer N+1's compute with the tail of
layer N's output stream. For a deep model, this turns sequential layer
latency into pipeline latency = max-layer-latency + fill/drain.

For DistilBERT (12 blocks × 4 ops each + embeddings/output = ~50 ops):
- Today: sum of 50 layer wall-times + 49 host roundtrips
- Pipelined: max(layer_i_wall) + 49 fill cycles + 49 drain cycles

If the slowest layer is the 768x3072 FFN-up at ~30 µs (Day 16-4
projection), the full inference would be bounded by ~30 µs + fill,
not 50 × layer wall.

## What's already in the repo

- `pipelined_emitter.py` (v0.9.x): generates a SINGLE CSL build that
  flows MLP layers PE-to-PE on the fabric. Tested only on tiny MLPs
  (≤ 4 layers, ≤ 64 features). Uses `@constants([D]f32)` for weights
  and synthesized `fabin_dsd` / `fabout_dsd` between code regions.
- Has fp16 support added in v0.9.4.
- **Does NOT** handle:
  - Variable-shape layers between regions (each region is a
    rectangle; shape changes need a re-layout)
  - LayerNorm / Softmax (reductions across PEs in a single region)
  - Attention (multi-input)
  - Conv / MatMul (host im2col → batched GEMV — currently done host
    side, would need fabric-side rewriting)
  - Multiple inferences in flight (one stream at a time)

So pipelined_emitter is a tiny-MLP proof of concept, not a model-scale
pipeline.

## v1.65 Day 18 design — what a real pipeline would look like

### Region model

Each on-PE kernel is a "region": a rectangle of PEs with input
fabric ports (one color per input activation) and output fabric ports
(one color per output activation). Today the regions are emitted
independently and the host glues them together via memcpy. The
pipeline emit would instead **wire regions edge-to-edge** with shared
fabric colors.

Concretely: layer N's output color is layer N+1's input color, both
allocated at compile time by an extended `SdkLayout` invocation.
`@set_color_config` on the boundary PEs of each region routes the
stream.

### Streaming wavelets

`memcpy_h2d(streaming=True, nonblock=True)` (per the SDK examples in
`sdkstuff/csl-extras-202604101435-6-d2f7d96e/examples/benchmarks/`)
pushes wavelets directly into a fabric color rather than copying to
PE memory first. The first region's input port consumes from a
host-driven stream; the last region's output port pushes back to a
host stream. Internal regions have no host involvement at all.

### Lazy materialization

In the current orchestrator, every layer's output is fully
materialized in host memory between layers. Pipelined version:
intermediate activations only live in fabric SRAM / fabric channels.
Host sees only the model's final output.

### Per-region kernel adaptation

Today's kernels are designed to accept full-input-then-compute. For
pipeline use, each needs a streaming variant:
- Gemm: stream rows of X in, stream rows of Y out as each is computed
- LayerNorm: stream is harder because LN needs the full row before
  computing — but each row is independent, so the pipeline naturally
  granularizes at the per-row level
- GELU, Erf, Softmax, fused MLP, fused LN+Add: same per-row
  granularity
- Attention: NOT per-row friendly (Q@K^T needs full K matrix) —
  attention region stays as a "block in the middle" that fully buffers
  K, V and outputs per-Q-row

## Plan if pursued (5-day breakdown)

**Day 1:** New `pipelined_emitter_v2.py` skeleton. Walk parsed IR,
allocate fabric colors for each layer boundary, choose region
placement on the fabric. Bring it up at H=8 D=16 (tiny MLP).

**Day 2:** Stream-mode I/O at the boundary regions. Verify against
the v0.9.x reference on a 3-layer MLP. Bit-exact match.

**Day 3:** Add LN region to the pipeline. Per-row streaming inside the
LN region (already what layernorm_f16 does). 4-region chain runs.

**Day 4:** Attention region as a "fully buffered" middle block —
absorb 2 MatMul + Softmax. Q/K/V input streams, output stream of
attended Q-rows. Run a single-block transformer.

**Day 5:** DistilBERT smoke. Measure end-to-end inference wall-time
vs the per-layer-launch baseline. Expected win: 20-40% on simfab
(dominated by mount overhead), much higher on real silicon (where
per-launch DMA overhead is the limiter).

## Why this isn't done today

1. **Real cost.** 5 days of engineering for a feature that mostly
   helps wall-time, not silicon cycle count. The silicon-projected
   cycle counts in our benchmark JSONs already assume zero inter-layer
   overhead (they sum kernel TSC, not host wall).
2. **Risk.** New emitter path doubles the maintenance surface. Bug
   surface area expands a lot — every new kernel needs a pipelined
   variant.
3. **Alternative gets us most of the benefit.** The persistent
   driver pool (v1.36) + `--serve` already amortizes mount cost
   across N inferences. For batched inference (the more common
   throughput case), wafer-parallel batching (v1.70) already runs
   B independent inputs through ONE launch.

## When to revisit

- **If the silicon pitch needs a "single-inference latency" number**
  that's competitive with GPUs on a single token: pipelined emitter
  is the right project. Today's path is throughput-optimal, not
  latency-optimal.
- **If a real customer model exposes the layer-roundtrip bottleneck:**
  the design above is ready to implement.

Until one of those triggers, this stays a design doc.

## Related items

- `experiments/attention_fusion_blocker.md` — historical, the v1.42
  fused-attention kernel is the closest analog to a "region in the
  middle" of a pipeline. The same techniques would apply.
- `docs/silicon-day-1-plan.md` — pipelined timing is one of the
  Day-1 silicon validation tests.
- `docs/v170_wafer_parallel_design.md` — wafer-parallel batching is
  the orthogonal axis: pipeline (depth) × wafer-parallel (width).
  Both can stack.

---

Author: redhasanh1
Date: 2026-05-11
