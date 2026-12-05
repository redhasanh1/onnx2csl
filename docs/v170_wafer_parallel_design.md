# v1.70 — Wafer-parallel batched inference (design)

**Status:** Day 0 (today) = design + risk analysis. Days 1-5 = implementation per the 3-week plan.

**Goal:** B=32 DistilBERT inference in **~10-15 ms** total (vs today's 335 ms sequential). Same per-inference latency at B=32 as B=1 because B copies of the model run on disjoint PE clusters of the wafer simultaneously.

---

## The pitch this enables

| Metric | v1.61.5 today | v1.70 target | vs CPU |
|---|---|---|---|
| Single-inference latency | 10.47 ms | ~10 ms (unchanged) | 1.83× faster |
| **B=32 wall-clock** | **335 ms** | **~10-15 ms** | **Cerebras 1.3-1.9× faster** |
| **B=32 per-sample throughput** | 10.47 ms | **~0.4 ms** | **CPU 0.6 ms — close to parity** |
| Throughput vs CPU at B=32 | CPU 17.5× faster | **competitive or faster** | tied |

Cerebras finally beats CPU on a meaningful inference benchmark — that's the headline.

---

## Topology

Tile the WSE-2 wafer into B vertical slices. Each slice = one full DistilBERT instance:

```
slice 0      slice 1      slice 2      ...   slice 31
+--------+   +--------+   +--------+         +--------+
| PE0..N |   | PE0..N |   | PE0..N |         | PE0..N |
| (full  |   | (full  |   | (full  |   ...   | (full  |
|  model)|   |  model)|   |  model)|         |  model)|
+--------+   +--------+   +--------+         +--------+
   ↑            ↑            ↑                  ↑
  x[0]         x[1]         x[2]               x[31]
   ↓            ↓            ↓                  ↓
  y[0]         y[1]         y[2]               y[31]
```

Per-slice PE count for DistilBERT (estimate):
- 38 Gemms × ~96-256 PEs/sharding = average ~5,000 PEs per slice
- LN/Erf/Softmax buckets: another ~500 PEs
- **~5,500 PEs per slice**

For B=32: **176,000 PEs out of WSE-2's ~750k**. Fits with 4× headroom.

For weight memory: DistilBERT-base = ~67M f16 params = **134 MB total weights**. Per slice (replicated): 134 MB. For B=32: 4.3 GB out of WSE-2's ~18 GB SRAM. Fits.

---

## Risks (the parts that could break this)

### Risk 1: Color exhaustion (most likely blocker)

`collectives_2d` uses 4 fabric colors per instance (2 row + 2 col). WSE-2 has ~24 colors total. Naive replication for B=32 needs **128 colors**. **Won't work as-is.**

Mitigations to investigate Day 1:
- **Sub-rectangle scoping:** can `c2d.get_params(Px, Py, ...)` be called per-slice with the SAME 4 colors but different `dim_params` so each slice's broadcast stays inside its own sub-rectangle? (Probably yes — the SDK reference uses one full rectangle, but the library might support sub-rectangles.)
- **Color rotation:** allocate 8 colors total (2× the per-instance count), and slice-i uses colors[(i*4) % 8 : (i*4 % 8) + 4]. Adjacent slices get different colors; non-adjacent ones can share. Works if the routing doesn't physically overlap.
- **Skip collectives_2d entirely:** since each slice is a full single-instance kernel, intra-slice broadcasts are local. Use point-to-point fabric routes (manual color assignment per slice). More work but no library limit.
- **Fall back to "per-slice independent SdkRuntime"** (32 separate processes). Defeats the wafer-parallel pitch — same as sequential.

### Risk 2: Per-slice fabric scoping

Each slice's PEs need to send/receive data only within their own slice — otherwise input streams collide. Need per-slice routing tables. SDK pattern: `@set_tile_code(Px, Py, ...)` lets per-tile params differ; routes are set inside the tile code via `@set_routes` or similar.

Day 1 task: read `.sdk-ref/examples/benchmarks/bandwidth-test/` and `.../histogram-torus/` for per-slice routing patterns.

### Risk 3: Input/output streaming

B inputs need to arrive at slice-i's input PE; B outputs need to depart from slice-i's output PE. Two options:

- **memcpy_h2d_rowbcast at session start, then per-call memcpy of just the activations**: simplest. Each slice gets one input vector via memcpy_h2d to its slice's input PE.
- **fabin_dsd / fabout_dsd streaming**: more elegant for batched inference but requires building stream colors. Complexity bump.

Day 1: start with memcpy_h2d (simpler); upgrade to streaming in v1.70.5 if needed.

### Risk 4: Weight replication memory bandwidth at session-start

If we naively memcpy_h2d_rowbcast 134 MB to all slices, that's 134 × 32 = **4.3 GB of host→device transfers** at session load. Apptainer + simfab makes this slow. On real silicon: PCIe ≈ 32 GB/s → ~135 ms. Acceptable per-session.

Mitigation: stage weights once per slice column rather than per slice; the SDK's memcpy_h2d_rowbcast already broadcasts.

---

## Day-by-day plan

### Day 1 — Layout skeleton

- `onnx2csl/kernels/layout_batched.csl` — `@set_rectangle(B * P, P)` with per-slice c2d_params
- Verify color allocation strategy (color rotation OR sub-rectangle scoping)
- Smallest config: B=2, P=2 (4 PEs total). Just routing, no compute.
- **Acceptance:** cslc compiles cleanly. No simfab run yet.

### Day 2 — Per-slice kernel skeleton

- `onnx2csl/kernels/model_batched.csl` — one PE per slice (or per slice's row/col), runs 1-Gemm forward pass
- Constant-broadcast weights at compile time (small toy size)
- **Acceptance:** kernel compiles + runs B=2 with same y[0]=y[1] when x[0]=x[1] (sanity check that slice routing is symmetric).

### Day 3 — Tiny MLP measurement

- 2-Gemm + ReLU on B=2 slices
- Compare per-slice cycle count to single-instance baseline. **Should be within ~20%** — anything more means inter-slice contention is happening.
- Document at `benchmarks/v170_tiny_mlp_b2.json`.

### Day 4 — DistilBERT slice composition

- The KEY architectural call: do we write ONE monolithic `distilbert_batched.csl` that has the entire 6-layer encoder inline, OR do we re-use existing kernels (LN, FFN Gemm, attention) within each slice?
- Re-use is preferred (don't duplicate kernel source) but requires multi-kernel scheduling within a slice. The SDK reference doesn't have a clean precedent.
- **Likely path:** per-slice = small per-slice scheduler that calls the existing kernels in sequence, with activations passed via fabric routes between layers within the same slice. The orchestrator (Python side) launches once and the wafer handles intra-slice flow.
- **Acceptance:** B=2 DistilBERT produces output matching the sequential B=1×2 reference.

### Day 5 — Emitter wiring + measurement

- `--batch-parallel N` flag through `__main__.py` → `emit_cnn`
- New `_emit_batched_build` path that produces a single combined kernel dir instead of per-layer dirs
- Orchestrator: one launch consumes B inputs, produces B outputs
- Measure B=2, 4, 8, 16, 32 wall-clock
- **Target: B=32 in ≤15 ms** silicon-projected. If we hit 30 ms it's still 11× better than sequential 335 ms — defensible win.
- Document at `benchmarks/v170_wafer_parallel_throughput.json`.

---

## Acceptance criteria for the v1.70 deliverable

| Item | Bar |
|---|---|
| Layout compiles at B=2, P=2 | mandatory |
| Tiny MLP B=2 produces correct output | mandatory |
| DistilBERT B=2 produces correct output (argmax-stable vs B=1) | mandatory |
| B=32 DistilBERT measured wall-clock | ≤ 15 ms (target) / ≤ 30 ms (acceptable) |
| Per-slice cycle spread | ≤ 5% (proves no inter-slice contention) |
| Test suite | 100% pass, no regressions |

---

## What v1.70 does NOT do

- **SUMMA-routed FFN (v1.62)** — orthogonal. v1.70 still uses row-shard Gemm per slice. Combined v1.70 + v1.62 is the multi-week vision Hasan flagged but not v1.70 scope.
- **Variable batch size at runtime** — v1.70 ships fixed B per build. Different B requires re-emit + re-compile.
- **Streaming throughput / continuous-mode inference** — single-batch kernel today. Continuous mode is v1.7x.

---

## SDK references to study Day 1

| Path | What we want from it |
|---|---|
| `.sdk-ref/examples/benchmarks/bandwidth-test/` | Per-PE routing without collectives_2d; closer to what we need for per-slice scoping |
| `.sdk-ref/examples/benchmarks/histogram-torus/` | Multi-tile routing patterns; torus is similar to "B disjoint slices on the same fabric" |
| `.sdk-ref/examples/benchmarks/gemm-collectives_2d/` | Already used for v1.60 SUMMA. Reference for the colors/task-IDs we'd replicate per slice |
| `.sdk-ref/examples/tutorials/topic-11-collectives/` | Did not look in detail Day 0; check Day 1 for sub-rectangle scoping |

---

## Honest scoping note

This is a **3-week vision in a 5-day Day 1-5 plan**. Real-world risks:
- Color exhaustion (Risk 1) likely forces a redesign mid-week — we may end up with a 4-slice or 8-slice variant first, not 32-slice
- DistilBERT slice composition (Day 4) might need its own week
- Real silicon-pitch numbers come from simfab measurement which has its own scaling limits

If Day 1-3 lands clean (small MLP wafer-parallel works), the architecture is proven and the rest is mechanical scaling. If Day 1 hits color exhaustion, scope shifts to "B=4-8 first, B=32 later when we figure out routing."

Either outcome ships a measurable architectural advance over v1.61.5's 335 ms B=32 sequential.

---

## Status: Day 0 prep complete (this document)

Day 1 begins tomorrow. First action item: read SDK reference for sub-rectangle / color-scoping precedent, then write `layout_batched.csl` skeleton at B=2, P=2.
