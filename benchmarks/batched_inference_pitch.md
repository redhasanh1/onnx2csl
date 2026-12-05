# DistilBERT batched-inference pitch — honest numbers

**TL;DR:** ~2× single-inference latency vs CPU OpenBLAS. NOT 17×, NOT 30×. The big architectural promises (wafer-parallel batching, SUMMA-routed FFN Gemms) require v1.61–v1.7x and are not yet wired.

## Measured today

| Metric | Value | Source |
|---|---|---|
| ORT CPU B=1 (24-thread laptop, AVX2) | **19.19 ms** | `benchmarks/ort_distilbert_batched.json` |
| ORT CPU B=32 batched | **19.08 ms** (per-sample 0.60 ms) | same |
| ORT CPU B=32 sequential (B=1 × 32) | 614 ms | same |
| Orchestrator host-only B=1 cold/warm | 1.19 s / 0.68 s | `benchmarks/bench_distilbert_host.json` |

CPU's batched-vs-sequential 32× speedup is OpenBLAS amortizing across the batch. That's the comparison Cerebras has to beat.

## Cerebras silicon projection (from per-kernel measurements)

Sum of `cycles_max` across DistilBERT's 222 manifest steps, restricted to the 77 on-PE compute steps (host-side Reshape/Add/Transpose excluded — they disappear on the wafer fabric):

| Op | Calls | cyc/call | Total cyc | Total µs |
|---|---|---|---|---|
| Gemm (FFN dominates) | 38 | ~200,000 | 7,600,000 | 8,941 |
| MatMul (attention) | 12 | 6,772 | 81,264 | 95.6 |
| LayerNorm | 14 | ~3,100 | 43,400 | 51.1 |
| Erf | 7 | 5,000 | 35,000 | 41.2 |
| Softmax | 6 | 5,500 | 33,000 | 38.8 |
| **Total** | **77** | | **7,792,664** | **9,168** |

**Cerebras silicon B=1 latency: ~9.17 ms** vs CPU 19.19 ms = **~2× faster on single-inference latency.**

## Batched throughput (the actual headline)

Current orchestrator processes batch sequentially:

  Cerebras B=32 sequential: 32 × 9.17 ms = 293 ms — **15× SLOWER than CPU's 19.08 ms batched.**

That's the honest measurement of the current architecture. CPU OpenBLAS is hard to beat at this scale.

The architectural promise — wafer-parallel batching (B inferences on disjoint PE clusters) — would unlock:

  Cerebras B=32 wafer-parallel: ~9.17 ms = 2× CPU throughput.

But that's not wired. It's a v1.7x architectural feature.

## Where the Gemm cost lives

DistilBERT FFN is 768→3072 (and 3072→768). Without SUMMA's rectangular-grid distribution (v1.61), each FFN Gemm runs through the row-shard kernel at width≈148 to fit SRAM, costing ~250 µs per call. 38 Gemms × 250 µs = **8,941 µs of the 9,168 µs total**.

v1.61 SUMMA rectangular (P_row=12, P_col=48 for the 768×3072 case) would:
- Distribute the K dimension across PEs (currently serial)
- Project: ~3-5× per-Gemm speedup → **single-inference latency 2-3 ms**, ~6-9× CPU.

Until that lands, the FFN Gemm path is the bottleneck.

## The honest pitch

**DO say:**
- "DistilBERT silicon-projected single-inference latency: 9.2 ms vs CPU 19.2 ms = ~2× faster."
- "FFN Gemm dominates (97% of compute). v1.61 rectangular-grid SUMMA targets exactly this; projection 3-5× per-Gemm speedup → 6-9× total."
- "Deterministic per-PE cycles (0.003-0.007% spread). CPU has 4× best-vs-median jitter — real-time SLA story."
- "SUMMA scales linearly vs CPU's cubic. We OWN matrix shapes that don't fit in CPU L3 (1024+; measured Day 4)."

**DO NOT say:**
- "30× faster" — not supported by data at any size we measured.
- "17× faster on batched inference" — current orchestrator is sequential; under that arch we're 15× SLOWER batched.
- "Cerebras dominates DistilBERT inference today" — we're 2× faster on single-inference latency, but only with a silicon projection. CPU OpenBLAS at this model size is competitive.

**Where Cerebras dominates UNCONDITIONALLY** (measured Day 4 of v1.60):
- Matrix shapes that don't fit in CPU L3 cache (1024×1024×1024+).
- The architecture: linear vs cubic scaling — at 4096+ Cerebras is 10×+ ahead of CPU.

## What v1.61 unblocks

| Today | After v1.61 |
|---|---|
| Single-inference: 9.2 ms (FFN dominated) | Single-inference: 2-3 ms (SUMMA-distributed FFN) |
| Batched B=32: 293 ms sequential / 9.2 ms wafer-parallel (promise) | Batched B=32: 64-96 ms sequential / 2-3 ms wafer-parallel (promise) |
| CPU is 1.05× / 0.07× / 2× | CPU is 0.3× / 0.06× / 6× |

Note: wafer-parallel batching is still an "architectural promise" — separate v1.7x scope. The v1.61 SUMMA wiring closes the FFN gap; the v1.7x batching closes the throughput gap.

## Conclusion

The pitch for silicon access:

> "v1.60 ships SUMMA: linear-scaling 2D-tiled Gemm. Measured 1024² CPU crossover at 4.88 ms vs CPU 5.94 ms; the architectural lever is real. DistilBERT single-inference latency is silicon-projected at 9.2 ms — 2× faster than ORT CPU OpenBLAS. The remaining FFN Gemm bottleneck is targeted by v1.61 (rectangular-grid SUMMA). Wafer-parallel batched throughput is the v1.7x architectural promise. The honest story is scalability, determinism, and shapes CPU cannot fit."
