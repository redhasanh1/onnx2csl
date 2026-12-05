# Deferred items (v1.65 Day 18 / #12 + #13)

Closes the remaining items from the K2.6-derived 1→13 list with
explicit "deferred and why" entries, rather than partial work that
would rot.

## #12 — WSE-2 PRNG hardware

**Status:** SKIP. No use case identified.

K2.6's source flagged "WSE-2 PRNG hardware" as item #3 in the older
"honest priority list" alongside bank-alignment (done) and SUMMA
(done). The PRNG hardware path would let kernels generate random
numbers on-PE via a dedicated instruction, useful for:

- **Dropout** at training time (we're inference-only)
- **Sampling** in autoregressive generation (today: greedy
  argmax for the v1.12 GPT-2 demo; sampling would need PRNG)
- **MC simulation** kernels (not on the onnx2csl roadmap)

For inference of standard transformers (the whole onnx2csl scope),
PRNG isn't on any critical path. Sampling-based generation is the
closest real use case, and the host driver can supply random
numbers via memcpy_h2d with no measurable cost vs an on-PE PRNG.

Revisit if: someone explicitly asks for stochastic inference (top-k
/ top-p sampling on the wafer) or training mode.

## #13 — IR-level memory layout rewrite for bank conflict avoidance

**Status:** DEFER. Real but small win; high-effort.

K2.6 cited a SC'25 benchmarking paper finding "avoiding bank conflicts
improves computational performance by about 5%." Bank conflicts happen
when two DSD loads compete for the same SRAM bank in the same cycle.
Mitigation: choose strides that are odd or co-prime with the bank
count (WSE-2 has 4 SRAM banks per PE per the SDK docs).

What's already in the repo:
- **v1.46 bank alignment** (mentioned in feedback memories): measured
  +0.1% on the matmul_f16 kernel. The 5% number from the SC'25 paper
  was on a synthetic benchmark designed to maximize bank conflicts;
  our real kernels don't have the same access pattern.
- The kernel templates use `align(16)` on every storage decl, which
  picks the SDK-recommended SRAM bank alignment for f16/f32 vectors.

What a full IR-level rewrite would change:
1. Add a bank-conflict analyzer to the parser: for each Gemm/MatMul,
   compute the access pattern and predict bank-collision rate.
2. Where collisions > threshold, choose a non-default stride (e.g.
   pad M_per_pe to the next odd value, or stripe weights across
   banks differently).
3. Update every kernel's `align(...)` and DSD `stride` fields based
   on the analyzer's output.

Cost: 3-5 days. Touches every kernel + parser + emit. High blast
radius for testing.

Real expected benefit: ~1-2% on our actual workloads (matmul_f16
already saw +0.1% from manual alignment; full rewrite would catch
the cases manual alignment missed). The SC'25 paper's 5% is a ceiling
on a worst-case-collision pattern.

For comparison, the Day 18 / #9 DSD-ReLU change (1 hour of work)
shipped an 8% kernel-level cycle reduction. The cost/benefit on
#13 doesn't compare favorably with the other items still queued
(#3 multi-PE Gather wiring, #1c Gemm-GELU-Gemm fold, etc).

Revisit if:
- A perf-regression run measures bank conflicts as the actual
  bottleneck on a customer-relevant kernel
- The SDK exposes a bank-conflict counter in the `<time>` module
  (today the TSC only measures total cycles, not stall sources)

## Summary of the 1→13 list

| # | Item                                    | Status                    |
|---|-----------------------------------------|---------------------------|
| 1 | DistilBERT end-to-end smoke             | ✅ Day 17                 |
| 2 | --auto flag for shape derivation        | ✅ Day 17                 |
| 3 | Multi-PE Gather                         | ✅ Phase 1 Day 18-1+2     |
| 4 | Perf regression CI                      | ✅ Day 18                 |
| 5 | README update                           | ✅ Day 17                 |
| 6 | Conv+BN+ReLU fusion                     | ✅ already shipped v1.5; regression test pinned Day 18 |
| 7 | Pipeline parallelism                    | ✅ design doc (impl: 1-2 weeks if pursued) |
| 8 | Production polish                       | ⏭️  deferred to a focused sprint |
| 9 | DSD-vectorized ReLU                     | ✅ Day 18, 8% cycle drop |
| 10| Wafer-parallel B sweep (64/128/256)     | ✅ projection doc (real sim too slow on dev box) |
| 11| Weight streaming                        | ✅ design doc (Option A vs B clarified) |
| 12| WSE-2 PRNG hardware                     | ⏭️  skip, no use case      |
| 13| IR-level memory layout rewrite          | ⏭️  defer, cost > expected benefit |

Items still queued for actual implementation work:
- **#3 Phase 2-N:** wire gather_multi_f16 through emit_cnn (parser
  budget guard auto-picks single-PE vs multi-PE), then pool + tests
  + DistilBERT-scale benchmark.
- **#1c** (added Day 17): extend `_detect_mlp_pattern` to fold
  Gemm-GELU-Gemm so real DistilBERT FFN routes through the 2D fused
  MLP kernel, not the legacy single-row path.
- **#8:** production polish — error messages, edge-case handling,
  doctest coverage. Real 2-3 day sprint when the toolchain ships to
  external users.

Everything else on the list is either shipped or design-documented.

---

Author: redhasanh1
Date: 2026-05-11
