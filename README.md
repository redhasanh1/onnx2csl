# onnx2csl


**An ONNX → CSL transpiler for the Cerebras Wafer-Scale Engine.** Take a model exported from PyTorch / TensorFlow / scikit-learn and produce CSL that compiles with `cslc` and runs on the Cerebras fabric simulator (and, with hardware access, on real silicon).

Status: **v1.65 Day 17** — **16 on-PE kernels** (every standard transformer op has an f16 path), wafer-parallel batching, rectangular SUMMA Gemm, **fused MLP** (Gemm → ReLU → Gemm — single-PE *1.61× wall-time* + **NEW 2D-grid variant for DistilBERT-scale FFN** at H=768 I=3072 on 1024 PEs), **fused LN + residual Add** (1 launch / transformer block), **on-PE polynomial GELU**, **on-PE Gather embedding lookup**. Real DistilBERT emits cleanly with 12 FusedLnAdd + 7 GELU + 2 LN steps on-PE. Parser auto-detects FFN, attention, and Add→LN subgraphs from real ONNX exports. **373 tests passing.**

## What runs end-to-end today

All numbers are vs ONNX Runtime CPU. `max abs err` is on the FP32 logits / output tensor.

| Model | Params | Type | argmax match | max abs err |
|---|---|---|---|---|
| tiny_mlp / bigger_mlp | <1M | MLP | exact | ~1e-7 |
| MNIST-12 | 0.4M | CNN | exact | ~1e-6 |
| ResNet-18 | 11M | CNN | exact (ImageNet class) | ~1e-5 |
| MobileNetV2 | 3.5M | CNN (depthwise) | exact | 5.3e-6 |
| SqueezeNet 1.1 | 1.2M | CNN | exact | 3.8e-6 |
| **DistilBERT** | 66M | encoder transformer | exact (every token) | 1.6e-4 |
| **BERT-base-uncased** | 110M | encoder transformer | exact (every token) | 1.6e-4 |
| **GPT-2 small** | 124M | decoder transformer | exact (every token, 8-step generation) | 1.8e-4 |
| **SmolLM-135M** | 135M | LLaMA-family decoder (RMSNorm + RoPE + GQA + SwiGLU) | exact (every token) | 1.9e-4 |
| **ViT-Base/16** | 86M | vision transformer | exact (class 868) | 2.4e-6 |

Three modalities, three transformer paradigms, every argmax exact vs ORT. See `LEARN.md` and `benchmarks/baselines.json` for full numbers.

## On-PE kernel measurements (silicon-projected at 850 MHz)

Real cycle counts from the SDK simulator's `<time>` module, projected to silicon wall-clock. **Foundation has expanded from 2 kernels (v1.20) to 16**, every one with an f16 path.

| Kernel | Shape | Cycles | Wall @ 850 MHz | err vs ORT |
|---|---|---|---|---|
| LayerNorm f32 | D=768 | 9,366 | 11.0 µs | bit-exact |
| LayerNorm f16 (v1.50) | D=768 | ~3,100 (est.) | ~3.7 µs | argmax-stable |
| RMSNorm f16 (v1.50) | D=768 | 5,507 | 6.5 µs | argmax-stable |
| Depthwise Conv f32 | per-position | 50 | 0.06 µs | bit-exact |
| Depthwise Conv f16 (v1.65 Day 9) | C=64 K=10 | 48 | 0.06 µs | argmax-stable (6e-4) |
| **Erf f16** (degree-11 polynomial) | D=768 | 13,889 | 16.3 µs | 4.2e-3 (poly-approx) |
| **Softmax f16** (poly-exp + max-subtract) | D=128 | 8,500 | 10.0 µs | 3.7e-5 |
| **GELU f16** (degree-7 polynomial, mixed-precision) v1.65 Day 10 | D=64 | 5,852 | 6.88 µs | 9.9e-4 (argmax-stable) |
| **MatMul f16** (2-activation, dynamic) | K=64 M=128 | 6,772 | 8.0 µs | argmax-stable (3.04× over fp32) |
| **Fused attention f16** | N=64 d=64 | 27,584 | 32.5 µs | 2.5e-7 |
| **SUMMA Gemm (square)** v1.60 | P=4 Mt=64 | ~30K | 35.3 µs | argmax-stable |
| **SUMMA Gemm (rectangular)** v1.62 | 4×8, Mt=Kt=Nt=32 | 99,883 | 117.5 µs | argmax-stable |
| **Fused MLP (1D)** (Gemm→ReLU→Gemm) v1.65 | H=16 I=64 | 4,527 | 5.3 µs | bit-identical vs decomposed |
| **Fused MLP (2D-grid)** v1.65 Day 16 | H=64 I=128 B=4 8×8=64 PEs | 10,852 | 12.77 µs | argmax-stable (9.8e-4); 32×32=1024 PE DistilBERT-shape **compile clean** |
| **Fused LN + residual Add** v1.65 Day 11 | D=128 N=4 | 1,016 | 1.20 µs | argmax-stable (vs LN-alone 950 cyc; +66 cyc for the in-place fold) |
| **Gather embedding lookup** v1.65 Day 12-13 | V=256 D=64 N=32 | 1,582 | 1.86 µs | **bit-exact** (pure indexed memcpy) |

The fused attention kernel runs **Q @ K^T → scaled softmax → P @ V in one launch on one PE per query row** — sidesteps the SDK simulator's mixed-runtime concurrency limit, AND maps directly onto how silicon would orchestrate kernels (one mount, many launches).

The fused MLP kernel runs **W2 @ ReLU(W1 @ x + b1) + b2 in one launch**, with intra-slice all-gather between the two Gemms when sharded across multiple PEs. **Measured 1.61× end-to-end wall-time speedup** vs the decomposed 2-Gemm + host-ReLU path on simfab (`benchmarks/v165_day8_fused_mlp_measurement.json`).

## Transformer block fusions (v1.65 Day 10-17)

The v1.65 sprint shipped the remaining fp16 on-PE pieces of a standard transformer block:

- **On-PE polynomial GELU** (Day 10): degree-7 fit of `Q(u) = erf(√u/√2)/√u` where `GELU(x) = 0.5x + 0.5x² · Q(x²)`. Mixed precision (f16 I/O, f32 coefficients — `q7 ≈ 4e-9` is subnormal in f16). 5,852 cyc @ D=64, max_abs_err 9.9e-4 — under the 1e-2 argmax-stable bar (`benchmarks/v165_day10_gelu_f16.json`).
- **Fused (residual Add + LayerNorm)** (Day 11): one extra `@faddh` over the v1.50 LN body folds residual into x in place; eliminates one host kernel-launch roundtrip per transformer block. Parser detects `Add → LayerNorm` with single-consumer guard, emits as `FusedLnAddLayer`. 1,016 cyc @ D=128 (vs 950 for LN alone) — the on-PE delta is tiny; the real win is structural, eliminating one launch per block. DistilBERT has 24 such fusions per forward pass.
- **On-PE Gather embedding lookup** (Day 12-13): single-PE, fp16. `data[V, D]` staged once at session load; per-call payload is `indices[N]` u32 + `y[N, D]` f16. Pure indexed `@mov16` over runtime-base DSDs — **bit-exact** vs numpy `data[indices]`. Budget guard auto-skips DistilBERT-scale vocabularies (table doesn't fit one PE; multi-PE row-shard is future work).
- **Day 14-15 cb16 investigation**: probed whether `cb16` (Cerebras 16-bit float) could replace `f16` for wider mantissa. **Negative result** — cb16 in CSL 2.10 is comptime-only: no runtime variables, no host RPC, no `@fmach` overloads. Documented in `benchmarks/v165_day14_15_cb16_finding.json` with 4 probe kernels in `experiments/cb16_probe/` for future SDK-release re-runs.
- **2D-grid fused MLP for DistilBERT-scale FFN** (Day 16): the v1.65 Day 2 width-sharded fused MLP has a per-PE memory floor (every PE holds `y1_full[INTER]=6KB` at INTER=3072) that no width can avoid. The 2D variant shards BOTH M and K axes via `collectives_2d` `mpi_x`/`mpi_y` `reduce_fadds` + `broadcast`. DistilBERT FFN (H=768, I=3072, B=16) fits at 32×32 = 1024 PEs with 24 KB / 47 KB per-PE SRAM. Verified: 2×2 grid PASS (max_abs_err 1.22e-4 vs numpy); 8×8 grid PASS (10,852 cyc / 12.77 µs); 32×32 compile clean. Wired through parser fold + emit_cnn + persistent driver pool + CLI flag `--fused-mlp-2d-on-pe`. `benchmarks/v165_day16_fused_mlp_2d.json`.
- **End-to-end DistilBERT smoke** (Day 17): real DistilBERT ONNX emits 182 manifest steps with 12 FusedLnAdd + 7 GELU + 2 LayerNorm on-PE. Synthetic Gemm-ReLU-Gemm at DistilBERT FFN shape routes through the 2D fused MLP path end-to-end with max_abs_err=0.0 vs numpy in host-only mode. `benchmarks/v165_day17_distilbert_smoke.json`.

## Wafer-parallel batching (v1.70)

**`--batch-parallel B`** lays B independent slices across fabric rows so one kernel launch processes B distinct inputs in parallel. Per-PE storage is independent of B (slices live on different rows, not in a per-PE batch dimension), so big layers like DistilBERT FFN-down (768→3072) don't auto-degrade. cycles_max parity proven at 0.11% drift between B=1 and B=8 (`benchmarks/v170_day3_sweep.json`) — wafer-parallel really is parallel.

| B | cycles_max | Δ vs B=1 | silicon @ 850MHz |
|---|---|---|---|
| 1 | 5,654 | baseline | 6.65 µs |
| 2 | 5,657 | +0.05% | 6.65 µs |
| 8 | 5,660 | +0.11% | 6.66 µs |
| 16 (end-to-end smoke) | 8,577 | — | 10.1 µs / inference |

8× throughput speedup B=2 → B=16 at fixed shape; launch count drops linearly while per-launch cycles stay flat.

## Rectangular SUMMA (v1.62 Option A)

`--summa-rect-on-pe` distributes a Gemm `[M, K] × [K, N] = [M, N]` across a `P_col × P_row` PE grid where K shards along the wider axis (P_col) and B holds full-K per-N-slice (no Y-broadcast — only mpi_x). Validated correctness at 2×4 grid (max_rel_err 1.45e-3); cycles scale linearly in P_col (12,485 cyc/step at moderate shape, bit-identical at 4×8 and 8×16). Projection for DistilBERT FFN-up at silicon: ~214 µs/Gemm.

### Compared to ORT host

From `benchmarks/profile_*.json` measurements on the same shapes:

- Erf in ViT FFN: 17 ms/call (host) → 16 µs (silicon projection) ≈ **1,040×**
- Softmax in ViT attention: 1,989 µs/call (host) → 19.8 µs ≈ **~100×**
- Full attention block (BERT-base, 12 layers, 12 heads): ~140 ms (host) → ~600 µs (silicon) ≈ **~230×**

## Why this matters

ONNX is the standard exchange format for neural network graphs — every PyTorch / TF / scikit-learn model can export to it. CSL is Cerebras's metal-level kernel language. **There is no public bridge between them.** Cerebras's internal PyTorch path goes through their closed Graph Compiler; nothing published takes a portable `.onnx` file and produces runnable CSL.

This project closes that gap from "I have a model in a standard format" to "I have a CSL build that runs on the Cerebras fabric and gives the same answer as ORT."

## What's supported

### ONNX op coverage

Conv (dense + depthwise + grouped), MaxPool / AveragePool / GlobalAveragePool, BatchNorm (folded into preceding Conv at parse time), ReLU / ReLU6 (Clip), Softmax, Concat (feature dim), Dropout (identity at inference), Flatten / Reshape (with target shape) / Unsqueeze, Gemm, MatMul (two-activation, dynamic), Add (residual + bias), Sub, Mul, Div, Pow, Sqrt, ReduceMean, Erf, GELU (exact + tanh-approximate), LayerNormalization (also detects the 9-node decomposed pattern: Sub→Pow→ReduceMean→Sqrt→Div→Mul→Add), Transpose, Gather (embedding), Where (attention mask), Expand, Slice, Equal, Identity, hoisted ONNX `Constant` initializers.

For unrecognized ops: an **ORT fallback path** (v1.29) builds a single-op subgraph at parse time and runs it via `onnxruntime.InferenceSession` so models with rare ops still compile end-to-end.

### Codegen features

- **Auto-sharding**: per-Gemm width ∈ {1, 2, 4, …, 512} chosen so each PE's weight slice fits in 48 KB SRAM. Handles ResNet stage 4 (M=512, K=4608) at width=512 and MobileNetV2's classifier (M=1000, K=1280) at width=256.
- **DSD-vectorized GEMV** via `@fmacs` over `mem1d_dsd` — 3.6× cycle reduction over scalar.
- **DSD-vectorized depthwise Conv** (v1.20 Day 1) — 1.19× at K=9, larger at bigger kernels.
- **DSD-vectorized LayerNorm** (v1.19) — 4.5× faster than scalar at D=768.
- **Polynomial Erf** (v1.31–v1.32) — degree-11 odd polynomial fit on `[-3.5, 3.5]`, fully DSD-vectorized via `@constants([D]f32, c_k_value)` broadcast vectors. CSL 2.10 has no `@exp` / `@erf`; this resolves the v1.7 "attention fusion blocked" gap.
- **Polynomial Softmax** (v1.34) — degree-9 exp polynomial on `[-K, 0]`, max-subtract for stability, clamp at `-K=-8` so masked positions saturate cleanly. DSD reductions for max/sum.
- **Dynamic MatMul** (v1.39) — 2-activation kernel where both A and B are memcpy'd per-call. Drop-in for attention's Q@K^T and P@V (where K is also a runtime tensor, not a fixed weight).
- **Fused attention block** (v1.42) — Q @ K^T → scaled softmax → P @ V in one CSL kernel, one launch. Sidesteps the SDK's multi-simfab concurrency limit.
- **Attention pattern detector** (v1.43–v1.44) — `_fold_attention_pattern` walks the IR, anchors on Softmax, walks backward through Reshape/Transpose + scale ops (Div / Mul by const) to find the first MatMul, walks forward through Reshape/Transpose to find the second. Folds the chain into one `FusedAttentionLayer` automatically. Real ONNX exports (BERT, ViT, GPT) interleave shape ops between attention ops; this catches them.
- **Multi-N LayerNorm buckets** (v1.20) — emit several bucket sizes at compile time so dynamic seq_len dispatches to the matching kernel without recompile.
- **FP16 path** (`--dtype fp16`): 1.45–1.49× faster than FP32 — matches WSE-2 datasheet's 4 fmach/cycle vs 2 fmacs/cycle ratio.
- **Persistent cs_python session pool** (v1.36) + **parallel prewarm** (v1.38). Mounts each Gemm/Conv kernel ONCE per `--serve` lifetime and amortizes apptainer-mount cost. Validated 4.27× warm-vs-cold on a tiny single-Gemm; 3.08× on 3-Gemm MLP. (Sim-side fix; on real silicon there is no Apptainer / Simfabric overhead at all.)
- **Dynamic shapes / batched inference**: variable `seq_len` for transformers, batch>1 supported through cs_python loop dispatch.
- **GPT-2 autoregressive generation**: greedy 8-step decoding through the transpiler; every generated token identical to running the same loop in ORT.
- **`<time>` module per-PE cycle counting** baked into every on-PE kernel. The fused-attention kernel includes mid-kernel checkpoints (`tsc_t1`, `tsc_t2`, `tsc_t3`) for phase-level profiling — see `benchmarks/fused_attn_profile_v42.json` for the breakdown that drove the v1.42b "init is 4.8% not 62%" correction.

## On-PE kernel status

| Op | host fallback | on-PE kernel (f32) | on-PE kernel (f16) | wired through `emit_cnn` | correctness |
|---|---|---|---|---|---|
| Gemm | ✓ | ✓ | ✓ (v1.49 matmul_f16, 3.04×) | ✓ | bit-exact / argmax-stable |
| Gemm (row-batched) v1.61.5 | ✓ | — | ✓ | ✓ (`--gemm-batch N`) | bit-exact |
| **Gemm (wafer-parallel)** v1.70 | ✓ | — | ✓ | ✓ (`--batch-parallel B`) | bit-exact (cycles flat to B=16) |
| **SUMMA Gemm (square)** v1.60 | ✓ | ✓ | ✓ | ✓ (`--summa-on-pe`) | argmax-stable |
| **SUMMA Gemm (rectangular)** v1.62 | ✓ | — | ✓ | ✓ (`--summa-rect-on-pe`) | argmax-stable |
| Conv (dense, im2col → batched GEMV) | ✓ | ✓ | ✓ | ✓ | bit-exact |
| Conv (depthwise) | ✓ | ✓ | ✓ (v1.65 Day 9) | ✓ (`--depthwise-on-pe`) | bit-exact / argmax-stable |
| LayerNorm | ✓ | ✓ | ✓ (v1.50) | ✓ (`--layernorm-on-pe`) | bit-exact / argmax-stable |
| RMSNorm | ✓ | — | ✓ (v1.50) | indirect (auto under fp16) | argmax-stable |
| Erf | ✓ (scipy) | ✓ | ✓ (v1.52 mixed) | ✓ (`--erf-on-pe`) | poly-approx |
| Softmax | ✓ (scipy) | ✓ | ✓ (v1.52 mixed) | ✓ (`--softmax-on-pe`) | poly-approx |
| MatMul (2-activation) | ✓ (numpy) | ✓ | ✓ | ✓ (`--matmul-on-pe`) | bit-exact / argmax-stable |
| **Fused attention** (Q@K^T + Softmax + P@V) | ✓ (3-op host) | ✓ | ✓ (v1.53 mixed) | ✓ (`--fused-attention-on-pe`) auto-detected | poly-approx |
| **Fused MLP (1D)** (Gemm→ReLU→Gemm) v1.65 | ✓ (3-op host) | — | ✓ (single-PE + multi-PE row-shard) | ✓ (`--fused-mlp-on-pe`) auto-detected | bit-identical |
| **Fused MLP (2D-grid)** DistilBERT-scale FFN v1.65 Day 16 | ✓ (3-op host) | — | ✓ (P_row × P_col, both M+K shard, collectives_2d reduce_fadds + broadcast) | ✓ (`--fused-mlp-2d-on-pe --fused-mlp-2d-batch B`) | argmax-stable |
| **Fused LN + residual Add** v1.65 Day 11 | ✓ (numpy Add + on-PE LN) | — | ✓ | ✓ (`--ln-add-on-pe`) auto-detected | argmax-stable |
| **GELU** (degree-7 polynomial) v1.65 Day 10 | ✓ (scipy) | — | ✓ (mixed-precision: f16 I/O, f32 coeffs) | ✓ (`--gelu-on-pe`) | argmax-stable (9.9e-4) |
| **Gather** (embedding lookup, data_const) v1.65 Day 12-13 | ✓ (numpy take) | — | ✓ (single-PE, fits-in-SRAM only) | ✓ (`--gather-on-pe`) budget-guarded | **bit-exact** |
| ReLU / ReLU6 / Add | ✓ | host only | host only | — | bit-exact |

Notes:
- "Mixed precision" (v1.52, v1.53): polynomial coefficients stay f32 (they span ~8 orders of magnitude and underflow in f16); activations and matmul are f16.
- "argmax-stable": output differs from f32 by <0.1 abs, but classification / generation argmax is identical.
- Parser auto-folds **MatMul → Softmax → MatMul** into FusedAttention (v1.43–v1.44) and **Gemm → ReLU → Gemm** into FusedMlp (v1.65 Day 3). Folds are gated by per-PE storage budget — DistilBERT-scale shapes that don't fit stay un-folded and route through SUMMA / batched paths.

`--host-only` runs every op in numpy on the host; useful for fast bit-exact verification of the parser + IR fidelity without paying the simulator round-trip.

### Deferred / open

- **INT16 quantization**: `experiments/int16_sniff/RESULT.md` — CSL 2.10.0 has no integer multiply primitives. Public SDK can't reach the WSE-2 INT16 hardware. Quantized GEMM closed.
- **~~On-PE attention fusion~~ — RESOLVED in v1.42.** Polynomial-exp work + v1.42 fused kernel; `experiments/attention_fusion_blocker.md` is historical.
- **Mixed-kernel-kind concurrent simfabs** in the SDK simulator: separate `SdkRuntime` instances for different kernel kinds crash with "received 0 bytes" on the simulator (v1.41 negative result). Fused kernels sidestep this; real silicon doesn't have this concurrency limit.
- **Attention masks** (Add of -inf for masked positions): the v1.44 fold detector bails when it sees a mid-pattern Add. v1.45+ will thread the mask through.
- **V-sharding for full BERT-base attention** (N_k=128, d_k=64): K_t + V = 64 KB > 48 KB SRAM. Today's fused kernel works at e.g. (8, 64, 64, 64) — small attention head — but not full BERT-base shapes without sharding.
- **~~DistilBERT-scale fused MLP~~ — RESOLVED in v1.65 Day 16.** 2D-grid variant (mlp_block_2d_f16.csl) shards both M and K axes via collectives_2d; fits H=768 I=3072 at 32×32 = 1024 PEs. Enable via `--fused-mlp-2d-on-pe --fused-mlp-2d-batch B`.
- **DistilBERT FFN auto-fold uses GELU, not ReLU** (Day 17 follow-up #1c): the parser's `_detect_mlp_pattern` only matches Gemm-ReLU-Gemm; real DistilBERT FFN is Gemm-GELU-Gemm. Today the GELU stays on-PE (Day 10) but the two Gemms route through the legacy single-row path, not the 2D fused kernel. Fix: extend `_detect_mlp_pattern` + add GELU activation variant of mlp_block_2d_f16.csl.
- **DistilBERT-scale Gather** (v1.65 Day 13 limitation): vocab=30522 D=768 = 47 MB f16 table doesn't fit a single PE's 48 KB SRAM. Budget guard auto-skips the on-PE path and falls back to host numpy `take`. Multi-PE row-shard variant (table sliced across PEs along the vocab axis) is future work.
- **cb16 / wider-mantissa f16 path** (v1.65 Day 14-15 negative result): in CSL 2.10 / SDK 202604, `cb16` is comptime-only — no runtime variables, no host RPC, no `@fmach` overloads. Migration not feasible at this SDK version. Re-run `experiments/cb16_probe/compile*_wsl.sh` when a future SDK release lands to check whether the restriction has been lifted.

## Repo layout

```
onnx2csl/         transpiler package
  parser.py         ONNX → typed IR; LayerNorm + attention pattern
                    detection (v1.44 _fold_attention_pattern)
  cnn_emitter.py    main per-layer emitter + host-side orchestrator
                    template (with --serve mode and session pool)
  emitter.py        legacy MLP-only single-launch emitter (kept for tiny_mlp)
  pipelined_emitter.py  on-fabric layer-to-layer flow (no host roundtrip)
  kernels/          hand-written CSL templates
                      f32 baselines: gemm.csl, dwconv.csl, layernorm.csl,
                                     matmul.csl, softmax.csl, erf.csl,
                                     fused_attention.csl, summa_gemm.csl
                      f16 siblings (v1.50+): gemm_fp16.csl, dwconv_f16.csl,
                                     layernorm_f16.csl, rmsnorm_f16.csl,
                                     matmul_f16.csl, softmax_f16.csl,
                                     erf_f16.csl, fused_attention_f16.csl,
                                     summa_gemm_f16.csl
                      v1.61.5+:      gemm_batched_fp16.csl (row-batched)
                      v1.62:         summa_gemm_f16_rect.csl (rect SUMMA)
                      v1.65:         mlp_block_f16.csl (single-PE fused MLP)
                                     mlp_block_multi_f16.csl (multi-PE 1D)
                                     mlp_block_2d_f16.csl (Day 16, 2D-grid;
                                       DistilBERT FFN at 1024 PEs)
                                     dwconv_f16.csl (Day 9)
                                     gelu_f16.csl (Day 10, mixed-precision)
                                     ln_add_f16.csl (Day 11, fused Add+LN)
                                     gather_f16.csl (Day 12-13, embedding lookup)
                      v1.70:         pe_program_batched_gemm.csl (wafer-parallel)
                      + matching *_layout.csl files
examples/         tiny ONNX exporters + an MNIST demo (`digits_demo.py`)
public_models/    fetch scripts for ResNet-18, MobileNetV2, SqueezeNet,
                  DistilBERT, BERT-base, GPT-2, ViT-Base, SmolLM
                  (.onnx files gitignored)
benchmarks/       compare_correctness.py, baselines.json, plus per-version
                  measurement records: matmul_f16_v49.json,
                  layernorm_f16_v50.json, fused_attn_v42_*.json,
                  v162_day3_distilbert_projection.json (SUMMA-rect projection),
                  v165_day8_fused_mlp_measurement.json (fused MLP 1.61×),
                  v165_day9_dwconv_f16.json,
                  v165_day10_gelu_f16.json + v165_day10_gelu_wiring.json,
                  v165_day11_ln_add.json + v165_day11_5_ln_add_measurement.json,
                  v165_day12_13_gather.json,
                  v165_day14_15_cb16_finding.json (negative result),
                  v165_day16_fused_mlp_2d.json (Day 16 2D-grid scaling),
                  v165_day17_distilbert_smoke.json (Day 17 e2e),
                  v170_day*_*.json, etc.
tools/            profile_run.py — per-step host wall-clock profiler
                  serve_bench.py — cold-vs-warm wall benchmark
                  promote_candidates.py — promotion-target ranker
tests/            pytest end-to-end tests (373 passed, 4 skipped)
                  test_*_on_pe_wiring.py for each kernel
                  test_v162_*.py for rectangular-SUMMA
                  test_v165_day*_wiring.py for each Day 9-13 + Day 16 op
                  test_v165_*.py for fused MLP (kernel + parser + emit + pool)
                  test_v170_*.py for wafer-parallel batching
experiments/      kernel smoke harnesses + blocker / negative-result docs
                  summa_rect_smoke/, mlp_block_smoke/, mlp_block_multi_smoke/,
                  batched_gemm/ (v1.70 simfab harness),
                  fused_mlp_measurement/ (tiny FFN ONNX + Day 8 measurement),
                  gelu_f16_smoke/ (Day 10), ln_add_f16_smoke/ (Day 11),
                  ln_add_measurement/ (Day 11.5 wall-time), dwconv_f16_smoke/,
                  gather_f16_smoke/ (Day 12-13), cb16_probe/ (Day 14-15 negative),
                  mlp_block_2d_smoke/ (Day 16 2D-grid kernel scaling),
                  distilbert_ffn_smoke/ (Day 17 end-to-end smoke)
LEARN.md          milestone history (v0 → v1.65) with measured numbers
docs/             silicon-day-1-plan.md, v170_wafer_parallel_design.md,
                  v162_summa_rect_day3_design.md
```

## Quick start

```bash
# 1. Install host-side deps
pip install -r requirements.txt

# 2. Export or fetch a model
cd public_models && bash fetch_distilbert.sh && cd ..
# or:  cd examples && python export_tiny_mlp.py

# 3. Transpile with on-PE kernels (transformer example)
python -m onnx2csl public_models/distilbert_simp.onnx --cnn --dtype fp16 \
    -o build_distilbert \
    --layernorm-on-pe --layernorm-seq-len 16 \
    --erf-on-pe --erf-shape 16,768 \
    --softmax-on-pe --softmax-shape 16,128 \
    --fused-attention-on-pe --fused-attn-shape 16,128,64,64

#    or, for a moderate-shape transformer with all v1.65 fusions:
python -m onnx2csl tiny_transformer.onnx --cnn --dtype fp16 \
    --fused-mlp-on-pe --ln-add-on-pe \
    --layernorm-on-pe --layernorm-seq-len 16 \
    --gelu-on-pe --gelu-shape 16,64 \
    --gather-on-pe --gather-shape 256,64,16 \
    -o build_tinytx

#    or, for DistilBERT-shape FFN (Gemm-ReLU-Gemm at H=768 I=3072):
python -m onnx2csl distilbert_ffn.onnx --cnn --dtype fp16 \
    --fused-mlp-on-pe --fused-mlp-2d-on-pe --fused-mlp-2d-batch 16 \
    -o build_distilbert_ffn
#    (parser auto-picks 32x32 = 1024 PE grid; per-PE storage 24 KB / 47 KB)

#    or, for batched throughput (B inputs in parallel):
python -m onnx2csl model.onnx --cnn --dtype fp16 \
    --batch-parallel 8 -o build_batched

#    or, for rectangular-SUMMA Gemms (M, K, N don't form a square):
python -m onnx2csl model.onnx --cnn --dtype fp16 \
    --summa-rect-on-pe --summa-rect-shape 24,32,32,24,16 \
    -o build_summa_rect

# 4. Verify against ORT (fast, no simulator)
python build_distilbert/run.py --input X.npy --output Y.npy --host-only
python benchmarks/compare_correctness.py public_models/distilbert_simp.onnx \
    --build build_distilbert

# 5. Run with on-PE kernels (needs WSL + Apptainer + Cerebras SDK SIF)
python build_distilbert/run.py --input X.npy --output Y.npy

# 6. Multi-inference benchmark with persistent sessions
python build_distilbert/run.py --serve <<EOF
{"input": "X1.npy", "output": "Y1.npy"}
{"input": "X2.npy", "output": "Y2.npy"}
{"action": "exit"}
EOF
```

## Verification methodology

Every model is checked against ONNX Runtime CPU on the same input. The standard is:

1. `_x.npy` — the same FP32 input feeds both ORT and the transpiler's emitted `run.py`.
2. `_y_ort.npy` — ORT's output, the reference.
3. `_y_us.npy` — the transpiler's output.
4. The check: `argmax` (or full tensor for non-classifier outputs) matches; `max abs err` reported.

For transformers we additionally verify argmax is identical at *every* token / position, not just the final one.

The `<time>` module gives per-PE cycle counts from the cycle-accurate fabric simulator. Translated to wall-clock at 850 MHz nominal WSE-2 clock. **No real silicon access.** All "on-PE" timing is simulator-projected. The `docs/silicon-day-1-plan.md` doc lists the validation steps for the morning silicon access lands.

## License

MIT.

## Author

[Hasan Iqbal](https://github.com/redhasanh1) — built as part of an exploration of the Cerebras developer ecosystem and what closing public-tooling gaps looks like.
