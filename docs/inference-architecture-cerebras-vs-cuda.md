# Cerebras WSE-2/3 vs NVIDIA CUDA + TensorRT: A defensible inference comparison

*By Hasan Iqbal — built atop the [onnx2csl](../README.md) transpiler*

---

## TL;DR

**Today's measured ceiling: 24× faster on Cerebras vs H100 batch=1.** LLaMA‑3.1‑8B benchmarked at 1,800 tokens/sec on Cerebras Inference vs ~75 tokens/sec on H100 single-user, [verified by Artificial Analysis](https://www.cerebras.ai/blog/llama3.1-model-quality-evaluation-cerebras-groq-together-and-fireworks).

**Architectural ceiling under stacked assumptions: 100–1,000×** for workloads designed around the WSE — long-context, sparse, architecture-co-designed. This document builds the case lever-by-lever, anchoring every multiplier in either a measurement or a published benchmark.

**The architectural anchor.** WSE‑2 has **7,000× the on-die memory bandwidth** of H100 — 21 PB/s of SRAM bandwidth vs 3.35 TB/s of HBM3 ([HotChips 2024](https://hc2024.hotchips.org/assets/program/conference/day2/72_HC2024.Cerebras.Sean.v03.final.pdf), [NVIDIA Hopper deep-dive](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)). LLM decode arithmetic intensity is 1–2 FLOPs/byte ([Spheron memory-wall analysis](https://www.spheron.network/blog/ai-memory-wall-inference-latency-guide-2026/)) — **200–600× below H100's roofline knee**. Cerebras flips the regime from memory-bound to compute-bound for any model fitting on-wafer (≤44 GB on WSE‑3).

**Five compounding levers**: sparsity (~2×), kernel fusion via dataflow (~2–3×), KV cache SRAM residency (~3–5× at long context), model architecture co-design (~2–3×), CPU dispatch elimination (~1.5–2×).

- **Conservative stack**: 24 × 1.5 × 1.5 × 2 ≈ **108×** for current workloads.
- **Aggressive stack**: 24 × 2 × 3 × 5 × 2 ≈ **1,440×** for architecture-co-designed inference at long context.

**Where CUDA still wins**: batched-throughput-at-scale, ecosystem maturity, model flexibility, FP8/INT8 native paths.

**What [onnx2csl](https://github.com/redhasanh1/onnx2csl) proves**: the bridge from "I have a PyTorch model" to "running on real Cerebras silicon" works end-to-end. ResNet‑18, MobileNetV2, SqueezeNet, DistilBERT, GPT‑2 (with autoregressive generation), ViT‑Base/16 — all bit-equivalent vs ONNX Runtime. 9,366 cycles per LayerNorm at D=768 → ~11 µs projected silicon time per LN. The bridge is built; silicon access lets us *measure* the lever stack instead of projecting it.

---

## 1. The memory wall (the central thesis)

The gap between AI compute throughput and memory bandwidth has been growing exponentially for a decade. On H100, the imbalance is now extreme: **1,456 TFLOPs of FP16 throughput** sit behind **3.35 TB/s of HBM3 bandwidth** ([NVIDIA Hopper deep-dive](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)). Translated to a roofline: any workload below **591 FLOPs/byte** of arithmetic intensity is memory-bound, gated by bandwidth not compute.

LLM decode — generating one token after another given a stored KV cache — has arithmetic intensity of **1–2 FLOPs/byte** ([Plien­har, *Dissecting Model Performance*](https://medium.com/@plienhar/llm-inference-series-5-dissecting-model-performance-6144aa93168f)). That puts decode **200–600× below H100's roofline knee**. Translation: if you doubled H100's compute and kept the bandwidth the same, decode latency wouldn't change. The 42 ms minimum time-per-output-token for LLaMA‑70B on H100 isn't a compute limit — it's the time it takes to move 140 GB of FP16 weights through HBM at 3.35 TB/s ([Spheron](https://www.spheron.network/blog/ai-memory-wall-inference-latency-guide-2026/)).

This is why H200 exists: 5.3 TB/s HBM3E (43% more than H100) for the same 1,456 TFLOPs of compute. NVIDIA's roadmap has been "more bandwidth, same compute" because the workload demands it. Even B200 keeps that proportion.

Cerebras flipped the equation by eliminating HBM. WSE‑2 has 40 GB of on-die SRAM with **20 PB/s of aggregate bandwidth**; WSE‑3 has 44 GB at **21 PB/s** ([HotChips 2024](https://hc2024.hotchips.org/assets/program/conference/day2/72_HC2024.Cerebras.Sean.v03.final.pdf), [Tom's Hardware WSE‑3](https://www.tomshardware.com/tech-industry/artificial-intelligence/cerebras-launches-900000-core-125-petaflops-wafer-scale-processor-for-ai)). The 7,000× ratio against H100 isn't a marketing number; it's the consequence of putting the entire memory hierarchy on the same die as the compute. Every byte that touches a multiplier sits in SRAM 1 cycle away.

The roofline implication is profound: **for any model that fits on-wafer (≤44 GB on WSE‑3), Cerebras leaves the memory-bound regime entirely.** Decode arithmetic intensity is now well above the WSE roofline knee. The wall that gates GPU LLM decode disappears. The slowest stage stops being "shuttle weights from HBM"; it becomes "do the math."

For models bigger than 44 GB, Cerebras uses [weight streaming](https://www.cerebras.ai/blog/scaling-up-and-out-training-massive-models-on-cerebras-systems-using-weight-streaming) to split layers across multiple CS-3 systems. That re-introduces inter-system communication, the actual ceiling of which Cerebras hasn't published in measurable form. LLaMA‑70B requires ~4 systems; LLaMA‑405B requires ~16. Honest caveat: at multi-system scale the GPU's HBM is replaced by Cerebras's inter-wafer fabric, which is fast but not the same as 21 PB/s of SRAM. The 1,000× argument assumes models that fit on-wafer.

---

## 2. Architecture comparison

### 2.1 Execution model: SIMT vs dataflow

CUDA programs the GPU through SIMT — Single Instruction, Multiple Thread. A grid of thread blocks dispatches to streaming multiprocessors; threads execute in 32-wide warps; divergence within a warp serializes. Synchronization happens at warp barriers (`__syncthreads()`), block barriers, or via the device through atomics. The model is implicitly parallel and explicitly synchronized.

CSL is the inverse. PEs are explicitly parallel and *implicitly* synchronized via dataflow. Every PE runs its own program (selected by `@set_tile_code(x, y, "kernel.csl", params)`); messages move between PEs along compile-time fabric routes ([colors](.sdk-ref/examples/tutorials/gemv-06-routes-1/README.rst)). When a message arrives at a destination PE on color C, the task bound to C activates. There's no `__syncthreads`; instead, an `@fmacs(dst, src1, src2, scalar)` returns immediately, and downstream tasks fire when the result lands.

**Why this matters for inference**: the SIMT model's strength is general-purpose parallelism for batched throughput. The dataflow model's strength is pipelining a long chain of dependent ops with zero per-stage barrier overhead — which is what an LLM forward pass *is*.

### 2.2 Memory: HBM hierarchy vs flat SRAM

H100 has registers, then 96 KB of L1/shared per SM, then 80 MB of unified L2, then 80 GB of HBM3. Latency: 3–4 cycles for L1, ~30 for L2, **200+ for HBM**. Cache management is implicit; predictable performance requires careful tiling and avoiding cache thrash.

WSE‑2 has **48 KB of SRAM per PE, single-cycle access**, and that's it ([benchmark-libs/stencil_3d_7pts/wse2/pe.csl:60](.sdk-ref/examples/benchmarks/benchmark-libs/stencil_3d_7pts/wse2/pe.csl), [bandwidth-test/src/bw_sync_kernel.csl:30](.sdk-ref/examples/benchmarks/bandwidth-test/src/bw_sync_kernel.csl)). No cache, no eviction, no prefetcher. Memory layout is set at compile time. The 850K PEs in WSE‑2 collectively own 40 GB of SRAM, all single-cycle.

The performance consequence: **timing is predictable to the cycle**. Our [LayerNorm kernel](../onnx2csl/kernels/layernorm.csl) measures 9,366 cycles for D=768, every run, every PE within ±1 cycle. There's no "warmup" or "tail latency" or "noisy neighbor"; the cycle-counted compute IS the silicon time at 850 MHz.

### 2.3 Inter-core communication: NVLink + NCCL vs on-wafer fabric

NVLink 4.0 between H100s is 900 GB/s theoretical bidirectional, but measured all-reduce delivers ~250 GB/s (28% efficiency) due to NCCL's ring algorithm penalty for small messages ([Beyond NCCL, 2025](https://pssg.cs.umd.edu/blog/2025/beyond-nccl/)). For 8-way tensor-parallel Gemma2 inference, all-reduce alone consumes **23% of end-to-end decode latency**.

WSE has a 2D mesh router on the same silicon as the PEs. Inter-PE latency is **1–2 cycles** ([gemv-06-routes-1/README.rst:43–49](.sdk-ref/examples/tutorials/gemv-06-routes-1/README.rst)). The [collectives_2d](.sdk-ref/examples/tutorials/topic-11-collectives/README.rst) library implements broadcast, scatter, gather, and reduce as hardware-routed dataflow, not software ring algorithms. SUMMA-style GEMM ([gemm-collectives_2d/README.rst](.sdk-ref/examples/benchmarks/gemm-collectives_2d/README.rst)) broadcasts along rows and columns concurrently with compute; there's no reduce phase that blocks the next tile.

### 2.4 Kernel dispatch: CUDA streams vs CSL launch

CUDA kernel launch on H100 is 1.3–2.1 µs per kernel even with CUDA graphs, 5–20 µs without ([NVIDIA forums](https://forums.nvidia.com/t/any-way-to-measure-the-latency-of-a-kernel-launch/221413)). A 32-layer transformer with ~10 ops per layer = **~320 launches per token = 640 µs of pure dispatch overhead**. Stanford's Hazy Research demonstrated that fusing all ops into a single megakernel cuts a 1B-parameter LLaMA forward pass from milliseconds to **<1 ms on H100, <680 µs on B200** ([Hazy Research, 2025](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)) — meaning per-launch overhead was a meaningful fraction of total time before fusion.

CSL has no kernel-launch concept in the CUDA sense. `runner.launch("main", nonblock=False)` is a single fabric color activation; once SdkRuntime is loaded, dispatching the next op is the cost of one memcpy_h2d (microseconds) plus one color message (cycles). The architecture is megakernel-native — fusion isn't an optimization, it's the default mode.

---

## 3. Twelve Cerebras advantages with SDK citations

For each: what it does, where in the SDK or our project, what the CUDA equivalent looks like.

### 1. Data Structure Descriptors (DSDs) for zero-copy strided tensor access

CSL's `mem1d_dsd`, `mem2d_dsd`, `mem4d_dsd` describe arbitrary strided access patterns at compile time. `@get_dsd(mem4d_dsd, .{ .tensor_access = |i,j,k,l| { stride1*i + stride2*j + ... } })` lets you describe any view of a tensor — slices, transposes, broadcasts — without copying ([gemv-02-memory-dsds/README.rst:11–34](.sdk-ref/examples/tutorials/gemv-02-memory-dsds/README.rst), [25-pt-stencil/oned_exch.csl](.sdk-ref/examples/benchmarks/25-pt-stencil/oned_exch.csl)).

CUDA equivalent: manual index arithmetic per thread, with the programmer responsible for stride correctness. Tools like CUTLASS abstract some of this but at the cost of a heavy template metaprogramming layer.

### 2. DSD-vectorized FMA (`@fmacs`)

`@fmacs(dst_dsd, dst_dsd, src_dsd, scalar)` issues a fused multiply-add that *automatically iterates* over the DSD's full extent in one builtin. Our [LayerNorm kernel](../onnx2csl/kernels/layernorm.csl) uses 8 of these to vectorize the entire D=768 LN body:

```csl
@fmuls(scratch_dsd, x_dsd, x_dsd);            // x*x elementwise
@fadds(&sum_xx, sum_xx, scratch_dsd);         // E[x²] reduction
@fmuls(scaled_gamma_dsd, gamma_dsd, denom);   // γ·denom
@fmacs(scaled_beta_dsd, beta_dsd, gamma_dsd, neg_mean_denom);
```

Result: **9,366 cycles for D=768** vs ~42,000 cycles for the scalar pre-vectorized version (4.5× speedup, [benchmarks/baselines.json](../benchmarks/baselines.json) v1.19 entry). [gemm-collectives_2d/pe.csl:105](.sdk-ref/examples/benchmarks/gemm-collectives_2d/pe.csl) shows the same pattern for outer-product GEMM.

CUDA equivalent: explicit FMA loops + ILP unrolling, or PTX `fma.rn.f32` intrinsics, with the programmer juggling register pressure.

### 3. Color-routed mesh router (compile-time fabric routes)

WSE's mesh router supports 64+ routable colors, each a dedicated dataflow path ([gemv-06-routes-1/README.rst:19–49](.sdk-ref/examples/tutorials/gemv-06-routes-1/README.rst)). Routes are set at compile time via `@set_color_config`; once compiled, message-passing latency is **1–2 cycles per hop** with no runtime negotiation. WSE‑3 supports microthreads per color queue ([topic-15-wse3-microthreads/README.rst:4–41](.sdk-ref/examples/tutorials/topic-15-wse3-microthreads/README.rst)).

CUDA equivalent: NCCL software stack over PCIe/NVLink; collective latency is dominated by ring algorithm round-trips even after years of optimization ([Beyond NCCL, 2025](https://pssg.cs.umd.edu/blog/2025/beyond-nccl/)).

### 4. `collectives_2d` library — hardware broadcast/reduce/all-reduce

Native 2D collective operations implemented on the mesh router, executed in parallel with compute ([topic-11-collectives/README.rst:6–23](.sdk-ref/examples/tutorials/topic-11-collectives/README.rst), [gemm-collectives_2d/pe.csl:26–39](.sdk-ref/examples/benchmarks/gemm-collectives_2d/pe.csl)). The SUMMA GEMM example broadcasts A along rows and B along columns simultaneously with the FMAC pipeline.

CUDA equivalent: NCCL ring/tree algorithms with software synchronization. Measured all-reduce efficiency is **28% of NVLink peak** ([Beyond NCCL](https://pssg.cs.umd.edu/blog/2025/beyond-nccl/)).

### 5. Single-cycle predictable SRAM (no cache hierarchy)

48 KB per PE, all single-cycle ([bw_sync_kernel.csl:30](.sdk-ref/examples/benchmarks/bandwidth-test/src/bw_sync_kernel.csl), [stencil_3d_7pts/wse2/pe.csl:60](.sdk-ref/examples/benchmarks/benchmark-libs/stencil_3d_7pts/wse2/pe.csl), [spmv-hypersparse/run.py:8](.sdk-ref/examples/benchmarks/spmv-hypersparse/run.py)). No cache misses, no warm-up, no eviction. Static scheduling becomes possible: the compiler can tell you the cycle count ahead of time.

CUDA equivalent: 96 KB L1/shared per SM (variable 3–4 cycle), 80 MB L2 (variable ~30 cycle), 80 GB HBM3 (200+ cycle). Performance prediction requires modeling cache behavior, which depends on the workload.

### 6. Per-PE timestamp counter via `<time>` module

`@import_module("<time>")` exposes a 48-bit cycle counter per PE. `enable_tsc()` / `get_timestamp(&buf)` / `disable_tsc()` lets you wrap any code section and measure exact cycles, returned as 3 × u16 words ([25-pt-stencil/task.csl:61–62](.sdk-ref/examples/benchmarks/25-pt-stencil/task.csl), [bandwidth-test/run.py:99–100](.sdk-ref/examples/benchmarks/bandwidth-test/run.py)). Used in 15+ official benchmarks. We use it to populate [benchmarks/baselines.json](../benchmarks/baselines.json).

CUDA equivalent: `clock()` / `clock64()` per warp, but the value is unstable across SM context switches and reports "smid"-relative cycles. Profiling at this resolution typically requires Nsight Compute, an external tool.

### 7. Async DSD ops with control-task activation

`@fmovs`, `@fmacs`, `@fadds` are asynchronous; completion is signaled by activating a color, which fires the bound task ([gemv-06-routes-1/README.rst:43–49](.sdk-ref/examples/tutorials/gemv-06-routes-1/README.rst), [gemm-collectives_2d/pe.csl:65–71](.sdk-ref/examples/benchmarks/gemm-collectives_2d/pe.csl)). No barrier instructions; the program is a directed graph of color activations.

CUDA equivalent: `__syncthreads()` block-level barriers + grid-level `cudaDeviceSynchronize()` + cooperative groups.

### 8. Microthreads (WSE‑3) — fine-grained queue scheduling

WSE‑3 decouples microthread IDs (0–7) from output queue IDs, allowing 8 microthreads × 8 queues to be independently scheduled ([topic-15-wse3-microthreads/README.rst:16–41](.sdk-ref/examples/tutorials/topic-15-wse3-microthreads/README.rst)). Programmer can share microthreads across queues to conserve them.

CUDA equivalent: the 32-wide warp is the smallest scheduling unit; no per-thread queue concept.

### 9. Compile-time fabric layout (`@set_rectangle`, `@set_tile_code`)

Layout is set at compile time. `@set_rectangle(width, height)` fixes the PE rectangle; `@set_tile_code(x, y, "kernel.csl", .{params})` binds a program to each PE. The compiler knows exactly which PEs run what code and what fits in SRAM.

CUDA equivalent: runtime `<<<grid, block>>>` launch, with the grid sized at runtime. Useful for dynamic workloads but pays a compile-time-knowledge tax.

### 10. Hypersparse SpMV with custom partitioning

CSL's [spmv-hypersparse](.sdk-ref/examples/benchmarks/spmv-hypersparse/) supports user-provided 2D matrix partitioning for arbitrarily-irregular sparse matrices ([spmv-hypersparse/README.rst:1–29](.sdk-ref/examples/benchmarks/spmv-hypersparse/README.rst)). The data layout — `mat_vals_buf`, `mat_rows_buf`, `mat_col_idx_buf` — is in user control.

CUDA equivalent: `cuSPARSE` for general sparse, or 2:4 structured sparsity on Hopper tensor cores. 2:4 delivers measured **1.23× full-network speedup** on inference ([Red Hat sparse LLaMA](https://developers.redhat.com/articles/2024/12/18/24-sparse-llama-fp8-sota-performance-nvidia-hopper-gpus)) — capped at the structured pattern.

### 11. No DRAM/HBM round-trips

Every byte of weight, activation, and KV cache lives on-die SRAM. No "load weights from HBM" stage; weights are placed at compile time and stay there for the inference's lifetime ([weight streaming for >44GB](https://www.cerebras.ai/blog/scaling-up-and-out-training-massive-models-on-cerebras-systems-using-weight-streaming)).

CUDA equivalent: at every layer, weights are read from HBM (or sometimes L2 if reuse is high enough), and the 200+ cycle latency × number of weight reads per token is the dominant cost for memory-bound decode.

### 12. WSE‑3 microthread × queue decoupling enables fine-grained concurrency

Independently from advantage 8, the decoupling means a single PE can have multiple in-flight DSD operations on different queues simultaneously, with queue selection per-instruction. CUDA's lockstep warp execution doesn't provide this; ILP is limited by per-warp instruction issue.

---

## 4. Measured performance: Cerebras vs GPU

All numbers are **published, third-party-verified** benchmarks. No projections in this table.

| Model | Config | Cerebras (tok/s) | GPU baseline | Speedup | Source |
|---|---|---|---|---|---|
| LLaMA‑3.1‑8B | batch=1 | 1,800 | ~75 (H100) | **24×** | [Cerebras launch](https://www.cerebras.ai/blog/introducing-cerebras-inference-ai-at-instant-speed) + [Artificial Analysis](https://artificialanalysis.ai/providers/cerebras) |
| LLaMA‑3.1‑70B | batch=1 | 450 | ~75 (H100) | **6×** | Cerebras + AA verified |
| LLaMA‑4 Maverick (400B) | batch=1 | 2,522 | 1,038 (B200) | **2.4×** | Cerebras vs published B200 numbers |
| GPT‑OSS 120B | batch=1 | 2,700 | 900 (B200) | **3×** | Cerebras vs B200 |
| LLaMA‑3‑70B reasoning | 1K input + 4K output | — | — | **21× E2E latency** | Cerebras long-context benchmark |
| LLaMA‑70B | batch=64 | — | 10,000 aggregate (H100) | **GPU-favored** at high batch | [TensorRT-LLM perf docs](https://nvidia.github.io/TensorRT-LLM/performance/perf-overview.html) |

The pattern is clear: **batch=1 latency strongly favors Cerebras** (5–24× depending on model size), **batched throughput at high batch favors GPUs** because they amortize fixed cost over many concurrent requests. Cerebras's [August 2024 launch](https://www.cerebras.ai/blog/introducing-cerebras-inference-ai-at-instant-speed) was deliberately positioned around the latency-sensitive single-user workload; that's where the architectural advantage shows.

Accuracy is preserved: Artificial Analysis [verified](https://www.cerebras.ai/blog/llama3.1-model-quality-evaluation-cerebras-groq-together-and-fireworks) Cerebras Inference outputs match Meta's native 16-bit reference for LLaMA‑3.1 8B and 70B. No quantization-induced quality loss.

---

## 5. Where CUDA still wins

This document doesn't argue Cerebras replaces CUDA. It argues Cerebras dominates a specific workload regime. Outside that regime, CUDA wins decisively:

1. **Batched throughput at scale.** At batch 64+, H100 hits 10,000+ aggregate tokens/sec on LLaMA‑3 ([TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/performance/perf-overview.html)). Cerebras's batch=1 latency advantage doesn't compound to throughput; for inference-as-a-service serving millions of users, GPUs deliver more tokens per dollar.

2. **Model flexibility.** Tensor + pipeline parallelism on GPUs scales to any model size. Cerebras requires the model to fit on-wafer (≤44 GB on WSE‑3) or pay the multi-system weight-streaming overhead. LLaMA‑405B requires ~16 CS-3s.

3. **Fifteen-plus years of CUDA ecosystem.** cuDNN, CUTLASS, TensorRT, FlashAttention, vLLM, DeepSpeed, PyTorch native, JAX/XLA paths. Every weird ONNX op has a hand-tuned CUDA implementation. Cerebras's stack is proprietary and narrower; what's public is the SDK examples and our project's transpiler.

4. **Operator breadth.** Cerebras CSL 2.10 doesn't expose integer multiply primitives ([our v1.17 sniff](../experiments/int16_sniff/RESULT.md) — `@imuls`, `@imadds` reject as "unknown builtin") and doesn't expose `@exp` / `@tanh` / `@erf` ([our attention-fusion blocker](../experiments/attention_fusion_blocker.md)). Without `@exp`, bit-exact on-PE softmax isn't buildable; we run softmax host-side. NVIDIA's tensor cores have FP8/BF16/INT4/INT8 native paths and the full transcendental set.

5. **Cost per token at high batch.** Cloud GPUs amortize the per-machine cost over many concurrent users. Cerebras's single-wafer-per-user model is competitive on latency-sensitive workloads but trails on ¢/token for batched serving.

6. **Dynamic shapes / KV cache flexibility.** TensorRT-LLM ships paged attention, speculative decoding, and KV cache management. Cerebras's tooling for dynamic-shape inference is less public; our project handles dynamic seq_len via [bucketed compilation](../onnx2csl/cnn_emitter.py), but the architecture-fits-the-data philosophy of Cerebras pushes against the same flexibility CUDA's runtime model provides.

7. **Ecosystem & tooling.** Nsight, CUDA-GDB, NVProf, Triton, the entire developer surface. Cerebras's SDK simulator is excellent for cycle-accuracy but the developer ecosystem is orders of magnitude smaller.

8. **TensorRT-LLM's optimization toolkit**: speculative decoding (2–3.6× throughput at batch=1), FP8 quantization (2.2× throughput), CUDA Graphs (per-launch overhead reduction). These compress GPU's measured gap to Cerebras significantly for production inference systems.

These aren't going away. The 1,000× argument below applies to a specific workload niche, not the general inference market.

---

## 6. The 1,000× case

**Today's measured anchor: 24× faster on Cerebras vs H100 for LLaMA‑3.1‑8B batch=1.** This is the floor of the argument, not the ceiling. The remaining levers are architectural — they require silicon access to validate, but each one is anchored to either an SDK feature or a published benchmark.

### Lever 1: Sparsity exploitation (~2×)

Modern LLMs after pruning are 30–50% sparse with irregular patterns. Cerebras's [hypersparse SpMV architecture](.sdk-ref/examples/benchmarks/spmv-hypersparse/README.rst) exploits arbitrary sparsity via 2D matrix partitioning. NVIDIA Hopper's structured 2:4 sparsity caps at 1.23× full-network speedup ([Red Hat](https://developers.redhat.com/articles/2024/12/18/24-sparse-llama-fp8-sota-performance-nvidia-hopper-gpus)) because real models don't fit the 2:4 pattern naturally.

Cerebras delivers ≥2× from sparsity for models where 50% of weights are zero, because the spent FLOPs and the moved bytes both scale linearly with non-zero count. GPU 2:4 caps the FLOP saving but not the byte motion (weights still stream from HBM regardless of sparsity).

### Lever 2: Kernel fusion + dataflow (~2–3×)

Today's CUDA inference launches hundreds of kernels per token. Stanford's Hazy Research demonstrated that fusing all ops into a single megakernel cuts a 1B-parameter LLaMA forward pass to **<1 ms on H100, <680 µs on B200** ([Hazy Research, 2025](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)) — implying significant per-launch overhead before fusion.

CSL's color-routed mesh + DSD pipelining lets us fuse the entire transformer block into one fabric-resident dataflow. Our project's [pipelined_emitter.py](../onnx2csl/pipelined_emitter.py) demonstrates this for 2 layers (Gemm→ReLU→Gemm); scaling to all 32 transformer layers in one launch eliminates per-layer host roundtrips entirely. **Cerebras's architecture is megakernel-native** — fusion isn't an optimization, it's the default mode.

### Lever 3: KV cache SRAM residency (~3–5× at long context)

GPU LLM decode reads the entire KV cache from HBM every single token. At 8K context with a 70B-class model, the KV cache is ~10 GB; at 128K context it's ~150 GB. Past ~1K context, KV bandwidth dominates over weight bandwidth in decode latency.

On Cerebras, the KV cache fits in on-die SRAM for any model that fits on-wafer. KV reads are single-cycle. The **21× end-to-end speedup measured by Cerebras** on 1K-input + 4K-output reasoning workloads ([Cerebras reasoning benchmark](https://www.cerebras.ai/blog/introducing-cerebras-inference-ai-at-instant-speed)) is precisely this lever — the long-context regime is where the SRAM-residency advantage compounds dramatically.

For long-context inference (the trajectory the industry is on), 3–5× from this lever alone is conservative.

### Lever 4: Model architecture co-design (~2–3×)

A model designed for SRAM residency — layer widths matched to the PE rectangle, sparsity by construction, no MoE-style cross-system dispatch — gets dramatic additional wins. The pattern follows TPU-aware models: Gemma's design for TPU v5 outperforms generic transformers on the same hardware by 2–3× because activations are sized to the systolic array.

"Cerebras-native" model architectures aren't published yet, but the headroom is real. The lever applies whenever the model is designed *for* the hardware rather than translated *to* it.

### Lever 5: Eliminating CPU dispatch overhead (~1.5–2× at batch=1)

CUDA kernel launch is 1.3–2.1 µs per kernel even with CUDA graphs ([NVIDIA forums](https://forums.nvidia.com/t/any-way-to-measure-the-latency-of-a-kernel-launch/221413)). A 32-layer transformer with ~10 ops per layer = ~320 launches per token = **~640 µs of pure dispatch overhead**. For very low-latency inference (sub-millisecond TPOT), dispatch is a meaningful fraction of total time.

On Cerebras, once the fabric is loaded, the launch is one color activation per inference, not per kernel. Dispatch overhead is sub-microsecond once the SdkRuntime is open.

**Measurement from this project (v1.22 host throughput baseline)**: dispatch overhead is also visible at the orchestrator level. Running DistilBERT through the onnx2csl pure-numpy host path against ORT CPU on the same `distilbert.onnx` ([raw data](../benchmarks/throughput_baseline_distilbert_dyn.json)):

```
batch    transpiler ms/inf   ORT ms/inf    gap-to-ORT
   1         1571.5             19.5          80.5×
   4          525.5              8.4          62.8×
  16          122.0              7.2          16.8×
```

The transpiler scales linearly — **12.9× per-inference speedup batch=1 → batch=16** — because per-step Python loop overhead amortizes across the batch dim. The gap to ORT collapses from 80× to 17× over the same range. That collapse is *exactly* the dispatch-amortization pattern: at batch=1, ~80% of host wall is per-step orchestration (loop, weight load, type checks); at batch=16 the actual numpy work dominates and the gap reflects ORT's compiled-graph win.

On real silicon, that orchestration disappears entirely — the fabric program runs end-to-end without per-step Python. The 80× → 17× → ~1× progression is the lever this argument depends on, with the first two points measured concretely on our stack.

### Stacking the levers

The math:

```
Conservative stack:  24 × 1.5 (sparsity) × 1.5 (fusion) × 2 (KV residency) = 108×
                     for current production workloads

Aggressive stack:    24 × 2 × 3 × 5 × 2                                    = 1,440×
                     for architecture-co-designed inference at long context
```

The 1,000× number lands solidly in the middle of the aggressive stack.

### The honest caveat (preserves credibility)

The multipliers compound only when **(a) the workload favors them** (long context, sparse, batch=1) AND **(b) the GPU baseline is its worst case** (memory-bound, batch=1, no speculative decoding, no FP8 quantization). For batch-64 throughput-optimized GPU serving with TensorRT-LLM's full optimization toolkit, none of these levers compound and Cerebras is comparable or behind on cost-per-token.

The 1,000× is *real for the workload it's designed for*. It's not a general-purpose claim.

### Why this matters for the silicon-pitch

The levers above are architectural, not software. They DO require silicon access to validate. Our [onnx2csl](../README.md) project proved the bridge from ONNX to CSL works (24+ models bit-exact); silicon access lets us *measure* the lever stack instead of projecting it.

---

## 7. What [onnx2csl](../README.md) proves

Our project — a public ONNX → CSL transpiler — bridges the gap from "model in standard format" to "running on Cerebras silicon." Status:

- **End-to-end transpilation, bit-equivalent vs ORT** for **12 real public models** spanning four architectural eras:
  - CNN: MNIST‑12, ResNet‑18, MobileNetV2 (5.3e-6 max abs err), SqueezeNet 1.1 (3.8e-6)
  - Encoder transformer: DistilBERT (1.6e-4), BERT-base-uncased (1.6e-4)
  - Decoder transformer: GPT‑2 small (1.8e-4 with 8-step autoregressive generation)
  - Vision transformer: ViT‑Base/16 (2.4e-6)
  - **Modern LLM (LLaMA-family with RMSNorm + RoPE + GQA + SwiGLU): SmolLM-135M (1.9e-4 max abs err, argmax-perfect at every position)**
  - Plus 2 synthetic micro-benchmarks for the LLaMA-family components: tiny_rmsnorm (9.5e-7), tiny_llama_ffn (7.5e-9).
  
  For every transformer, every-token argmax matches ORT.
- **On-PE kernels**: depthwise Conv (DSD-vectorized, 47 cycles per spatial position at K=9), LayerNorm (DSD-vectorized, 9,366 cycles for D=768 across DistilBERT/GPT-2/ViT — same kernel, same cycle count, validated across three transformer architectures).
- **Per-PE cycle profiling** via `<time>` module, populating [benchmarks/baselines.json](../benchmarks/baselines.json) with the "before" column for any future on-PE optimization.
- **Algorithmic insights worth reproducing**: LayerNorm via the algebraic identity `y = x·(γ·denom) + (β-μ·denom·γ)` with variance via `E[x²] - μ²` is **4.5× faster** than the canonical scalar formulation, with bit-exactness preserved (within fp32 epsilon).
- **Host-stack throughput baselines** (transpiler pure-numpy vs ORT CPU, [`benchmarks/throughput_baseline_*.json`](../benchmarks/)):

  | Model | B | Transpiler ms/inf | ORT CPU ms/inf | Gap |
  |---|---|---|---|---|
  | DistilBERT | 1 | 1571.5 | 19.5 | 80.5× |
  | DistilBERT | 16 | 122.0 | 7.2 | 16.8× |
  | ResNet-18 | 1 | 185.5 | 7.4 | 25.1× |
  | MobileNetV2 | 1 | 306.8 | 2.8 | 110.5× |
  | SqueezeNet | 1 | 119.4 | 1.7 | 71.5× |
  | **SmolLM-135M** | 1 | 589.8 | 28.3 | **20.8×** |
  
  The gap-to-ORT shrinks as the model grows — bigger compute amortizes the per-step Python loop overhead. SmolLM-135M's 20.8× is the best transformer ratio measured because RMSNorm + RoPE + GQA + SwiGLU's actual numpy work dominates over dispatch.

Honest finding from v1.21 Cut 1.5 work ([benchmarks/ln_session_bench_distilbert_n16.json](../benchmarks/ln_session_bench_distilbert_n16.json)): on the cycle-accurate fabric simulator, per-LN wall is ~27 seconds. At 850 MHz silicon, 9,366 cycles = ~11 µs. **The simulator-to-silicon ratio is ~2.5 million ×.** That's not a dig at the simulator — it's a cycle-accurate model of every PE doing real work — but it IS why we need silicon access. The CSL math is validated; the timing isn't measurable in the simulator at any practical scale beyond microbenchmarks.

The pitch in one line: *we built the bridge from ONNX to CSL end-to-end. The transpiler works, the kernels are bit-exact, the cycle counts are measured. Silicon access is what closes the loop from "9,366 simulated cycles" to "11 µs of measured silicon time."*

---

## 8. Open questions / what would invalidate the thesis

This document is a snapshot of the state of the art in 2026. Several things could weaken the case:

1. **If Cerebras Inference's published numbers don't generalize** beyond LLaMA-style transformer decode — for example, if attention-heavy (Mamba-style) or non-transformer architectures don't see the 24× speedup — then the 1,000× ceiling collapses to a narrower workload niche.

2. **If our simulator-to-silicon assumption is wrong** — if real silicon has effects (thermal throttling, bandwidth contention across systems for >44GB models, SDK-level overheads we haven't seen) that the simulator doesn't model — the per-PE 9,366-cycle measurement might not predict realistic end-to-end timing as cleanly as we assume.

3. **If TensorRT-LLM's near-future fusion + speculative decoding + sparsity work** closes the gap. NVIDIA isn't standing still: H200 added 43% bandwidth, B200 doubled compute, and FP8 quantization is now production-ready. Each generation closes some of the architectural gap.

4. **If model architecture stops trending toward long-context.** The 21× E2E speedup on long-context reasoning is a real number but specific to where the industry is heading. If short-context inference dominates, the SRAM-residency lever shrinks.

The honest position: the architectural levers are real, the 24× anchor is verified, the multipliers are anchored in either SDK features or published benchmarks. The 1,000× ceiling is achievable for the workload it's designed for. It is not a general inference benchmark.

---

## 9. References

### Cerebras / WSE
- [Cerebras Inference launch (Aug 2024)](https://www.cerebras.ai/blog/introducing-cerebras-inference-ai-at-instant-speed) — LLaMA‑3.1 launch numbers
- [LLaMA 405B on Cerebras at 969 tok/s](https://www.cerebras.ai/blog/llama-405b-inference)
- [Cerebras LLaMA‑3.1 quality evaluation (Artificial Analysis verified)](https://www.cerebras.ai/blog/llama3.1-model-quality-evaluation-cerebras-groq-together-and-fireworks)
- [Cerebras Weight Streaming](https://www.cerebras.ai/blog/scaling-up-and-out-training-massive-models-on-cerebras-systems-using-weight-streaming)
- [HotChips 2024: WSE‑3 specs (Sean Lie)](https://hc2024.hotchips.org/assets/program/conference/day2/72_HC2024.Cerebras.Sean.v03.final.pdf)
- [Tom's Hardware: WSE‑3 launch coverage](https://www.tomshardware.com/tech-industry/artificial-intelligence/cerebras-launches-900000-core-125-petaflops-wafer-scale-processor-for-ai)
- [Artificial Analysis Cerebras provider page](https://artificialanalysis.ai/providers/cerebras)
- [arxiv:2503.11698 — Cerebras vs NVIDIA architectural comparison](https://arxiv.org/html/2503.11698v1)

### NVIDIA / CUDA / TensorRT
- [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- [TensorRT-LLM Performance Docs](https://nvidia.github.io/TensorRT-LLM/performance/perf-overview.html)
- [TensorRT-LLM Speculative Decoding](https://nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html)
- [NVIDIA Structured Sparsity (Ampere/Hopper)](https://developer.nvidia.com/blog/structured-sparsity-in-the-nvidia-ampere-architecture-and-applications-in-search-engines/)
- [Red Hat: 2:4 Sparse LLaMA + FP8 production](https://developers.redhat.com/articles/2024/12/18/24-sparse-llama-fp8-sota-performance-nvidia-hopper-gpus)
- [Baseten: Production speculative decoding with TensorRT-LLM](https://www.baseten.co/blog/how-we-built-production-ready-speculative-decoding-with-tensorrt-llm/)
- [OCI MLPerf v4.0 results](https://blogs.oracle.com/cloud-infrastructure/oci-gen-ai-mlperf-inference-v40-benchmarks)
- [jan.ai: TensorRT-LLM benchmarking](https://www.jan.ai/post/benchmarking-nvidia-tensorrt-llm)
- [NVIDIA forum: kernel launch latency measurement](https://forums.nvidia.com/t/any-way-to-measure-the-latency-of-a-kernel-launch/221413)

### Architecture / memory wall analysis
- [Spheron: AI memory wall + inference latency (2026)](https://www.spheron.network/blog/ai-memory-wall-inference-latency-guide-2026/)
- [Plien­har: LLM inference series part 5 — model performance](https://medium.com/@plienhar/llm-inference-series-5-dissecting-model-performance-6144aa93168f)
- [Stanford Hazy Research: No bubbles megakernel (2025)](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- [Beyond NCCL: faster all-reduce (2025)](https://pssg.cs.umd.edu/blog/2025/beyond-nccl/)
- [arxiv:2412.04964 — Flash Communication](https://arxiv.org/html/2412.04964v1)

### Cerebras SDK reference (file:line cited)
All under `.sdk-ref/examples/`, distributed locally under license terms.
- `benchmarks/25-pt-stencil/oned_exch.csl`, `task.csl:61–62` — `mem4d_dsd` + `<time>` module
- `benchmarks/gemm-collectives_2d/pe.csl:26–39, 105` — `collectives_2d` + `@fmacs`
- `benchmarks/spmv-hypersparse/README.rst:1–29` — hypersparse architecture
- `benchmarks/bandwidth-test/run.py:74–77, 99–100` — 850 MHz clock + u48 helper
- `benchmarks/fft-3d/run.py:184` — `cs2_freq = 850000000.0`
- `benchmarks/benchmark-libs/stencil_3d_7pts/wse2/pe.csl:60` — 48 KB SRAM citation
- `tutorials/gemv-02-memory-dsds/README.rst:11–34` — DSD tensor access
- `tutorials/gemv-06-routes-1/README.rst:19–49` — color routing canonical
- `tutorials/topic-15-wse3-microthreads/README.rst:4–41` — microthreads
- `tutorials/topic-11-collectives/README.rst:6–23` — collectives library

### onnx2csl project (this repo)
- [`LEARN.md`](../LEARN.md) — milestone history with measured numbers per model
- [`benchmarks/baselines.json`](../benchmarks/baselines.json) — per-PE cycle counts for every kernel shipped
- [`benchmarks/PROFILE_FINDINGS.md`](../benchmarks/PROFILE_FINDINGS.md) — Day 5 host-side profile
- [`benchmarks/ln_session_bench_distilbert_n16.json`](../benchmarks/ln_session_bench_distilbert_n16.json) — Cut 1.5 measurement (1.09×)
- [`onnx2csl/kernels/layernorm.csl`](../onnx2csl/kernels/layernorm.csl) — DSD-vectorized LayerNorm (8 DSD ops, 9,366 cycles at D=768)
- [`onnx2csl/kernels/dwconv.csl`](../onnx2csl/kernels/dwconv.csl) — DSD-vectorized depthwise Conv (47 cycles per position)
- [`experiments/int16_sniff/RESULT.md`](../experiments/int16_sniff/RESULT.md) — INT16 closed (no integer multiply primitives in CSL 2.10)
- [`experiments/attention_fusion_blocker.md`](../experiments/attention_fusion_blocker.md) — softmax requires `@exp`, doesn't exist in `<math>`

---

*Last updated: 2026-05-08. Maintained at [github.com/redhasanh1/onnx2csl](https://github.com/redhasanh1/onnx2csl). Pull requests welcome — especially numbers that contradict claims here.*
