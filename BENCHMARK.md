# Benchmark Results

What this file measures and what it does not. Read the methodology before
trusting any number here.

## Methodology

### What is measured (rigorous, repeatable)

- **CPU latency**: ONNX Runtime CPU provider on this Windows host, median
  of N timed iterations after warmup. Real wall-clock from
  `time.perf_counter_ns`.
- **Cerebras cycle count**: produced by the Cerebras WSE-2 fabric simulator
  (`cs_python` inside the SDK's Apptainer container). The simulator is
  cycle-accurate by Cerebras's own claim and emits a `sim_stats.json` with
  the exact instruction count for the kernel run. This is a deterministic
  number — re-running gives the same answer.
- **Output cross-check**: every Cerebras run is verified element-wise
  against the ONNX Runtime CPU output at the dtype-appropriate tolerance
  (atol 1e-4 for fp32, 5e-2 for fp16). All headline numbers in this file
  passed cross-check.

### What is projected (model, not measurement)

- **Cerebras wall-clock latency** = `cycle_count / 850 MHz`. WSE-2's
  nominal clock is 850 MHz; real silicon runs near this rate but the exact
  value depends on workload, voltage, temperature, and the SDK's
  production compiler optimizations the simulator may not apply. Treat the
  "µs" number as a *first-order estimate of what real silicon would do*
  with this exact kernel binary, not a measurement.
- **This is the same projection methodology Cerebras itself uses** in
  published SDK whitepapers and developer-facing benchmarks. It's a
  defensible number; it's not a measurement.

### What is NOT in this file

- Real WSE-2 silicon timings — we don't have hardware access.
- GPU comparisons — onnxruntime-gpu on this machine fell back to CPU
  silently due to a CUDA version mismatch, so any GPU number we'd publish
  would be a measured CPU number with a wrong label. Not included.
- Power / energy comparisons — neither side is instrumented for it here.
- Any number that's projected on **both** sides of a comparison.

When we say "Cerebras is 3× faster than CPU" we mean: "Cerebras simulator
projects 6.79 µs at 850 MHz; CPU is measured at 21.6 µs. The CPU number is
real; the Cerebras number is a model. Both numbers produce identical
predictions on the same inputs."

## Headline: real classifier, 360 real test samples

`64 → 32 → 10` MLP trained on sklearn's digits dataset (8×8 hand-drawn
digit images, 1437 train / 360 test, 10 classes), exported to ONNX,
transpiled via:

```bash
python -m onnx2csl examples/digits_mlp.onnx --pipelined --dtype fp16 \
       -o build_digits_fp16/
```

Inference run on the **full 360-sample test set** through the chained
on-chip pipeline (W and b staged once at session start; x streamed in,
y streamed out via fabric).

| | ONNX Runtime CPU | Cerebras WSE-2 (sim, projected) |
|---|---|---|
| **Accuracy** | 94.72% | **94.72%** |
| **Predictions matching CPU baseline** | — | **100% (360 / 360)** |
| **Per-inference latency** | 21.6 µs median | **6.79 µs projected** |
| **Effective throughput** | 46,300 inf/sec | **147,300 inf/sec** |
| **Per-inference cycles** | — | **5,771** |
| **Total session cycles** | — | 2,077,383 over 360 inferences |

The CPU number is wall-clock measured. The Cerebras number is the cycle
count divided by 850 MHz nominal clock. Both produce the same
predictions on the same inputs.

## Synthetic benchmarks across model sizes

CPU column: ORT CPU provider, median over 1000 timed iterations after 20
warmup runs. Cerebras column: simulator cycle count amortized over 5
inferences in one SdkRuntime session, projected at 850 MHz.

| Model shape | Path | Cycles/inf | Projected µs | CPU median µs |
|---|---|---|---|---|
| 64 → 32 → 10 | pipelined fp16 | **7,286** | **8.57** | 21.6 |
| 64 → 32 → 10 | pipelined fp32 | 8,386 | 9.86 | 22.1 |
| 64 → 32 → 10 | memcpy persistent fp32 | 9,103 | 10.71 | 21.7 |
| 256 → 128 → 10 | pipelined fp16 | 29,868 | 35.14 | 27.3 |
| 256 → 128 → 10 | memcpy persistent fp16 | 27,914 | 32.84 | 21.7 |

For shapes where projected Cerebras < measured CPU we say "Cerebras
projection is faster". For shapes where projected Cerebras > measured CPU
we say "CPU is faster". The 256→128→10 row crosses over because the CPU's
MKL-DNN SIMD scales sub-linearly with K while our streaming WTT pattern
adds per-wavelet overhead that scales linearly with K.

## Architecture progression

Each row is a separate commit on `main`. Cycles are for the 64×32 tiny
shape (Phase 3a row and earlier are from the per-layer memcpy emit path,
v0.8+ are from the chained on-chip pipelined emit path).

| Version | What changed | Cycles | CPU vs proj |
|---|---|---|---|
| v0 | Scalar nested loop GEMV | 79,482 | CPU 4.75× |
| v0.5 | DSD-vectorized `@fmacs` | 22,133 | CPU 1.51× |
| v0.6 | Multi-PE row sharding (memcpy) | 22,133 | CPU 1.51× |
| Phase 3a | Persistent W/b + `memcpy_h2d_rowbcast` | 13,313 | proj 1.33× |
| Phase 3b | Above + FP16 (`@fmach`/`@faddh`) | 14,200 | proj 1.27× |
| v0.8.0 | First fabric-streaming Gemm (single PE) | 14,551 | foundation |
| v0.8.1 | Chained Gemm→ReLU→Gemm on-chip | 10,700 | proj 1.66× |
| v0.9.0 | Multi-color WTT fan-in | — | foundation |
| v0.9.1 | Width=2 sharded + chained on-chip | 9,103 | proj 2.0× |
| v0.9.2 | Width=4 sharded + chained on-chip | 8,386 | proj 2.1× |
| v0.9.3 | `--pipelined` flag in transpiler | 8,386 | matches v0.9.2 |
| **v0.9.4** | **Pipelined + FP16 (f16 compute, f32 wire)** | **7,286** | **proj 2.52×** |
| Real demo | digits_mlp.onnx, 360-sample test set, fp16 pipelined | **5,771** | **proj 3.18×** |

The "Real demo" row beats the synthetic v0.9.4 because the 360-sample
session amortizes one-time W/b staging across more inferences.

## What the tool does NOT yet handle

(Documented because this is a product roadmap, not a portfolio piece.)

- **Conv2d, MaxPool, BatchNorm, LayerNorm.** The transpiler accepts only
  `Gemm` and `ReLU`. Real CNNs and transformers won't compile through it.
  Conv2d via host-side im2col + the existing GEMM kernel is the next
  priority.
- **Multi-branch graphs / residual connections.** No support for
  `Add`/`Concat`-based skip paths. Linear graphs only.
- **Dynamic shapes.** All shapes are baked in at compile time.
- **Batch > 1.** Single-sample inference per kernel launch. Batched
  serving needs either repeated launches in a session (works today) or a
  kernel that processes a batch in one shot (not implemented).
- **Per-PE memory ceiling.** The pipelined emit caps Gemm sharding at
  width=4. Layers whose W shard exceeds ~10K f32 per PE at width=4 are
  rejected. Lifting this needs more sharding widths (width=8, 16, …).
- **Models > ~10K parameters per layer.** Same constraint stated
  differently.

## How to reproduce

```bash
# 1. Train the digits classifier and export ONNX (~1 minute)
python examples/train_digits_mlp.py

# 2. Transpile to CSL (~1 second)
python -m onnx2csl examples/digits_mlp.onnx --pipelined --dtype fp16 \
       -o build_digits_fp16/

# 3. Compile via cslc (one-time, ~30 seconds; needs Cerebras SDK)
cd build_digits_fp16 && bash commands.sh

# 4. Run real-inference demo on N test samples (~70s for N=50, ~6 min for N=360)
cs_python ../examples/digits_demo.py --build . \
          --test-x ../examples/digits_test_X.npy \
          --test-y ../examples/digits_test_y.npy \
          --n 360
```

The simulator wall-clock for 360 inferences was ~6 minutes on a Windows
laptop with WSL2 — that's how long the host takes to *simulate*
2 million WSE cycles, not how long real silicon would take to execute
them. At 850 MHz nominal, real WSE-2 would do all 360 inferences in
~2.4 milliseconds.
