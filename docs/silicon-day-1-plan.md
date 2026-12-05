# Silicon Day 1 — what to measure first

*Author: Hasan Iqbal · For: the morning silicon access lands*

This is a checklist for the first day on real Cerebras hardware. The goal is to convert *projected* per-PE cycle counts (measured in the SDK simulator) into *measured* silicon timing. Every line below ties to a specific number already in `benchmarks/baselines.json` so the loop "projection → silicon → reported result" can close the same day access opens.

## Before the session — verify access

1. Confirm SSH / portal access to a CS-2 or CS-3 (whatever was provisioned).
2. Confirm `cs_python` and `cslc` are available, and which SDK version (the simulator side runs 2.10.0 — silicon side may differ).
3. Confirm I can `apptainer exec` the SDK SIF on the appliance (different from WSL — silicon path may not need staging).
4. `git clone` this repo onto the appliance host (or whatever the allowed path is). All builds are emit-on-demand, so cloning + rebuilding from `public_models/*.sh` should reproduce everything.

## Hour 1 — sanity check the simplest kernel ever shipped

**Target: validate the simulator's projection by 100× compared to `0.85 GHz × 9,366 cycles = 11.0 µs`.**

```bash
cd build_distilbert_lnpe/layernorm_0/n16
bash commands.sh                    # cslc compile (likely cached)
cs_python run_layer.py --input _tmp_in.npy --output _tmp_out.npy
```

The kernel reports `per-PE cycles: max= ... min= ... mean= ...`. Expect 9,366 cycles per PE on N=16 D=768 (the v1.19 baseline). At 850 MHz silicon that is 11.02 µs; on the simulator I measured ~27 seconds wall-clock per call. If silicon delivers 11 µs ±20%, **the entire baselines table validates by extension.**

Capture: per-PE cycle distribution + wall-clock time. Compare to `benchmarks/baselines.json` row "layernorm_smoke (v1.19 DSD-vectorized, BERT-scale)" (entry index 4).

## Hour 2 — depthwise Conv on real silicon

**Target: validate v1.20 Day 1 number (47 cycles per spatial position).**

```bash
cd build_single_dw_onpe          # if absent: regenerate from examples/single_depthwise.onnx
bash commands.sh
cs_python run_layer.py --input _tmp_in.npy --output _tmp_out.npy
```

This is the simplest on-PE kernel in the project (1×C PE strip, K=9 FMAs per PE). Expect ~47 cycles per spatial position; 256 positions per call = 12,032 cycles total per launch. Compare to `baselines.json` row "single_depthwise (v1.20 DSD-vectorized)" (index 6).

Why second instead of first: depthwise has the smallest PE-rectangle (1×8) so the launch overhead is the largest fraction. If LayerNorm validates and depthwise doesn't, that signals launch overhead is meaningfully different on silicon than I projected.

## Hour 3 — full-model dispatch loop, untimed

**Target: prove DistilBERT runs on silicon end-to-end through Cut 1.5's persistent-session driver.**

```bash
python build_distilbert_lnpe/run.py --input _x.npz --output _y.npy
# (no --host-only — let LN-on-PE actually fire)
```

On silicon, the persistent `cs_python` session driver opens **once**, then 14 LayerNorm calls go through the same `SdkRuntime` via JSONL. In the simulator this took 14 × ~27s ≈ 6 minutes; on silicon it should be **under one second** (14 × 11 µs ≈ 0.15 ms of compute + whatever PCIe round-trip costs).

**This is the headline measurement.** If it works:
- All 12 bit-exact models from `README.md` are now silicon-validated for the LN-on-PE path.
- The 80×→20× host-stack gap-to-ORT pattern (lever 5 in `docs/inference-architecture-cerebras-vs-cuda.md`) collapses to a measured silicon ratio.
- Bit-exactness vs ORT comes for free since the kernel is byte-identical to the simulator path.

## Hour 4 — the gap-to-ORT measurement

**Target: a real Cerebras-vs-NVIDIA number, not a CPU-host-vs-CPU-host one.**

```bash
# Cerebras side
time python build_distilbert_lnpe/run.py --input _x.npz --output _y.npy

# NVIDIA reference (run on whatever GPU is available — H100/A100/T4/CPU all OK,
# state which one)
python -c "
import time, onnxruntime as ort, numpy as np
sess = ort.InferenceSession('public_models/distilbert_simp.onnx',
    providers=['CUDAExecutionProvider'] if ort.get_available_providers()
    else ['CPUExecutionProvider'])
x = np.load('build_distilbert_lnpe/_x.npz')
feed = dict(x)
for _ in range(3): sess.run(None, feed)  # warmup
t0 = time.perf_counter()
for _ in range(10): sess.run(None, feed)
print((time.perf_counter() - t0) / 10 * 1000, 'ms/inf')
"
```

Capture both sides. The expected ratio:
- **24× faster** for batch=1 small-transformer if the model fits on-wafer (Cerebras Inference's published LLaMA-3.1-8B vs H100 number, [Artificial Analysis verified](https://artificialanalysis.ai/providers/cerebras))
- DistilBERT at 66M is well under-wafer; this should comfortably hit silicon's compute-bound regime since SRAM-resident decode has no HBM wall.

If the measured ratio is anywhere in the 5×-50× range, **the 1,000× document's "stacked levers" framing has its anchor**. If it's noticeably outside, the doc gets honest-updated with the real number that day.

## Hour 5 — SmolLM-135M end-to-end (the modern-LLM test)

**Target: prove the LLaMA-family path works on silicon.**

```bash
bash public_models/fetch_smollm.sh 16   # if not already cached on the appliance
python -m onnx2csl public_models/smollm_simp.onnx -o build_smollm --cnn
python build_smollm/run.py --input _x.npz --output _y.npy
```

SmolLM is the *first* modern LLM (RMSNorm + RoPE + GQA + SwiGLU) the transpiler shipped against (v1.27, max abs err 1.9e-04 vs ORT). On silicon, expect:
- LayerNorm-equivalent path: same 9,366 cycles per RMSNorm call (the kernel is shape-equivalent to the LN one), 61 calls per inference = ~672µs of LN compute.
- Total inference: depends on Gemm/MatMul on-PE coverage. For now Gemms still go through `call_cs_python_layer` (per-call subprocess); on silicon the per-call overhead is the SDK roundtrip (microseconds) instead of the WSL Apptainer mount (seconds).

This validates the architectural-coverage claim. The lever-1 sparsity multiplier (~2× from `docs/inference-architecture-cerebras-vs-cuda.md`) doesn't apply yet (model isn't pruned) but the rest of the lever stack does.

## Stretch — same workload at batch=4, 16, 64

If hours 1-5 go cleanly:

```bash
python build_distilbert_lnpe/run.py --input _x_b4.npz --output _y.npy
python build_distilbert_lnpe/run.py --input _x_b16.npz --output _y.npy
```

The host-stack throughput baseline (`benchmarks/throughput_baseline_distilbert_dyn.json`) showed the gap-to-ORT collapse 80×→17× as batch grew on CPU. **Silicon should show the inverse pattern**: lever-5 (CPU dispatch overhead) is fully eliminated, so the batched-throughput-favoring case for GPUs (covered in section 5 of the comparison doc) shifts depending on the workload.

## What to write up at end of day

1. Update `benchmarks/baselines.json` rows: per-PE cycles get a "silicon_measured_us" field next to the projected one.
2. Update `docs/inference-architecture-cerebras-vs-cuda.md` Section 4 (measured perf) with one row from your own measurements (Cerebras side: build_distilbert_lnpe end-to-end, ms/inf; GPU side: whatever's available).
3. New file `docs/silicon-day-1-results.md` capturing: what worked, what was different from simulator projections, anything surprising.
4. Tag the commit `silicon-day-1` so it's findable later.

## What NOT to do on day 1

- **No new kernels.** The point is validation, not feature work. If the sim baseline holds on silicon, every existing kernel projection becomes a measured number; no new code to write.
- **No optimization.** If a kernel runs slower than projected, document it. Don't try to fix the same day — that's day 2+ work.
- **No model surgery.** All models in `README.md` are bit-exact via `--host-only`. The silicon path is just exercising the on-PE LN kernel through the existing dispatch.
- **No silicon-vs-GPU benchmark publication.** Whatever number lands, sit on it for at least 24 hours before sharing externally. It's worth getting a second run or two and verifying with whoever owns the system.

## Risk checklist

- **Silicon SDK version mismatch.** If the appliance runs a newer SDK than 2.10.0, some CSL primitives may have changed. Check `<time>` module API hasn't moved (verified in 2.10 across 15+ benchmarks; should be stable).
- **Apptainer vs native cs_python.** WSL development used Apptainer-wrapped cs_python; silicon may use a different host-runtime path. Cut 1.5's persistent session driver works either way (it's just `subprocess.Popen(["cs_python", ...])`); just need to verify the binary is on PATH.
- **GPU baseline availability.** If no NVIDIA GPU is on the appliance, the gap-to-ORT measurement uses ORT CPU, which is the same baseline already in `throughput_baseline_*.json` — still useful for the 80×→silicon collapse but less press-worthy than vs-H100.
- **Static_inputs.npz handling.** Some builds (MobileNetV2, ViT) have `static_inputs.npz` with folded-constant tensors. Confirm these are present on the appliance after `git clone` (they're committed for these specific builds, gitignored for transformer ones).

## References

- `benchmarks/baselines.json` — every per-PE cycle projection and the corresponding silicon-measurement field to fill in.
- `docs/inference-architecture-cerebras-vs-cuda.md` — section 7 has the 12-model bit-exact list + throughput table that this day's results plug into.
- `LEARN.md` — milestone history; useful for "why was X built this way" questions.
- `tests/` — pytest suite. `pytest tests/ -v` should show 13 passing on the appliance after `pip install -r requirements.txt`.
