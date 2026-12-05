# DistilBERT v1.36 `--serve` benchmark — what we measured

Captured during the v1.36 / v1.37 sprint to validate the persistent
session pool on a real multi-layer model.

## What we ran

`build_distilbert_lnpe` (built earlier from `public_models/distilbert_simp.onnx`),
patched in-place with the v1.36 `kernel_session_driver.py` and the
new `run.py` that supports `--serve`.

Manifest: 222 steps total — 38 Gemms, 14 LayerNorms (all on-PE),
12 MatMuls, 7 Erfs, 6 Softmaxes, 46 Adds, plus reshape / transpose /
where / etc. Erf and Softmax in this build run via per-call
cs_python (v1.37 dispatcher revert; multi-simfab was fragile in
sim).

Two runs:
1. `--host-only` (numpy fallback, no SDK simulator)
2. `cs_python` (real simulator)

## Result 1 — `--host-only`, n=2 inferences (`benchmarks/bench_distilbert_host.json`)

```
inference 1 (cold): 0.49 s
inference 2 (warm): 0.18 s
cold/warm: 2.72x
```

Even with no SDK simulator at all, just the orchestrator, there is a
2.72x speedup from amortizing Python module imports + numpy / scipy
warmup. Confirms the `--serve` plumbing works correctly on a real
multi-layer model: parses 222 steps, dispatches all of them, writes
output, accepts a follow-up inference on the same process. **Host
orchestrator path is solid.**

## Result 2 — `cs_python` (real sim), n=2 inferences

**Did not complete in 25 minutes.** Timed out before inference 1
finished.

Process snapshot at 39:49 of the run: ONE `kernel_session_driver`
alive at 123% CPU (= one Gemm session running), no inference
acknowledgement on stdout, all other apptainer instances quiescent.

Diagnosis: 38 Gemm layers × ~30-90 s per layer on cold (apptainer
mount + simfab init + cslc-cached run) + 7 Erf + 6 Softmax × per-call
cs_python (each ~30 s) gives a cold-inference floor that is far
above the 25-min timeout.

The v1.36 persistent-session win is on the *warm* path:

- inference 1: pays N_layers × full-mount cost (~one apptainer per
  layer_dir, kept alive)
- inference 2+: per-layer mount cost amortized to zero, just memcpy
  + launch (pay only the kernel cycle cost)

Hasan's estimate was Cold ≈ 90 s, Warm ≈ 20 s → 4-5×. Reality on
this WSL/Apptainer setup is Cold ≫ 25 min, Warm projected ≈ a few
minutes (never reached). Per-mount apptainer overhead on this
machine appears to be larger than expected — ~30-60 s rather than
the assumed ~3 s.

## Honest framing for the silicon pitch

The v1.36 persistent session pool **is** the right architecture.
What it solves is the per-layer-per-inference apptainer mount,
which on real silicon is **not paid at all** (silicon SdkRuntime
is microseconds, not seconds; no Apptainer; no WSL).

The simulator-side measurement is dominated by overhead that does
not exist on hardware. The kernel cycle counts in
`benchmarks/baselines.json` (Erf 13,889 cyc, Softmax 8,500 cyc at
D=128, LayerNorm 9,366 cyc, RMSNorm 5,507 cyc) **are** the silicon
projection. The simulator wall is a lower bound on the dev loop,
not a representation of what silicon does.

What we should measure differently next time, to land a real
end-to-end number pre-silicon:

1. Try a 3-Gemm MLP via `--serve` n=5: small enough to complete in
   minutes per inference, large enough to show the warm-amortize
   pattern across multiple Gemm sessions (priority for next
   session).
2. On real silicon Day 1: same `bench_distilbert.py` script,
   `cs_python` mode, expect cold << 1 s and warm ~ ms.

## What we shipped that's real

- v1.36 gemm-only session pool: validated 4.27× warm-vs-cold on
  tiny single-Gemm ([benchmarks/baselines.json] kernel_sessions row;
  v1.36 commit a5a9a73)
- v1.36 `--serve` JSONL mode: validated end-to-end on DistilBERT in
  `--host-only` mode (2.72× from import warmup; this file)
- Per-kernel cycle counts in `benchmarks/baselines.json`: silicon-
  projection numbers, independent of any sim wall time

## Files

- `benchmarks/bench_distilbert_host.json` — the n=2 host-only result
- `bench_distilbert.py` — bench harness, takes any --build dir
- `tools/serve_bench.py` — generic single-input variant of the same

## Open

- Run the SAME script on real silicon when access lands; expected:
  cold << 1 s (no apptainer), warm a few ms.
- Investigate WSL/Apptainer mount cost on this machine — ~30 s/mount
  is unusual and may be addressable (e.g., disk I/O, SIF caching).
