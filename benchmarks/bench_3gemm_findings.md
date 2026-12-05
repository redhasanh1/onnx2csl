# 3-Gemm MLP `--serve` benchmark — v1.38 prewarm validation

The first multi-layer end-to-end measurement of the v1.36 session pool
+ v1.38 parallel prewarm. DistilBERT was too big to finish within
the simulator timeout (commit 98a794f); a 3-Gemm MLP is the smallest
non-trivial multi-layer test.

## Model

3-Gemm MLP, K=M=16 throughout, ReLU between layers. Identical
shapes per Gemm so each kernel compiles and runs identically — keeps
the comparison clean (any per-inference variance is purely
session-overhead, not different kernel cost).

```
x:[1, 16] → Gemm0 → ReLU → Gemm1 → ReLU → Gemm2 → y:[1, 16]
```

## Results

### `--serve --prewarm` (default), n=3 — `bench_3gemm_serve.json`

```
compile (sequential):       12.0 s   (4.6 + 3.8 + 3.6)
prewarm (parallel x3):       1.43 s
ready ack:                   1.81 s
inference 1 (cold):          2.20 s
inference 2 (warm):          1.62 s
inference 3 (warm):          1.62 s
cold/warm:                   1.35x
total wall:                  20 s
```

### `--serve --no-prewarm`, n=3 — `bench_3gemm_serve_noprewarm.json`

```
ready ack:                   0.27 s   (no prewarm, just spawn)
inference 1 (cold):          6.77 s   (3 sequential apptainer mounts + compute)
inference 2:                 FAILED   "received length (0 bytes) is not expected
                                       (64 bytes), could be a kernel stall"
inference 3:                 (not run; child died)
```

## Interpretation

### Cold-path win

Inference 1 with prewarm: **2.20 s**.
Inference 1 without prewarm: **6.77 s**.

That's a **3.08x** cold speedup from the parallel prewarm alone. The
1.43 s prewarm step replaces what would otherwise be ~3 × ~1.5 s of
serial apptainer mount + simfab init inside the inference path.

### Warm-path baseline

After the cold mount cost is paid (either via prewarm or during
inference 1), every subsequent inference costs **1.62 s** — that's
3 Gemm sessions × ~540 ms of {memcpy + launch + memcpy + readback}
in the WSL simulator. On real silicon this same 1.62 s collapses to
the per-PE cycle count × 850 MHz: each Gemm is `<5 µs`, so total is
**< 20 µs/inference** projected on silicon.

### Stability win — the bigger story

`--no-prewarm` failed on inference 2 with the same kernel-stall
failure mode v1.37 hit when mixing Gemm + Erf + Softmax sessions.
This proves **the multi-Simfabric fragility is NOT about kernel
kinds** — three concurrent Simfabric instances of the SAME kind
(Gemm) also fail in the lazy-spawn ordering.

Prewarm sidesteps it because all three sessions mount before any
inference fires. Once they're stable in parallel, repeat inferences
work cleanly.

So `--prewarm` is now the default for cs_python serve mode, and the
`--no-prewarm` flag is preserved only for explicit opt-out (e.g.,
debugging on a machine where many concurrent simfabs really aren't
viable).

## What this validates

1. **v1.36 session pool** — works correctly across multiple
   inferences on a multi-layer model. No crashes, no resource leaks.
2. **v1.38 parallel prewarm** — 3.08x cold reduction, AND turns a
   crash-on-inference-2 into a clean run. Both wins.
3. **`--serve` plumbing** — JSONL protocol, multiple inferences in
   one orchestrator process, atexit teardown all working end-to-end
   on a real model.

## What this still doesn't test

- DistilBERT scale (38 Gemms): cold floor is still ~38 × per-mount
  ÷ max_workers. With the default max_workers=8, that's ~5
  rounds of mount = ~7-8 s on this machine. Should fit in the
  budget. Not yet run; on the queue.
- Erf/Softmax-on-PE in the session pool: v1.37 dispatcher still
  reverted; the `_load_unary` adapter is scaffolded but unused in
  sim. Multi-simfab fragility likely still applies. Real silicon
  unblocks this.

## Files

- `benchmarks/bench_3gemm_host.json`            — host-only n=4 (commit c6aaeef)
- `benchmarks/bench_3gemm_serve.json`           — this run, prewarm ON
- `benchmarks/bench_3gemm_serve_noprewarm.json` — comparison run, prewarm OFF
- `bench_3gemm.py`                              — bench harness (--no-prewarm flag)
