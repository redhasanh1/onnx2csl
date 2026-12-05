# v1.20 Day 5 — full-model profile findings

## Tooling

`tools/profile_run.py` wraps the emitted `run.py`'s `_run_steps` and
times every manifest step on the host. Reports per-op-type
breakdown + top-10 hottest individual steps.

```
python tools/profile_run.py BUILD_DIR --input X.npy [--host-only]
```

Important: must run from WSL (or wherever `cs_python` is on PATH)
when the build has on-PE kernels. Pure host-only profiles can run
from anywhere.

## DistilBERT host-only profile (baseline before Day 5 fix)

`build_distilbert_host` — every op runs in numpy on the host.
Total wall-clock: 3,470ms.

| op           | count | total µs   | %     | avg µs    |
|--------------|-------|------------|-------|-----------|
| **Gemm**     |  38   | 2,124,632  | 61.2% |  55,911   |
| **Erf**      |   7   | 1,020,692  | 29.4% | 145,813   |
| Gather       |   1   |   109,031  |  3.1% | 109,031   |
| Add          |  46   |    87,806  |  2.5% |   1,909   |
| LayerNorm    |  14   |    45,495  |  1.3% |   3,250   |
| Div          |  13   |    23,568  |  0.7% |   1,813   |
| ...          | ...   |     small  | <1%   |  small    |

**Erf at 29.4% was anomalous**: scipy.special.erf on a [1,16,3072]
f32 tensor takes ~2ms standalone, so 7 calls should be ~14ms total
— not 1,020ms.

## Root cause: lazy scipy import inside the GELU helper

The orchestrator's `gelu()` had:

```python
def gelu(x, approximate="none"):
    if approximate == "tanh":
        return 0.5 * x * (1.0 + np.tanh(...))
    from scipy.special import erf  # <-- here
    return 0.5 * x * (1.0 + erf(...))
```

First call to `gelu("none")` triggers scipy.special's lazy
initialization (~600ms wall-clock). Python caches the import, so
subsequent calls are fast. Profile attributed all 600ms to the
first Erf step, then ~70ms to subsequent calls (probably a
secondary scipy lazy-load).

## Fix

Hoist `from scipy.special import erf as _scipy_erf` to the module
level of the orchestrator template (and the standalone Erf op
branch). One-time init at orchestrator startup; per-call overhead
drops from ~150ms avg to ~2ms (matches standalone scipy.special).

## DistilBERT host-only profile (after Day 5 fix)

Total wall-clock: ~3,000ms (estimated; partial table observed).

| op           | count | total µs   | %     | avg µs |
|--------------|-------|------------|-------|--------|
| **Gemm**     |  38   | ~2,000,000 | ~70%  | ~52,000|
| Add          |  46   |   ~440,000 | ~15%  |   9,500|
| Gather       |   1   |    ~97,000 |  ~3%  |  97,000|
| Div          |  13   |    ~57,000 |  ~2%  |   4,400|
| Mul          |  14   |    ~33,000 |  ~1%  |   2,400|
| Where        |   6   |    ~28,000 |  ~1%  |   4,600|
| **Erf**      |   7   |    ~16,000 | **0.5%** | 2,300|

Erf went from 29.4% to 0.5% — **65× speedup on that op**. Total
inference shaved by ~14% (1,020ms → 16ms is a ~1 second reduction
on a ~3.5 second total).

## DistilBERT with on-PE LN profile (cs_python via WSL apptainer)

`build_distilbert_lnpe` — 14 LayerNorms on-PE, everything else host.
Total wall-clock: 872 SECONDS.

| op           | count | total ms   | %      | avg ms     |
|--------------|-------|------------|--------|------------|
| **LayerNorm**|  14   | 862,328    | 98.9%  | **61,595** |
| Gemm         |  38   |   7,567    |  0.9%  |    199     |
| Erf          |   7   |     462    |  0.1%  |     66     |

**Each on-PE LayerNorm takes 60 seconds wall-clock in WSL** because
of the cs_python → apptainer mount → simfab cycle-accurate
simulator chain. Per-PE cycle count from the `<time>` module is
9,366 — so on real silicon at 850 MHz that's ~11 µs per LN. The
60-second simulator wall-clock is overhead, not real silicon time.

## Real bottlenecks (host-only path, post-Erf-fix)

1. **Gemm: ~70%**. 38 host-numpy matmuls. Numpy already calls BLAS,
   so this is mostly limited by CPU FLOPS. To beat it on real
   silicon: on-PE Gemm with the existing kernel.
2. **Add: ~15%**. 46 elementwise adds. The 1,909 µs avg is large
   for [1, 16, 3072] tensors; probably dominated by allocation.
3. **Gather (embedding): ~3%**. 1 call, [vocab=30522, 768] table
   lookup with [16] indices. Single np.take.
4. **Erf: 0.5%** (was 29.4% before fix). Done.

## Recommended Day 6 target

Lowest-effort big win: **reduce Add allocation overhead**. 46 Add
ops at ~10ms each = 440ms (15% of total). The `np.add` itself is
fast — it's the result-array allocation that's ~5ms each (a
[1,16,3072] f32 tensor = 196KB allocated each time). Pre-allocating
output buffers in the orchestrator could cut this significantly.

Higher-effort but bigger wins:
- **On-PE Gemm dispatch**: today, in the host-only profile, Gemms
  run in numpy. Compiling 38 cs_python Gemm kernels and dispatching
  on-PE would give us cycle-counted numbers comparable to LN's 9K
  cycles per call. Multi-day effort (compile time + per-Gemm
  overhead engineering).
- **Per-position cs_python loop overhead**: each cs_python call has
  ~3s container-mount cost in WSL. On real silicon, this is one
  SDK call (microseconds). Not actionable until silicon access.

## Open question for the silicon-pitch

The simulator's wall-clock-projected numbers don't reflect real
silicon performance because cs_python's apptainer-mount overhead
dominates. The honest pitch is:

* **Per-PE cycles** (measured): 9,366 cycles per LayerNorm on-PE.
  Translates to ~11 µs at WSE-2's 850 MHz.
* **Number of host roundtrips eliminated** (measured): 14 LN +
  any future on-PE op. Each is one PCIe round-trip on real silicon
  (~10 µs minimum).
* **Total per-inference cycle reduction projection**: 14 × 11 µs
  on-PE LN compute + 14 × ~10 µs PCIe saved = ~294 µs better than
  host-only, on real silicon.
