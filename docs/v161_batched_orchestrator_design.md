# v1.61 batched orchestrator — what *actually* fixes the 293 ms

## The real bottleneck (corrected)

Hasan's diagnosis: the orchestrator is sequential, batched inference is 15× slower than CPU. **Diagnosis correct.** But the proposed labels are slightly off:

- **"Static weight staging"** — Gemm and Gemm-fp16 already stage W once per session via `_load_gemm` / `_load_gemm_fp16` (v1.51.5). The 30-50% claim doesn't apply to today's path.
- **"Replicated SUMMA grid"** — DistilBERT FFN uses `gemm_fp16.csl` (row-shard, static W), not SUMMA. Replicating the SUMMA grid wouldn't fire on DistilBERT until v1.61 SUMMA wiring lands AND SUMMA actually routes the FFN (which needs rectangular grids).

## What's actually expensive

Today's `_run_gemm_fp16` (cnn_emitter.py:_KERNEL_SESSION_DRIVER):

```python
for i in range(N):                                                # N=16 rows per Gemm
    runner.memcpy_h2d_rowbcast(syms["x"], X[i], ...)               # 1 transfer
    runner.launch("main", nonblock=False)                          # 1 launch
    runner.memcpy_d2h(y_padded_u32, syms["y"], ...)                # 1 transfer
```

For DistilBERT B=32: **38 Gemms × 16 rows × 32 batches = 19,456 launches** — each pays per-call overhead even when the kernel itself is fast.

The kernel `gemm_fp16.csl` processes ONE input vector per launch. The static-weight Gemm contract is correct (W is staged once at load); the cost is the per-row dispatch cycle.

## Three fixes, ranked by impact-to-effort

### Fix 1: nonblock=True (orchestrator only, ~1 hour)

Set memcpy_h2d / memcpy_d2h `nonblock=True` so consecutive iterations of the for-i loop overlap. The host doesn't wait for d2h(y_i) before starting h2d(x_{i+1}).

```python
for i in range(N):
    runner.memcpy_h2d_rowbcast(syms["x"], X[i], ..., nonblock=True)
    runner.launch("main", nonblock=False)  # serializes; could be True if SDK supports
    runner.memcpy_d2h(y_padded_u32, syms["y"], ..., nonblock=True)
```

Pros: no kernel changes; pure orchestrator. Mechanical.
Risk: SDK 2.10 may serialize per-call regardless. Need to test.
Win: 30-50% per-Gemm cycle reduction if pipelined.

### Fix 2: in-launch row batching (kernel + orchestrator, ~1 day)

Modify `gemm_fp16.csl` to accept `[N_rows, K]f16` input and produce `[N_rows, M_per_pe]f16` output, iterating internally:

```csl
param N_rows: i16;
var X: [N_rows * K]f16;
var Y: [N_rows * M_per_pe]f16;

fn main() void {
  for (@range(i16, N_rows)) |n| {
    var W_col_dsd = @get_dsd(...);
    var Y_row_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &Y[n * M_per_pe], .extent = M_per_pe });
    for (@range(i16, K)) |k| {
      @fmach(Y_row_dsd, Y_row_dsd, W_col_dsd, X[n * K + k]);
      W_col_dsd = @increment_dsd_offset(W_col_dsd, M_per_pe, f16);
    }
    @faddh(Y_row_dsd, Y_row_dsd, b_dsd);
  }
}
```

Storage check at K=768, M_per_pe=128, fp16:
- W: 128 × 768 × 2 = **192 KB** ❌ already overflows at static W.

Wait — that doesn't match what we ship today. The current emitter picks `width` so W fits 48 KB. For K=768 fp16, M_per_pe must be ≤ 32 (32 × 768 × 2 = 48 KB). So FFN 768→3072 is sharded across width=96 PEs.

At width=96, X[N_rows * K]f16: at N=16, 16 × 768 × 2 = 24 KB. **Fits with 24 KB headroom.**
For N=32 (one batch's seq): same 24 KB; the per-PE row count doesn't change with batch.
For N=512 (B=32 × seq=16): 512 × 768 × 2 = **768 KB**. Doesn't fit.

So in-launch batching is bounded by the X buffer size: **max N per launch ≈ 32 at K=768 fp16**.

For B=32 batched inference (512 total rows): 16 launches per Gemm instead of 512. **32× fewer launches.**

Pros: aligns with v1.49 matmul_f16's pattern (which already does multi-row internal loop).
Cons: requires kernel modification + per-bucket re-compile.
Win: ~30× reduction in per-Gemm wall-clock at batched scale. Total inference time drops from 293 ms toward 9-15 ms (memcpy + compute, much less launch overhead).

### Fix 3: SUMMA-routed FFN (v1.61 rectangular grids, 2-3 days)

The 200 µs/Gemm estimate is for the row-shard kernel. SUMMA distributes the K dimension across PEs in parallel — for K=768, P_K=12 PEs working on K = 64 each. The K-side reduction goes from serial 768 fmacs to 12-way parallel × 64 fmacs = ~12× speedup on the inner loop.

Combined with Fix 2 (batched within launch), single-Gemm cost on a SUMMA grid drops from ~200 µs to ~25 µs. DistilBERT inference: 38 × 25 µs + LN/Erf/Softmax/Attention ≈ ~1.5 ms silicon.

Pros: addresses the architectural bottleneck Hasan flagged Day 4.
Cons: requires v1.61 rectangular grids (P_row=12 P_col=48 for the 768×3072 case).

## My recommended sequence

| Order | Fix | Effort | DistilBERT B=32 silicon estimate |
|---|---|---|---|
| Today | (Fix 1) nonblock orchestrator | 1 hour | 200 ms (30% improvement) |
| Today/tomorrow | (Fix 2) in-launch batching | 1 day | 30-50 ms (6-9× improvement) |
| This week | (Fix 3) v1.61 SUMMA-routed FFN | 2-3 days | 1.5 ms (200× improvement, but architectural) |

Cumulatively ships the "batched inference dominant" headline that the v1.7x pitch needed.

## What this means for the silicon-pitch story

The 9.17 ms silicon estimate from `silicon_estimate_distilbert.py` ASSUMES one launch per Gemm processes all rows. It's a **UPPER bound on the kernel work**, not the achievable wall-clock under today's per-row orchestrator. Today's actual silicon time would be:

  9 ms compute + 19,456 launches × ~10 µs launch overhead ≈ 200 ms per inference

So even the "single-inference 2× CPU" claim is optimistic with the current orchestrator. The honest single-inference silicon time today is closer to **CPU PARITY** (~20 ms), with 6-9× speedup waiting behind Fix 2 + Fix 3.

## Next action

Implement **Fix 1** (nonblock=True) RIGHT NOW. It's mechanical, low-risk, and validates the diagnosis. If it lands a measurable improvement, **Fix 2** follows tomorrow.
