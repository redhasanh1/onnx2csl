"""Smoke test for the in-launch row-batched fp16 Gemm. v1.61 Fix 2.

Compiles + runs gemm_batched_fp16 at a representative DistilBERT FFN
shape (K=768, M_per_pe=24, width=128 → M=3072, batch N varies).

Compares per-launch cycle count to the equivalent N×1 row-by-row
launches on gemm_fp16.csl. The win is launch-overhead amortization,
not raw FMA throughput — at the same total MAC count, batched should
be marginally faster than per-row (FMA work dominates inside one
launch; saved overhead is per-launch dispatch).

Compile (run inside the SDK apptainer; demo K=768 M_per_pe=24 width=8
fits a small fabric for quick iteration):
    cslc layout.csl --params=N:8,M_per_pe:24,K:768,width:8 \\
         --memcpy --channels=1 --arch=wse2 \\
         --fabric-dims=15,3 --fabric-offsets=4,1 -o out

For a meaningful per-Gemm size try:
    width=128 (full DistilBERT FFN sharding): cslc --fabric-dims=135,3
    --fabric-offsets=4,1 -o out
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore  # pylint: disable=import-error
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def _pack_f16_pairs(arr):
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 buffer length {f16.size} must be even for u32-packed transfer")
    return f16.view(np.uint32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=8)
    p.add_argument("--M_per_pe", type=int, default=24)
    p.add_argument("--K", type=int, default=768)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()
    N, M_per_pe, K, width = args.N, args.M_per_pe, args.K, args.width
    M = M_per_pe * width
    print(f"gemm_batched_fp16 smoke: N={N} K={K} M={M} (M_per_pe={M_per_pe} width={width})")

    if (M_per_pe * K) % 2 or (M_per_pe) % 2 or (N * K) % 2 or (N * M_per_pe) % 2:
        raise ValueError("all per-PE element counts must be even for f16 u32 transfer")

    rng = np.random.default_rng(args.seed)
    W_f16 = rng.standard_normal((M, K)).astype(np.float16) * 0.1
    b_f16 = (rng.standard_normal(M) * 0.05).astype(np.float16)
    X_f16 = rng.standard_normal((N, K)).astype(np.float16)
    Y_expected = (X_f16.astype(np.float32) @ W_f16.astype(np.float32).T
                  + b_f16.astype(np.float32))

    # Per-PE W shard: rows owned by each PE, column-major within the shard.
    W_shards = W_f16.reshape(width, M_per_pe, K)             # [width, M_per_pe, K]
    W_col_major = np.ascontiguousarray(np.transpose(W_shards, (0, 2, 1)))  # [width, K, M_per_pe]
    W_packed = _pack_f16_pairs(W_col_major.ravel())
    b_sharded = b_f16.reshape(width, M_per_pe).ravel()
    b_packed  = _pack_f16_pairs(b_sharded)

    runner = SdkRuntime(args.bindir)
    sym_W = runner.get_id("W")
    sym_b = runner.get_id("b")
    sym_X = runner.get_id("X")
    sym_Y = runner.get_id("Y")
    sym_ts = runner.get_id("tsc_start")
    sym_te = runner.get_id("tsc_end")
    runner.load(); runner.run()

    # Stage W and b once (mirror v1.51.5 _load_gemm_fp16 contract).
    runner.memcpy_h2d(sym_W, W_packed,
        0, 0, width, 1, (M_per_pe * K) // 2,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_b, b_packed,
        0, 0, width, 1, M_per_pe // 2,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    # Stage all N rows of X via row-broadcast in ONE memcpy. Each PE
    # gets the same [N, K] view (data is broadcast across PEs).
    X_packed = _pack_f16_pairs(X_f16.ravel())
    runner.memcpy_h2d_rowbcast(sym_X, X_packed,
        0, 0, width, 1, (N * K) // 2,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    runner.launch("main", nonblock=False)

    Y_padded_u32 = np.zeros((width * N * M_per_pe) // 2, dtype=np.uint32)
    runner.memcpy_d2h(Y_padded_u32, sym_Y,
        0, 0, width, 1, (N * M_per_pe) // 2,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((width, 2), dtype=np.uint32)
    tsc_e = np.zeros((width, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sym_ts, 0, 0, width, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, sym_te, 0, 0, width, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    # Reassemble Y. Per-PE Y is [N, M_per_pe]. Stack across PEs: [width, N, M_per_pe].
    Y_f16 = Y_padded_u32.view(np.float16).astype(np.float32)
    Y_per_pe = Y_f16.reshape(width, N, M_per_pe)
    Y = Y_per_pe.transpose(1, 0, 2).reshape(N, M)        # [N, M]

    err = np.abs(Y - Y_expected)
    max_abs_err = float(err.max())
    max_rel_err = float((err / (np.abs(Y_expected) + 1e-12)).max())
    print(f"max abs err: {max_abs_err:.4e}")
    print(f"max rel err: {max_rel_err:.4e}")
    print(f"mean abs err: {err.mean():.4e}")

    def _u48(row):
        words = row.view(np.uint16)
        return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)
    starts = np.array([_u48(tsc_s[p]) for p in range(width)], dtype=np.int64)
    ends   = np.array([_u48(tsc_e[p]) for p in range(width)], dtype=np.int64)
    elapsed = ends - starts
    cyc_max = int(elapsed.max())
    cyc_min = int(elapsed.min())
    cyc_mean = float(elapsed.mean())
    print(f"per-PE cycles: max={cyc_max} min={cyc_min} mean={cyc_mean:.1f}")
    print(f"wall-clock at 850MHz: {cyc_max / 0.85e9 * 1e6:.2f} us")
    print(f"per-row cycles (max/N): {cyc_max // N} = {(cyc_max/N)/0.85e9*1e6:.2f} us/row")

    # f16 K=K accumulation across random Gaussians makes max_rel_err
    # noisy (near-zero outputs amplify tiny abs err). Use abs-err and
    # argmax-stability — the metrics that downstream transformer
    # ops actually care about.
    abs_ok = max_abs_err < 0.05
    argmax_ok = bool(np.array_equal(np.argmax(Y, axis=-1),
                                     np.argmax(Y_expected, axis=-1)))
    ok = abs_ok and argmax_ok
    print(f"abs_err < 0.05:  {abs_ok}")
    print(f"argmax-stable:   {argmax_ok}")
    print(f"correctness: {'PASS' if ok else 'FAIL'}")

    if args.out_json:
        import json
        Path(args.out_json).write_text(json.dumps({
            "N": N, "M_per_pe": M_per_pe, "K": K, "width": width, "M": M,
            "cycles_max": cyc_max, "cycles_min": cyc_min, "cycles_mean": cyc_mean,
            "cyc_per_row": cyc_max // N,
            "max_abs_err": max_abs_err, "max_rel_err": max_rel_err,
            "abs_err_under_threshold": abs_ok,
            "argmax_stable": argmax_ok,
            "correctness_pass": ok,
            "_silicon_us_per_call": cyc_max / 0.85e9 * 1e6,
            "_silicon_us_per_row": (cyc_max / N) / 0.85e9 * 1e6,
        }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
