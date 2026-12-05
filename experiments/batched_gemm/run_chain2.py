"""v1.70 Day 4: 2-Gemm chain per slice via host-roundtrip composition.

Single compiled binary; the host re-stages W/b between launches so the
same kernel computes two different Gemms back-to-back per slice:

    y1 = ReLU(W1 @ x  + b1)        # launch 1
    y2 = ReLU(W2 @ y1 + b2)        # launch 2

Shape constraint: K = M so y1 can re-enter sym_x for launch 2 without
padding. Per-PE storage at K=M=64 width=2: ~4.2 KB / 48 KB.

Day 4 question: does cycles_max(B) per LAUNCH still scale flat when
the model has more than one Gemm? If YES, multi-launch composition
preserves wafer-parallel parity and Day 5 emitter wiring is safe.
If NO, something serializes between launches (driver, fabric idle,
etc.) and we need to dig.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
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


def _u48(row_2u32):
    words = row_2u32.view(np.uint16)
    return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)


def _make_W_shard_packed(W_f16, width, M_per_pe, K, B):
    W_shards = W_f16.reshape(width, M_per_pe, K)
    W_col_major = np.ascontiguousarray(np.transpose(W_shards, (0, 2, 1)))
    W_replicated = np.broadcast_to(W_col_major[None, :, :, :], (B, width, K, M_per_pe)).copy()
    return _pack_f16_pairs(W_replicated.ravel())


def _make_b_shard_packed(b_f16, width, M_per_pe, B):
    b_shards = b_f16.reshape(width, M_per_pe)
    b_replicated = np.broadcast_to(b_shards[None, :, :], (B, width, M_per_pe)).copy()
    return _pack_f16_pairs(b_replicated.ravel())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--width",      type=int, default=2)
    p.add_argument("--M_per_pe",   type=int, default=32)
    p.add_argument("--K",          type=int, default=64,
                   help="must equal M_per_pe*width for chain composition")
    p.add_argument("--bindir",     default="out")
    p.add_argument("--seed",       type=int, default=0)
    p.add_argument("--json-out",   default=None)
    args = p.parse_args()
    B, W, Mp, K = args.batch_size, args.width, args.M_per_pe, args.K
    M = Mp * W
    if K != M:
        raise SystemExit(f"chain composition requires K == M; got K={K}, M={M}")
    print(f"v1.70 Day 4 chain2: batch_size={B} width={W} M_per_pe={Mp} K=M={K}")

    rng = np.random.default_rng(args.seed)
    # Two separate Gemms: layer 1 and layer 2. Same shape so the
    # intermediate y1 fits directly into sym_x of layer 2.
    W1_f16 = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    b1_f16 = (rng.standard_normal(M)     * 0.05).astype(np.float16)
    W2_f16 = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    b2_f16 = (rng.standard_normal(M)     * 0.05).astype(np.float16)
    X_f16  = rng.standard_normal((B, K)).astype(np.float16)

    # numpy reference (f32 compute on f16-cast inputs)
    Y1_expected = np.maximum(
        X_f16.astype(np.float32) @ W1_f16.astype(np.float32).T
        + b1_f16.astype(np.float32), 0.0)
    Y2_expected = np.maximum(
        Y1_expected @ W2_f16.astype(np.float32).T
        + b2_f16.astype(np.float32), 0.0)

    W1_packed = _make_W_shard_packed(W1_f16, W, Mp, K, B)
    b1_packed = _make_b_shard_packed(b1_f16, W, Mp, B)
    W2_packed = _make_W_shard_packed(W2_f16, W, Mp, K, B)
    b2_packed = _make_b_shard_packed(b2_f16, W, Mp, B)

    runner = SdkRuntime(args.bindir)
    sym_W = runner.get_id("W")
    sym_b = runner.get_id("b")
    sym_x = runner.get_id("x")
    sym_y = runner.get_id("y")
    sym_tsc_s = runner.get_id("tsc_start")
    sym_tsc_e = runner.get_id("tsc_end")
    runner.load(); runner.run()

    # === LAUNCH 1: y1 = ReLU(W1 @ x + b1) ===
    runner.memcpy_h2d(sym_W, W1_packed,
        0, 0, W, B, (Mp * K) // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_b, b1_packed,
        0, 0, W, B, Mp // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    X_packed = _pack_f16_pairs(X_f16.ravel())
    runner.memcpy_h2d_rowbcast(sym_x, X_packed,
        0, 0, W, B, K // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)

    t0 = time.perf_counter()
    runner.launch("main", nonblock=False)
    t1 = time.perf_counter()

    y1_u32 = np.zeros(W * B * (Mp // 2), dtype=np.uint32)
    runner.memcpy_d2h(y1_u32, sym_y,
        0, 0, W, B, Mp // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    tsc_s1 = np.zeros((W * B, 2), dtype=np.uint32)
    tsc_e1 = np.zeros((W * B, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s1, sym_tsc_s,
        0, 0, W, B, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e1, sym_tsc_e,
        0, 0, W, B, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)

    # Reassemble y1: [B, W, M_per_pe] -> [B, M].
    Y1 = y1_u32.view(np.float16).reshape(B, W, Mp).reshape(B, M).astype(np.float32)
    # Re-pack as f16 for layer 2 input.
    Y1_f16 = Y1.astype(np.float16)
    Y1_packed = _pack_f16_pairs(Y1_f16.ravel())

    # === LAUNCH 2: y2 = ReLU(W2 @ y1 + b2) ===
    runner.memcpy_h2d(sym_W, W2_packed,
        0, 0, W, B, (Mp * K) // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_b, b2_packed,
        0, 0, W, B, Mp // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    # y1 already has B distinct rows (one per slice); send as new x.
    runner.memcpy_h2d_rowbcast(sym_x, Y1_packed,
        0, 0, W, B, K // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)

    t2 = time.perf_counter()
    runner.launch("main", nonblock=False)
    t3 = time.perf_counter()

    y2_u32 = np.zeros(W * B * (Mp // 2), dtype=np.uint32)
    runner.memcpy_d2h(y2_u32, sym_y,
        0, 0, W, B, Mp // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    tsc_s2 = np.zeros((W * B, 2), dtype=np.uint32)
    tsc_e2 = np.zeros((W * B, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s2, sym_tsc_s,
        0, 0, W, B, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e2, sym_tsc_e,
        0, 0, W, B, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    Y2 = y2_u32.view(np.float16).reshape(B, W, Mp).reshape(B, M).astype(np.float32)

    err1 = np.abs(Y1 - Y1_expected)
    err2 = np.abs(Y2 - Y2_expected)
    max_abs_err_1 = float(err1.max()); max_abs_err_2 = float(err2.max())

    def _cycles_from_tsc(tsc_s, tsc_e):
        s = np.array([_u48(tsc_s[p]) for p in range(W * B)], dtype=np.int64)
        e = np.array([_u48(tsc_e[p]) for p in range(W * B)], dtype=np.int64)
        return e - s

    cyc1 = _cycles_from_tsc(tsc_s1, tsc_e1)
    cyc2 = _cycles_from_tsc(tsc_s2, tsc_e2)

    cyc1_max  = int(cyc1.max());  cyc1_mean = float(cyc1.mean())
    cyc2_max  = int(cyc2.max());  cyc2_mean = float(cyc2.mean())

    launch1_us = (t1 - t0) * 1e6
    launch2_us = (t3 - t2) * 1e6

    correct = (max_abs_err_1 < 0.2) and (max_abs_err_2 < 0.5)
    print(f"  correctness:")
    print(f"    layer 1 max_abs_err: {max_abs_err_1:.4e}  (vs ReLU(W1@x+b1))")
    print(f"    layer 2 max_abs_err: {max_abs_err_2:.4e}  (vs ReLU(W2@y1+b2); f16 accumulates)")
    print(f"    => {'PASS' if correct else 'FAIL'}")
    print(f"  cycles (per PE, {W*B} PEs total):")
    print(f"    launch 1: max={cyc1_max} mean={cyc1_mean:.1f}")
    print(f"    launch 2: max={cyc2_max} mean={cyc2_mean:.1f}")
    print(f"  launch host wall time (perf_counter):")
    print(f"    launch 1: {launch1_us:.1f} us")
    print(f"    launch 2: {launch2_us:.1f} us")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "batch_size": B, "width": W, "M_per_pe": Mp, "K": K, "M": M,
            "launch1": {"cycles_max": cyc1_max, "cycles_mean": cyc1_mean, "host_us": launch1_us},
            "launch2": {"cycles_max": cyc2_max, "cycles_mean": cyc2_mean, "host_us": launch2_us},
            "max_abs_err_layer1": max_abs_err_1,
            "max_abs_err_layer2": max_abs_err_2,
            "correct": bool(correct),
        }, indent=2) + "\n", encoding="utf-8")
        print(f"  wrote {args.json_out}")

    return 0 if correct else 1


if __name__ == "__main__":
    sys.exit(main())
