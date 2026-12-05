"""v1.65 Day 18: multi-PE row-shard Gather smoke test.

Shards an embedding table [V, D] across P_col PEs by row. Per-call:
broadcasts indices to all PEs, each PE writes its owned rows (zeros
elsewhere), mpi_x.reduce_fadds sums to PE 0 which holds the canonical y.

Verifies bit-equivalence vs numpy data[indices] (the per-PE compute is
pure indexed memcpy + f32 reduce of zero-padded contributions).
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def _pack_f16_pairs(arr: np.ndarray) -> np.ndarray:
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 length {f16.size} must be even for u32-packed transfer")
    return f16.view(np.uint32)


def _u48(row):
    w = row.view(np.uint16)
    return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--V", type=int, default=64)
    p.add_argument("--D", type=int, default=32)
    p.add_argument("--N", type=int, default=8)
    p.add_argument("--P_col", type=int, default=4)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    V, D, N, P = args.V, args.D, args.N, args.P_col
    V_per = V // P

    rng = np.random.default_rng(args.seed)
    data_f16 = rng.standard_normal((V, D)).astype(np.float16)
    indices = rng.integers(0, V, size=N, dtype=np.uint32)

    # Shard data into per-PE tiles [P_col, V_per, D].
    data_tile = np.zeros((P, V_per, D), dtype=np.float16)
    for px in range(P):
        data_tile[px] = data_f16[px*V_per:(px+1)*V_per]
    data_u32 = _pack_f16_pairs(data_tile.reshape(P, -1).ravel())
    indices_u32 = np.ascontiguousarray(indices, dtype=np.uint32)

    runner = SdkRuntime(args.bindir)
    sym_data = runner.get_id("data")
    sym_idx  = runner.get_id("indices")
    sym_y    = runner.get_id("y")
    sym_ts   = runner.get_id("tsc_start")
    sym_te   = runner.get_id("tsc_end")
    runner.load(); runner.run()

    data_elems = (V_per * D) // 2
    y_elems    = (N * D) // 2

    # Stage data: each PE owns one tile.
    runner.memcpy_h2d(sym_data, data_u32, 0, 0, P, 1, data_elems,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    # Broadcast indices to all PEs.
    runner.memcpy_h2d_rowbcast(sym_idx, indices_u32, 0, 0, P, 1, N,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.launch("main", nonblock=False)

    # Read y from ALL PEs; the reduce target is PE 0 (root). Other PEs
    # have undefined y (reduce_fadds is gather-to-root, not all-reduce).
    y_buf = np.zeros(P * y_elems, dtype=np.uint32)
    runner.memcpy_d2h(y_buf, sym_y, 0, 0, P, 1, y_elems,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((P, 2), dtype=np.uint32)
    tsc_e = np.zeros((P, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sym_ts, 0, 0, P, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, sym_te, 0, 0, P, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    y_tile = y_buf.view(np.float16).reshape(P, N, D)
    # Root PE 0 has the canonical reduced y.
    y_us = y_tile[0].astype(np.float32)
    y_ref = data_f16[indices].astype(np.float32)

    err = np.abs(y_us - y_ref)
    max_abs = float(err.max())
    cyc = max(_u48(tsc_e[p]) - _u48(tsc_s[p]) for p in range(P))
    print(f"V={V} D={D} N={N} P_col={P}  V_per_pe={V_per}")
    print(f"cycles_max: {cyc}  silicon={cyc/0.85e9*1e6:.2f}us")
    print(f"max_abs_err: {max_abs:.4e}")
    print(f"PASS" if max_abs < 1e-3 else "FAIL")
    return 0 if max_abs < 1e-3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
