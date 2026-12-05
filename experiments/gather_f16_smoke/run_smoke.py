"""Smoke test for the on-PE embedding-lookup Gather kernel. v1.65 Day 12.

Stages a random embedding table [V, D] f16 once; sends random indices
[N] u32; reads back y [N, D] f16; compares to numpy `data[indices]`.

Compile (run inside the SDK apptainer):
    cslc layout.csl --params=V:128,D:64,N:16 --memcpy --channels=1 \\
         --arch=wse2 --fabric-dims=8,3 --fabric-offsets=4,1 -o out

Output must be BIT-EXACT vs numpy reference (kernel does only indexed
memcpy — no arithmetic, no precision loss beyond the f16 cast on input
which both sides see).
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


def _pack_f16_pairs(arr: np.ndarray) -> np.ndarray:
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 buffer length {f16.size} must be even for u32-packed transfer")
    return f16.view(np.uint32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--V", type=int, default=128)
    p.add_argument("--D", type=int, default=64)
    p.add_argument("--N", type=int, default=16)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()
    V, D, N = args.V, args.D, args.N
    if (V * D) % 2 != 0:
        raise ValueError("V*D must be even for f16 u32-packed memcpy")
    if (N * D) % 2 != 0:
        raise ValueError("N*D must be even for f16 u32-packed memcpy")

    rng = np.random.default_rng(args.seed)
    data_f16 = rng.standard_normal((V, D)).astype(np.float16)
    indices  = rng.integers(0, V, size=N, dtype=np.uint32)

    data_u32    = _pack_f16_pairs(data_f16.ravel())
    indices_u32 = np.ascontiguousarray(indices, dtype=np.uint32)

    runner = SdkRuntime(args.bindir)
    sym_data  = runner.get_id("data")
    sym_idx   = runner.get_id("indices")
    sym_y     = runner.get_id("y")
    sym_tsc_s = runner.get_id("tsc_start")
    sym_tsc_e = runner.get_id("tsc_end")
    runner.load(); runner.run()

    # Stage the table once (would be done at session load in the pool).
    elems_data_u32 = (V * D) // 2
    runner.memcpy_h2d(sym_data, data_u32, 0, 0, 1, 1, elems_data_u32, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    # Per-call indices.
    runner.memcpy_h2d(sym_idx, indices_u32, 0, 0, 1, 1, N, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.launch("main", nonblock=False)

    elems_y_u32 = (N * D) // 2
    y_u32 = np.zeros(elems_y_u32, dtype=np.uint32)
    runner.memcpy_d2h(y_u32, sym_y, 0, 0, 1, 1, elems_y_u32, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    tsc_s = np.zeros((1, 2), dtype=np.uint32)
    tsc_e = np.zeros((1, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sym_tsc_s, 0, 0, 1, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_d2h(tsc_e, sym_tsc_e, 0, 0, 1, 1, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    y_us  = y_u32.view(np.float16).reshape(N, D)
    y_ref = data_f16[indices]

    max_abs_err = float(np.abs(y_us.astype(np.float32) - y_ref.astype(np.float32)).max())
    bit_exact = bool(np.array_equal(y_us.view(np.uint16), y_ref.view(np.uint16)))

    def _u48(row):
        w = row.view(np.uint16)
        return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)
    elapsed = _u48(tsc_e[0]) - _u48(tsc_s[0])
    print(f"V={V} D={D} N={N}  cycles={elapsed}  silicon={elapsed/0.85e9*1e6:.2f}us")
    print(f"max_abs_err={max_abs_err}  bit_exact={bit_exact}")

    ok = bit_exact
    if args.out_json:
        import json
        Path(args.out_json).write_text(json.dumps({
            "V": V, "D": D, "N": N,
            "cycles": int(elapsed),
            "max_abs_err": max_abs_err,
            "bit_exact": bit_exact,
        }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
