"""Smoke test for the FP16 SUMMA Gemm kernel. v1.60 Day 3 picks this up.

Same cliff-distribution dance as run_smoke.py (the f32 sibling) plus
the v1.49+ f16 packing pattern: cast tiles to f16, view as u32 pairs,
send via MEMCPY_32BIT (SDK 2.10 rejects MEMCPY_16BIT for blocking
memcpy).

Compile (run inside the SDK apptainer; demo P=2 Mt=Kt=Nt=8 = 16x16x16
matrix). Mt*Kt and Kt*Nt MUST be even (u32-paired transfer):
    cslc layout.csl --params=P:2,Mt:8,Kt:8,Nt:8 \\
         --memcpy --channels=1 --arch=wse2 \\
         --fabric-dims=9,4 --fabric-offsets=4,1 -o out

Then:
    python run_smoke.py --P 2 --Mt 8 --Kt 8 --Nt 8 --bindir out

Reference is computed in f32 on the f16-cast inputs (apples-to-apples
- both sides see the same lossy input). The f16-only delta is the
device-side accumulation precision.

For meaningful sizes (where SUMMA actually wins) try:
    --P 4 --Mt 64 --Kt 64 --Nt 64    # 256x256x256, 40 KB/PE, fits 48 KB
    --P 8 --Mt 64 --Kt 64 --Nt 64    # 512x512x512, same per-PE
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
    """Cast to f16, view as u32 pairs (mirrors emitter.py:280)."""
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 buffer length {f16.size} must be even for u32-packed transfer")
    return f16.view(np.uint32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--P",  type=int, default=2)
    p.add_argument("--Mt", type=int, default=8)
    p.add_argument("--Kt", type=int, default=8)
    p.add_argument("--Nt", type=int, default=8)
    p.add_argument("--bindir", default="out")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()
    P, Mt, Kt, Nt = args.P, args.Mt, args.Kt, args.Nt
    M, K, N = Mt * P, Kt * P, Nt * P
    if (Mt * Kt) % 2 or (Kt * Nt) % 2 or (Mt * Nt) % 2:
        raise ValueError(
            f"f16 SUMMA requires Mt*Kt, Kt*Nt, Mt*Nt all even "
            f"(Mt={Mt} Kt={Kt} Nt={Nt})"
        )
    print(f"SUMMA f16 smoke: P={P} grid, per-PE Mt={Mt} Kt={Kt} Nt={Nt}, "
          f"full M={M} K={K} N={N}")

    rng = np.random.default_rng(args.seed)
    # Cast inputs to f16 NOW so the host reference matches the kernel's input.
    A_f16 = rng.random((M, K)).astype(np.float16)
    B_f16 = rng.random((K, N)).astype(np.float16)
    C_expected = (A_f16.astype(np.float32) @ B_f16.astype(np.float32))

    # Cliff distribution: same dance as the f32 run_smoke, but pack
    # the per-PE u32 buffers via _pack_f16_pairs.
    A1 = A_f16.astype(np.float32).reshape(P, Mt, P, Kt)
    A2 = A1.transpose(0, 2, 3, 1)
    A3 = A2.reshape(P, P, Mt * Kt)
    A_u32_per_pe = (Mt * Kt) // 2
    A_packed = _pack_f16_pairs(A3.ravel())  # length P*P*Mt*Kt/2 u32 words

    B1 = B_f16.astype(np.float32).reshape(P, Kt, P, Nt)
    B2 = B1.transpose(0, 2, 3, 1)
    B3 = B2.reshape(P, P, Kt * Nt)
    B_u32_per_pe = (Kt * Nt) // 2
    B_packed = _pack_f16_pairs(B3.ravel())

    runner = SdkRuntime(args.bindir)
    sym_A = runner.get_id("A")
    sym_B = runner.get_id("B")
    sym_C = runner.get_id("C")
    sym_ts = runner.get_id("tsc_start")
    sym_te = runner.get_id("tsc_end")
    runner.load(); runner.run()

    runner.memcpy_h2d(sym_A, A_packed,
        0, 0, P, P, A_u32_per_pe, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=True)
    runner.memcpy_h2d(sym_B, B_packed,
        0, 0, P, P, B_u32_per_pe, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=True)

    runner.launch("main", nonblock=False)

    C_u32_per_pe = (Mt * Nt) // 2
    C_u32 = np.zeros(P * P * C_u32_per_pe, dtype=np.uint32)
    runner.memcpy_d2h(C_u32, sym_C,
        0, 0, P, P, C_u32_per_pe, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=False)

    tsc_s = np.zeros((P * P, 2), dtype=np.uint32)
    tsc_e = np.zeros((P * P, 2), dtype=np.uint32)
    runner.memcpy_d2h(tsc_s, sym_ts, 0, 0, P, P, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=False)
    runner.memcpy_d2h(tsc_e, sym_te, 0, 0, P, P, 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=False)

    runner.stop()

    # Inverse cliff: u32 pairs -> f16, reshape (P, P, Nt, Mt) col-major,
    # transpose to (P, Mt, P, Nt), flatten to (M, N).
    C_f16 = C_u32.view(np.float16).astype(np.float32)
    C3 = C_f16.reshape((P, P, Nt, Mt))
    C2 = C3.transpose(0, 3, 1, 2)
    C  = C2.reshape(M, N)

    err = np.abs(C - C_expected)
    max_abs_err = float(err.max())
    max_rel_err = float((err / (np.abs(C_expected) + 1e-12)).max())
    print(f"max abs err: {max_abs_err:.4e}")
    print(f"max rel err: {max_rel_err:.4e}")
    print(f"mean abs err: {err.mean():.4e}")

    def _u48(row):
        words = row.view(np.uint16)
        return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)
    starts = np.array([_u48(tsc_s[p]) for p in range(P * P)], dtype=np.int64)
    ends   = np.array([_u48(tsc_e[p]) for p in range(P * P)], dtype=np.int64)
    elapsed = ends - starts
    cyc_max = int(elapsed.max())
    cyc_min = int(elapsed.min())
    cyc_mean = float(elapsed.mean())
    print(f"per-PE cycles: max={cyc_max} min={cyc_min} mean={cyc_mean:.1f}")
    print(f"wall-clock at 850MHz: {cyc_max / 0.85e9 * 1e6:.2f} us")

    # f16 sums of K elements lose ~log2(K) bits of mantissa precision.
    # For argmax-stability we accept up to 5% relative error; bit-exact
    # is unrealistic at K=Kt*P > 16.
    ok = max_rel_err < 0.05
    print(f"correctness: {'PASS' if ok else 'FAIL'}")

    if args.out_json:
        import json
        Path(args.out_json).write_text(json.dumps({
            "P": P, "Mt": Mt, "Kt": Kt, "Nt": Nt, "M": M, "K": K, "N": N,
            "dtype": "fp16",
            "cycles_max": cyc_max, "cycles_min": cyc_min, "cycles_mean": cyc_mean,
            "max_abs_err": max_abs_err, "max_rel_err": max_rel_err,
            "correctness_pass": ok,
            "_storage_per_pe_kb": (2 * Mt * Kt + 2 * Kt * Nt + Mt * Nt) * 2 / 1024.0,
            "_silicon_projection_us": cyc_max / 0.85e9 * 1e6,
        }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
