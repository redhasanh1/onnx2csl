"""Smoke test for the SUMMA Gemm kernel. v1.60 Day 3 picks this up.

Stages random A, B in cliff distribution to a P x P PE grid, launches
main(), reads back C, compares against numpy A @ B.

Compile (run inside the SDK apptainer; demo P=2 Mt=Kt=Nt=8 = 16x16x16):
    cslc layout.csl --params=P:2,Mt:8,Kt:8,Nt:8 \\
         --memcpy --channels=1 --arch=wse2 \\
         --fabric-dims=9,4 --fabric-offsets=4,1 -o out

Then:
    python run_smoke.py --P 2 --Mt 8 --Kt 8 --Nt 8 --bindir out

The cliff distribution dance (host-side reshape + transpose) is the
standard SUMMA layout — see comments inline.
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
    print(f"SUMMA smoke: P={P} grid, per-PE Mt={Mt} Kt={Kt} Nt={Nt}, "
          f"full M={M} K={K} N={N}")

    rng = np.random.default_rng(args.seed)
    A = rng.random((M, K), dtype=np.float32)
    B = rng.random((K, N), dtype=np.float32)
    C_expected = A @ B

    # Cliff distribution — see SDK reference run.py for the dance:
    #   A is M x K = (h * Mt) x (w * Kt), with h = w = P
    #   reshape(h, Mt, w, Kt).transpose(0, 2, 3, 1).reshape(h, w, Mt*Kt)
    # so each PE's local Mt x Kt tile is column-major.
    A1 = A.reshape(P, Mt, P, Kt)
    A2 = A1.transpose(0, 2, 3, 1)
    A3 = A2.reshape(P, P, Mt * Kt)

    B1 = B.reshape(P, Kt, P, Nt)
    B2 = B1.transpose(0, 2, 3, 1)
    B3 = B2.reshape(P, P, Kt * Nt)

    runner = SdkRuntime(args.bindir)
    sym_A = runner.get_id("A")
    sym_B = runner.get_id("B")
    sym_C = runner.get_id("C")
    sym_ts = runner.get_id("tsc_start")
    sym_te = runner.get_id("tsc_end")
    runner.load(); runner.run()

    runner.memcpy_h2d(sym_A, A3.ravel(),
        0, 0, P, P, Mt * Kt, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=True)
    runner.memcpy_h2d(sym_B, B3.ravel(),
        0, 0, P, P, Kt * Nt, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=True)

    runner.launch("main", nonblock=False)

    C3_u32 = np.zeros(P * P * Mt * Nt, dtype=np.uint32)
    runner.memcpy_d2h(C3_u32, sym_C,
        0, 0, P, P, Mt * Nt, streaming=False,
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

    # Inverse cliff: C3 has shape (P, P, Nt, Mt) where local tile is col-major.
    C3 = C3_u32.reshape((P, P, Nt, Mt))
    C2 = C3.transpose(0, 3, 1, 2)         # (P, Mt, P, Nt)
    C  = C2.reshape(M, N).view(np.float32)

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

    ok = bool(np.allclose(C_expected, C, rtol=1e-5, atol=1e-6))
    print(f"correctness: {'PASS' if ok else 'FAIL'}")

    if args.out_json:
        import json
        Path(args.out_json).write_text(json.dumps({
            "P": P, "Mt": Mt, "Kt": Kt, "Nt": Nt, "M": M, "K": K, "N": N,
            "cycles_max": cyc_max, "cycles_min": cyc_min, "cycles_mean": cyc_mean,
            "max_abs_err": max_abs_err, "max_rel_err": max_rel_err,
            "correctness_pass": ok,
        }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
