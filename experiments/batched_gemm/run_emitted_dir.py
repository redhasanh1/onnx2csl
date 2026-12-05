"""v1.70 Day 5b: drive an emit_cnn-generated wafer-parallel build dir.

Reads layer_dir/{meta.json, weights.npz}, generates random inputs, drives
the kernel via SdkRuntime, measures cycles_max + wall time. Reports
per-launch cost + total wall time for N inputs (N is split into
ceil(N / batch_size) launches).

This is the end-to-end smoke that proves the Day 5a emit produces a
build dir that actually RUNS, not just compiles. Day 5a only checked
the compile path.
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


def _pack_f16_pairs(arr: np.ndarray) -> np.ndarray:
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    if f16.size % 2 != 0:
        raise ValueError(f"f16 buffer length {f16.size} must be even for u32-packed transfer")
    return f16.view(np.uint32)


def _u48(row_2u32: np.ndarray) -> int:
    words = row_2u32.view(np.uint16)
    return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bindir",  required=True, help="emit_cnn build dir (compiled)")
    p.add_argument("--N",       type=int, default=32, help="total inputs")
    p.add_argument("--seed",    type=int, default=0)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    bindir = Path(args.bindir).resolve()
    meta = json.loads((bindir / "meta.json").read_text())
    weights = np.load(bindir / "weights.npz")

    if meta.get("kernel_kind") != "gemm_batched_parallel":
        raise SystemExit(f"bindir {bindir} is not a wafer-parallel build "
                         f"(kernel_kind={meta.get('kernel_kind')!r})")

    M_real = int(meta["M_real"])
    M_padded = int(meta["M_padded"])
    K        = int(meta["K"])
    width    = int(meta["width"])
    M_per_pe = int(meta["M_per_pe"])
    B        = int(meta["batch_size"])
    if M_padded != width * M_per_pe:
        raise SystemExit(f"meta inconsistent: M_padded={M_padded} != width*M_per_pe={width*M_per_pe}")

    print(f"v1.70 Day 5b runtime smoke: {bindir.name}")
    print(f"  M_real={M_real} M_padded={M_padded} K={K} width={width} "
          f"M_per_pe={M_per_pe} batch_size={B}")
    print(f"  N (total inputs)={args.N}; will chunk into {(args.N+B-1)//B} launches")

    W_f32 = weights["W"].astype(np.float32)   # [M_padded, K]
    b_f32 = weights["b"].astype(np.float32)   # [M_padded]
    W_f16 = W_f32.astype(np.float16)
    b_f16 = b_f32.astype(np.float16)

    rng = np.random.default_rng(args.seed)
    X = rng.standard_normal((args.N, K)).astype(np.float16)
    # numpy reference (apples-to-apples vs f16-cast inputs)
    Y_ref = np.maximum(
        X.astype(np.float32) @ W_f32.T + b_f32, 0.0)[:, :M_real]

    # W per-PE: shape [width, M_per_pe, K] col-major (transpose last two).
    W_shards = W_f16.reshape(width, M_per_pe, K)
    W_col_major = np.ascontiguousarray(np.transpose(W_shards, (0, 2, 1)))
    # Replicate across B slices: [B, width, K, M_per_pe].
    W_replicated = np.broadcast_to(W_col_major[None, :, :, :], (B, width, K, M_per_pe)).copy()
    W_packed = _pack_f16_pairs(W_replicated.ravel())

    b_shards = b_f16.reshape(width, M_per_pe)
    b_replicated = np.broadcast_to(b_shards[None, :, :], (B, width, M_per_pe)).copy()
    b_packed = _pack_f16_pairs(b_replicated.ravel())

    cwd = os.getcwd()
    os.chdir(bindir)
    try:
        runner = SdkRuntime("out")
        sym_W = runner.get_id("W"); sym_b = runner.get_id("b")
        sym_x = runner.get_id("x"); sym_y = runner.get_id("y")
        sym_tsc_s = runner.get_id("tsc_start"); sym_tsc_e = runner.get_id("tsc_end")
        runner.load(); runner.run()
    finally:
        os.chdir(cwd)

    # Stage W and b ONCE at session warmup.
    t_warmup_start = time.perf_counter()
    runner.memcpy_h2d(sym_W, W_packed,
        0, 0, width, B, (M_per_pe * K) // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_b, b_packed,
        0, 0, width, B, M_per_pe // 2, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
        order=MemcpyOrder.ROW_MAJOR)
    t_warmup_end = time.perf_counter()

    # N inputs -> ceil(N / B) launches.
    n_chunks = (args.N + B - 1) // B
    Y_padded_chunks = []
    cyc_maxes = []
    cyc_means = []
    launch_host_us = []

    t_total_start = time.perf_counter()
    for c in range(n_chunks):
        c0 = c * B; c1 = min(c0 + B, args.N)
        chunk_rows = c1 - c0
        if chunk_rows < B:
            X_chunk = np.zeros((B, K), dtype=np.float16)
            X_chunk[:chunk_rows] = X[c0:c1]
        else:
            X_chunk = X[c0:c1]
        X_packed = _pack_f16_pairs(X_chunk.ravel())
        runner.memcpy_h2d_rowbcast(sym_x, X_packed,
            0, 0, width, B, K // 2, streaming=False,
            data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
            order=MemcpyOrder.ROW_MAJOR)
        t_l0 = time.perf_counter()
        runner.launch("main", nonblock=False)
        t_l1 = time.perf_counter()
        launch_host_us.append((t_l1 - t_l0) * 1e6)

        y_u32 = np.zeros(width * B * (M_per_pe // 2), dtype=np.uint32)
        runner.memcpy_d2h(y_u32, sym_y,
            0, 0, width, B, M_per_pe // 2, streaming=False,
            data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
            order=MemcpyOrder.ROW_MAJOR)
        Y_padded_chunks.append((y_u32, c0, c1, chunk_rows))

        tsc_s = np.zeros((width * B, 2), dtype=np.uint32)
        tsc_e = np.zeros((width * B, 2), dtype=np.uint32)
        runner.memcpy_d2h(tsc_s, sym_tsc_s,
            0, 0, width, B, 2, streaming=False,
            data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
            order=MemcpyOrder.ROW_MAJOR)
        runner.memcpy_d2h(tsc_e, sym_tsc_e,
            0, 0, width, B, 2, streaming=False,
            data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False,
            order=MemcpyOrder.ROW_MAJOR)
        s = np.array([_u48(tsc_s[p]) for p in range(width * B)], dtype=np.int64)
        e = np.array([_u48(tsc_e[p]) for p in range(width * B)], dtype=np.int64)
        elapsed = e - s
        cyc_maxes.append(int(elapsed.max()))
        cyc_means.append(float(elapsed.mean()))
    t_total_end = time.perf_counter()
    runner.stop()

    # Reassemble Y across launches.
    Y = np.zeros((args.N, M_real), dtype=np.float32)
    for y_u32, c0, c1, chunk_rows in Y_padded_chunks:
        Y_per_pe = (y_u32.view(np.float16).astype(np.float32)
                                          .reshape(B, width, M_per_pe))
        Y_chunk_full = Y_per_pe.reshape(B, width * M_per_pe)
        Y[c0:c1] = Y_chunk_full[:chunk_rows, :M_real]

    err = np.abs(Y - Y_ref)
    max_abs_err = float(err.max())
    correct = max_abs_err < 0.2  # generous bar; f16 noise scales with K

    total_us  = (t_total_end - t_total_start) * 1e6
    warmup_us = (t_warmup_end - t_warmup_start) * 1e6
    per_input_us = total_us / args.N

    print(f"  correctness:")
    print(f"    max abs err:        {max_abs_err:.4e}")
    print(f"    => {'PASS' if correct else 'FAIL'}")
    print(f"  cycles per launch:    max={max(cyc_maxes)} mean={sum(cyc_means)/len(cyc_means):.1f}  (n_launches={n_chunks})")
    print(f"  host wall time:")
    print(f"    warmup (W+b stage): {warmup_us:.1f} us")
    print(f"    inference total:    {total_us:.1f} us  ({per_input_us:.2f} us/input)")
    print(f"    per-launch host:    mean={sum(launch_host_us)/len(launch_host_us):.1f} us  max={max(launch_host_us):.1f} us")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "bindir": str(bindir),
            "meta": meta,
            "N": args.N,
            "n_launches": n_chunks,
            "cycles_max_across_launches": max(cyc_maxes),
            "cycles_mean_across_launches": sum(cyc_means) / len(cyc_means),
            "per_launch_cycles_max": cyc_maxes,
            "warmup_us": warmup_us,
            "inference_total_us": total_us,
            "per_input_us": per_input_us,
            "per_launch_host_us_mean": sum(launch_host_us) / len(launch_host_us),
            "per_launch_host_us_max":  max(launch_host_us),
            "max_abs_err": max_abs_err,
            "correct": bool(correct),
        }, indent=2) + "\n", encoding="utf-8")
        print(f"  wrote {args.json_out}")

    return 0 if correct else 1


if __name__ == "__main__":
    sys.exit(main())
