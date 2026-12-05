"""End-to-end demo: real ONNX model -> CSL -> Cerebras simulator inference.

Runs the same test samples through three paths and reports accuracy
side-by-side:
  1. ONNX Runtime CPU (baseline truth)
  2. Cerebras pipelined fp16 (cycle-accurate simulator at 850 MHz nominal)

Loops over test samples in a SINGLE SdkRuntime session so the per-sample
cost is just streaming H2D + kernel + D2H — about 7K cycles each on this
shape. 100 samples = ~700K cycles total simulator-side, which translates
to roughly 30-60 seconds of wall-clock simulation time.

Usage (from project1 root):
    cd build_digits_fp16
    bash commands.sh                    # one-time compile via cslc
    cs_python ../examples/digits_demo.py --build .
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore  # pylint: disable=import-error
    SdkRuntime,
    MemcpyDataType,
    MemcpyOrder,
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--build", type=Path, default=Path("."), help="compiled pipelined build dir (contains out/)")
    p.add_argument("--test-x", type=Path, default=None, help="test inputs .npy [N, 64]")
    p.add_argument("--test-y", type=Path, default=None, help="test labels .npy [N]")
    p.add_argument("--n", type=int, default=100, help="number of test samples to run on the simulator")
    args = p.parse_args()

    build = args.build.resolve()
    repo_root = build.parent
    test_x_path = args.test_x or (repo_root / "examples" / "digits_test_X.npy")
    test_y_path = args.test_y or (repo_root / "examples" / "digits_test_y.npy")

    meta = json.loads((build / "meta.json").read_text())
    weights = np.load(build / "weights.npz")

    width      = int(meta["width"])
    M_per_pe_0 = int(meta["M_per_pe_0"])
    K_0        = int(meta["K_0"])
    M_a_padded = int(meta["M_a_padded"])
    M_1        = int(meta["M_1"])
    dtype      = meta.get("dtype", "fp32")

    test_X = np.load(test_x_path)[: args.n].astype(np.float32)
    test_y = np.load(test_y_path)[: args.n].astype(np.int64)
    n = test_X.shape[0]
    print(f"Demo: {n} samples from sklearn digits (8x8 -> 64 features, 10 classes)")
    print(f"Build: {build}    width={width}  dtype={dtype}\n")

    # ----- 1. ONNX Runtime baseline (precomputed by train_digits_mlp.py) -----
    cpu_pred_path = repo_root / "examples" / "digits_test_cpu_preds.npy"
    if not cpu_pred_path.exists():
        # Allow passing the file alongside the build dir.
        cpu_pred_path = build / "digits_test_cpu_preds.npy"
    cpu_preds = np.load(cpu_pred_path)[: args.n].astype(np.int64)
    cpu_acc = (cpu_preds == test_y).mean()
    print(f"[CPU baseline] ONNX Runtime accuracy: {cpu_acc:.4f}  (precomputed)")

    # ----- 2. Cerebras pipelined fp16 -----
    # Stage W and b once.
    W_0_f32 = weights["W_0"].astype(np.float32)
    b_0_f32 = weights["b_0"].astype(np.float32)
    W_1_f32 = weights["W_1"].astype(np.float32)
    b_1_f32 = weights["b_1"].astype(np.float32)

    def pack_pairs(arr: np.ndarray) -> np.ndarray:
        f = np.ascontiguousarray(arr.astype(np.float16))
        if f.size % 2 != 0:
            raise ValueError("need even length for u32 packing")
        return f.view(np.uint32)

    W_0_shards = W_0_f32.reshape(width, M_per_pe_0, K_0)
    W_0_col_major = np.transpose(W_0_shards, (0, 2, 1))
    W_0_packed = pack_pairs(np.ascontiguousarray(W_0_col_major).ravel())
    b_0_packed = pack_pairs(b_0_f32.reshape(width, M_per_pe_0).ravel())
    W_1_packed = pack_pairs(np.ascontiguousarray(W_1_f32.T).ravel())
    M_1_padded = M_1 if M_1 % 2 == 0 else M_1 + 1
    b_1_buf = b_1_f32 if b_1_f32.size % 2 == 0 else np.concatenate([b_1_f32, np.zeros(1, dtype=np.float32)])
    b_1_packed = pack_pairs(b_1_buf)

    print(f"\n[Cerebras] launching simulator with W and b staged once...")
    t_start = time.time()
    runner = SdkRuntime(str(build / "out"))
    sym_W0 = runner.get_id("W_0")
    sym_b0 = runner.get_id("b_0")
    sym_W1 = runner.get_id("W_1")
    sym_b1 = runner.get_id("b_1")
    runner.load()
    runner.run()

    runner.memcpy_h2d(sym_W0, W_0_packed,
        1, 0, width, 1, (M_per_pe_0 * K_0) // 2,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_b0, b_0_packed,
        1, 0, width, 1, M_per_pe_0 // 2,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_W1, W_1_packed,
        width + 1, 0, 1, 1, (M_1 * M_a_padded) // 2,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_b1, b_1_packed,
        width + 1, 0, 1, 1, M_1_padded // 2,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    cer_logits = np.zeros((n, M_1), dtype=np.float32)
    print(f"  running {n} inferences through the chained on-chip pipeline...")
    t_loop = time.time()
    for i in range(n):
        x_u32 = test_X[i].view(np.uint32)
        runner.memcpy_h2d(0, x_u32,
            0, 0, 1, 1, K_0,
            streaming=True, data_type=MemcpyDataType.MEMCPY_32BIT,
            nonblock=True, order=MemcpyOrder.COL_MAJOR)
        y_u32 = np.zeros(M_1, dtype=np.uint32)
        runner.memcpy_d2h(y_u32, 1,
            width + 1, 0, 1, 1, M_1,
            streaming=True, data_type=MemcpyDataType.MEMCPY_32BIT,
            nonblock=False, order=MemcpyOrder.COL_MAJOR)
        cer_logits[i] = y_u32.view(np.float32)
        if (i + 1) % 25 == 0:
            print(f"    {i + 1}/{n} done ({time.time() - t_loop:.1f}s elapsed)")

    runner.stop()
    print(f"  total simulator wall-clock for {n} inferences: {time.time() - t_start:.1f}s")

    # Cycle stats from sim_stats.json (covers the entire session: stage + N runs)
    stats_path = build / "out" / ".." / "sim_stats.json"
    if not stats_path.exists():
        # Some SDK versions write sim_stats.json in cwd, others next to out/
        alt = build / "sim_stats.json"
        stats_path = alt if alt.exists() else stats_path
    try:
        stats = json.loads(stats_path.read_text())
        total_cycles = int(stats["cycle_count"])
        # Total includes the W/b staging one-time cost. Per-inference is approx total/n.
        per_inf = total_cycles / n
        print(f"  total simulator cycles: {total_cycles:,}  (~{per_inf:,.0f} per inference)")
        print(f"  projected at 850 MHz: {per_inf / 850_000_000 * 1e6:.2f} us per inference")
    except FileNotFoundError:
        print(f"  (sim_stats.json not found at {stats_path})")

    # ----- 3. Comparison -----
    cer_preds = cer_logits.argmax(1)
    cer_acc = (cer_preds == test_y).mean()
    cpu_vs_cer_match = (cpu_preds == cer_preds).mean()

    print(f"\n[Cerebras] accuracy on same {n} samples: {cer_acc:.4f}")
    print(f"\n=== HEADLINE ===")
    print(f"  ONNX Runtime CPU accuracy:  {cpu_acc:.4f}")
    print(f"  Cerebras (sim) accuracy:    {cer_acc:.4f}")
    print(f"  CPU vs Cerebras agreement:  {cpu_vs_cer_match:.4f} of {n} predictions match")

    # Show first 10 sample predictions
    print(f"\nFirst 10 samples:")
    print(f"  {'true':>4}  {'cpu':>4}  {'cer':>4}  {'match':>5}")
    for i in range(min(10, n)):
        match = "ok" if cpu_preds[i] == cer_preds[i] else "MISS"
        print(f"  {test_y[i]:>4}  {cpu_preds[i]:>4}  {cer_preds[i]:>4}  {match:>5}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
