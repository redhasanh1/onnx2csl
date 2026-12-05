"""v1.21 sniff: can we open / load / run / stop multiple SdkRuntime
objects sequentially in one Python process?

Existing comment in cnn_emitter.py says no ("the SDK simulator only
supports one SdkRuntime session per Python process"). Bicgstab + every
SDK example uses ONE SdkRuntime + multiple `launch("name", ...)` calls
into one compiled program — none re-instantiate.

If sequential SdkRuntime works: Cut 1 (persistent runtime cache,
~1 day) is the path. 14× → 1× container-mount win for DistilBERT.

If it fails: Cut 2 (merge all on-PE kernels into one compiled program
with multiple @export_function entries, ~2-3 days) is the path.

Run via:
    cs_python sniff_sequential_runtime.py /tmp/sniff_workdir
where /tmp/sniff_workdir contains 3 staged bucket dirs:
    bucket0/  bucket1/  bucket2/  — each is a copy of an existing
                                    layernorm_<i>/n16/ subdir.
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
from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def run_one(bucket_dir: Path, idx: int, t_overall_start: float) -> dict:
    """Open SdkRuntime in bucket_dir/out, do one minimal launch, stop.
    Returns timing dict. Raises on any failure."""
    os.chdir(bucket_dir)
    meta = json.loads(Path("meta.json").read_text())
    weights = np.load(Path("weights.npz"))
    N = int(meta["kernel_N"])
    D = int(meta["D"])
    gamma_1d = weights["gamma"].astype(np.float32).reshape(-1)
    beta_1d = weights["beta"].astype(np.float32).reshape(-1)
    gamma_n = np.tile(gamma_1d, (N, 1))
    beta_n = np.tile(beta_1d, (N, 1))
    x = np.random.RandomState(idx).randn(N, D).astype(np.float32)

    t_ctor = time.perf_counter()
    runner = SdkRuntime("out")
    sym_x = runner.get_id("x")
    sym_gamma = runner.get_id("gamma")
    sym_beta = runner.get_id("beta")
    sym_y = runner.get_id("y")

    t_load = time.perf_counter()
    runner.load()
    runner.run()

    t_memcpy = time.perf_counter()
    runner.memcpy_h2d(sym_gamma, gamma_n.ravel(), 0, 0, N, 1, D, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_beta, beta_n.ravel(), 0, 0, N, 1, D, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.memcpy_h2d(sym_x, x.ravel(), 0, 0, N, 1, D, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    t_launch = time.perf_counter()
    runner.launch("main", nonblock=False)
    y_buf = np.zeros(N * D, dtype=np.float32)
    runner.memcpy_d2h(y_buf, sym_y, 0, 0, N, 1, D, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)

    t_stop = time.perf_counter()
    runner.stop()
    t_done = time.perf_counter()

    # Sanity: y should differ from x meaningfully (LN normalizes).
    y = y_buf.reshape(N, D)
    nontrivial = float(np.abs(y - x).mean()) > 1e-3
    return {
        "idx": idx,
        "ok": True,
        "nontrivial_output": nontrivial,
        "y_mean_abs": float(np.abs(y).mean()),
        "ctor_ms": (t_load - t_ctor) * 1000,
        "load_run_ms": (t_memcpy - t_load) * 1000,
        "memcpy_h2d_ms": (t_launch - t_memcpy) * 1000,
        "launch_d2h_ms": (t_stop - t_launch) * 1000,
        "stop_ms": (t_done - t_stop) * 1000,
        "total_ms": (t_done - t_ctor) * 1000,
        "since_start_ms": (t_done - t_overall_start) * 1000,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("workdir", type=Path,
                   help="dir containing bucket0/, bucket1/, bucket2/")
    args = p.parse_args()

    workdir = args.workdir.resolve()
    buckets = [workdir / f"bucket{i}" for i in range(3)]
    for b in buckets:
        if not b.exists():
            print(f"ERROR: {b} missing", file=sys.stderr)
            return 1

    print(f"=== sniff sequential SdkRuntime — pid={os.getpid()} ===")
    t_start = time.perf_counter()
    results = []
    for i, b in enumerate(buckets):
        print(f"\n--- iteration {i}: {b.name} ---")
        try:
            r = run_one(b, i, t_start)
            results.append(r)
            print(f"  OK  total={r['total_ms']:.1f}ms  "
                  f"ctor={r['ctor_ms']:.1f}  load_run={r['load_run_ms']:.1f}  "
                  f"memcpy={r['memcpy_h2d_ms']:.1f}  launch={r['launch_d2h_ms']:.1f}  "
                  f"stop={r['stop_ms']:.1f}  nontrivial={r['nontrivial_output']}")
        except Exception as e:
            print(f"  FAIL on iteration {i}: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            results.append({"idx": i, "ok": False, "error": str(e), "etype": type(e).__name__})
            break

    print()
    print("=" * 60)
    n_ok = sum(1 for r in results if r.get("ok"))
    print(f"VERDICT: {n_ok}/3 sequential SdkRuntime cycles succeeded")
    if n_ok == 3:
        print("CUT 1 IS VIABLE — sequential SdkRuntime in one process works")
        # Per-iteration cost breakdown for sizing the win
        avg_total = sum(r["total_ms"] for r in results) / len(results)
        avg_load = sum(r["load_run_ms"] for r in results) / len(results)
        print(f"  avg per-iteration total wall: {avg_total:.0f}ms")
        print(f"  avg load+run cost: {avg_load:.0f}ms (this × 14 is what Cut 1 saves on DistilBERT)")
    else:
        print("CUT 1 BLOCKED — must use Cut 2 (merged-bucket compile)")
    print("=" * 60)
    out = workdir / "sniff_result.json"
    out.write_text(json.dumps({"results": results, "verdict_ok_count": n_ok}, indent=2))
    print(f"wrote {out}")
    return 0 if n_ok == 3 else 2


if __name__ == "__main__":
    sys.exit(main())
