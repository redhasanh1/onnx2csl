"""v1.22 throughput baseline — host-stack inference vs ORT, at varying batch sizes.

Measures the transpiler's host-only path (numpy implementation of every
op, no simulator) against ONNX Runtime CPU on the same model + inputs.
Captures the "before" column for the silicon-pitch lever-5 ("eliminating
CPU dispatch overhead") in docs/inference-architecture-cerebras-vs-cuda.md.

Important context: this is NOT a Cerebras-vs-GPU comparison. Both numbers
in this benchmark are CPU host work — the transpiler's numpy path vs
ORT's optimized graph. The real Cerebras speedup is a separate question
that requires silicon access (or simulator runs that take hours). What
this benchmark does is establish how our host-side overhead compares to
production CPU inference, so the pitch's "eliminating CPU dispatch"
lever has a real number behind it.

Run:
    python benchmarks/throughput_baseline.py
    # or:
    python benchmarks/throughput_baseline.py --model build_distilbert_lnpe \\
        --batches 1,4,16,64
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_run_module(build_dir: Path):
    spec = importlib.util.spec_from_file_location(f"_run_{build_dir.name}",
                                                   build_dir / "run.py")
    mod = importlib.util.module_from_spec(spec)
    cwd_save = os.getcwd()
    os.chdir(build_dir)
    try:
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cwd_save)
    return mod


def time_transpiler(build_dir: Path, batch_inputs: dict, n_warmup: int = 1,
                    n_runs: int = 3) -> dict:
    """Time `build_dir`'s host-only forward pass on the given batched inputs."""
    mod = _load_run_module(build_dir)
    is_single = "_single" in batch_inputs
    tmp_in = build_dir / ("_thru_in.npy" if is_single else "_thru_in.npz")
    tmp_out = build_dir / "_thru_out.npy"
    if is_single:
        np.save(tmp_in, batch_inputs["_single"])
    else:
        np.savez(tmp_in, **batch_inputs)

    cwd_save = os.getcwd()
    os.chdir(build_dir)
    try:
        # Warmup (first call pays scipy.special.erf init etc.).
        for _ in range(n_warmup):
            mod.run(tmp_in, tmp_out, host_only=True)
        # Timed runs.
        wall_s = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            mod.run(tmp_in, tmp_out, host_only=True)
            wall_s.append(time.perf_counter() - t0)
        y = np.load(tmp_out)
    finally:
        os.chdir(cwd_save)
        tmp_in.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
    return {"y": y, "wall_s": wall_s,
            "median_s": statistics.median(wall_s),
            "min_s": min(wall_s)}


def time_ort(onnx_path: Path, batch_inputs: dict, n_warmup: int = 1,
             n_runs: int = 3) -> dict:
    import onnxruntime as ort
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = 0  # let ORT pick
    sess = ort.InferenceSession(str(onnx_path), sess_opts,
                                providers=["CPUExecutionProvider"])
    input_names = [i.name for i in sess.get_inputs()]
    if "_single" in batch_inputs and len(input_names) == 1:
        feed = {input_names[0]: batch_inputs["_single"]}
    else:
        feed = {k: v for k, v in batch_inputs.items() if k in input_names}
    out_names = [o.name for o in sess.get_outputs()]
    for _ in range(n_warmup):
        sess.run(out_names, feed)
    wall_s = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(out_names, feed)
        wall_s.append(time.perf_counter() - t0)
    return {"wall_s": wall_s,
            "median_s": statistics.median(wall_s),
            "min_s": min(wall_s)}


def make_distilbert_inputs(build_dir: Path, batch: int) -> dict:
    base = np.load(build_dir / "_x.npz")
    return {k: np.tile(base[k], (batch, *([1] * (base[k].ndim - 1))))
            for k in base.keys()}


def make_inputs(build_dir: Path, input_path: Path, batch: int) -> dict:
    """Load batch=1 reference input from build_dir/input_path and tile to
    batch. Handles both .npz (transformers) and .npy (CV).
    Returns a dict mapping name -> ndarray, plus a "_single" key with
    the ndarray for .npy inputs (for time_transpiler)."""
    p = input_path if input_path.is_absolute() else (build_dir / input_path)
    if p.suffix == ".npz":
        base = np.load(p)
        return {k: np.tile(base[k], (batch, *([1] * (base[k].ndim - 1))))
                for k in base.keys()}
    arr = np.load(p)
    # For .npy, tile leading dim. Strip existing leading dim if it's 1.
    if arr.shape[0] == 1:
        return {"_single": np.tile(arr, (batch, *([1] * (arr.ndim - 1))))}
    if arr.shape[0] == batch:
        return {"_single": arr}
    return {"_single": np.tile(arr[:1], (batch, *([1] * (arr.ndim - 1))))}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--build", default="build_distilbert_lnpe")
    p.add_argument("--onnx", default="public_models/distilbert_simp.onnx",
                   help="path to .onnx for the ORT comparison")
    p.add_argument("--input", default=None,
                   help="path to input npy/npz inside the build dir "
                        "(default: _x.npz for transformers, _x.npy for CV)")
    p.add_argument("--batches", default="1,4,16",
                   help="comma-separated batch sizes")
    p.add_argument("--n-runs", type=int, default=3)
    p.add_argument("--out", default="benchmarks/throughput_baseline_distilbert.json")
    args = p.parse_args()

    build = REPO_ROOT / args.build
    onnx_path = REPO_ROOT / args.onnx
    if not build.exists():
        print(f"ERROR: build dir {build} not found", file=sys.stderr)
        return 1
    if not onnx_path.exists():
        print(f"WARNING: ONNX {onnx_path} not found — skipping ORT comparison",
              file=sys.stderr)

    batches = [int(b) for b in args.batches.split(",")]
    print(f"=== throughput baseline: {build.name} at batch in {batches} ===")
    print(f"  transpiler: host-only numpy path")
    print(f"  ort:        CPU provider, ORT_ENABLE_ALL")
    print(f"  runs:       {args.n_runs} timed (after 1 warmup)")
    print()

    # Auto-detect input file if not explicitly provided.
    if args.input:
        input_path = Path(args.input)
    elif (build / "_x.npz").exists():
        input_path = Path("_x.npz")
    elif (build / "_x.npy").exists():
        input_path = Path("_x.npy")
    elif (build / "_xb.npy").exists():
        input_path = Path("_xb.npy")
    else:
        print(f"ERROR: no _x.npz / _x.npy / _xb.npy in {build}", file=sys.stderr)
        return 1
    print(f"  input:      {input_path} ({(build / input_path).stat().st_size // 1024} KB)")

    rows = []
    for b in batches:
        inputs = make_inputs(build, input_path, b)
        print(f"--- batch={b} ---")
        ts = time_transpiler(build, inputs, n_runs=args.n_runs)
        ts_per = ts["median_s"] / b
        ts_ips = b / ts["median_s"]
        print(f"  transpiler: median {ts['median_s']*1000:7.1f}ms total  "
              f"({ts_per*1000:6.1f}ms/inference, {ts_ips:6.1f} inf/s)")
        row = {"batch": b,
               "transpiler_median_s": ts["median_s"],
               "transpiler_per_inference_s": ts_per,
               "transpiler_inferences_per_s": ts_ips,
               "transpiler_wall_s_each_run": ts["wall_s"]}
        if onnx_path.exists():
            try:
                rt = time_ort(onnx_path, inputs, n_runs=args.n_runs)
                rt_per = rt["median_s"] / b
                rt_ips = b / rt["median_s"]
                speedup = ts["median_s"] / rt["median_s"]
                print(f"  ort cpu:    median {rt['median_s']*1000:7.1f}ms total  "
                      f"({rt_per*1000:6.1f}ms/inference, {rt_ips:6.1f} inf/s)")
                print(f"  ratio:      transpiler is {speedup:.2f}× ORT's wall "
                      f"(>1 means transpiler is slower)")
                row.update({
                    "ort_median_s": rt["median_s"],
                    "ort_per_inference_s": rt_per,
                    "ort_inferences_per_s": rt_ips,
                    "transpiler_over_ort_ratio": speedup,
                    "ort_wall_s_each_run": rt["wall_s"],
                })
            except Exception as e:
                print(f"  ort cpu:    FAILED ({type(e).__name__}: {e})")
        rows.append(row)
        print()

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "build": args.build,
        "onnx": args.onnx,
        "batches": batches,
        "n_runs": args.n_runs,
        "results": rows,
        "_note": (
            "Both columns are CPU host work. Transpiler is the onnx2csl "
            "host-only numpy path; ORT is CPU provider with all graph "
            "optimizations. Neither involves Cerebras silicon or simulator. "
            "This baseline anchors lever 5 ('eliminating CPU dispatch') in "
            "docs/inference-architecture-cerebras-vs-cuda.md — it shows how "
            "much CPU dispatch overhead exists today on the transpiler stack, "
            "which is what gets eliminated when the same graph runs on-PE."
        ),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
