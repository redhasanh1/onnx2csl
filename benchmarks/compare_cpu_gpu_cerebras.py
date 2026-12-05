"""Three-way single-inference latency: CPU vs GPU vs Cerebras (sim, projected).

Runs the same ONNX model through:
  1. ONNX Runtime CPU provider
  2. ONNX Runtime CUDA provider (GPU)
  3. ONNX Runtime TensorRT provider (GPU, ahead-of-time optimized)
  4. Cerebras WSE-2 fabric simulator (cycle count from sim_stats.json,
     projected to wall-clock at 850 MHz nominal)

For each ORT path we measure single-sample latency over N timed iterations
after warmup. The Cerebras number comes from a previously-run simulator
session (sim_stats.json in the build dir).

Usage:
    python benchmarks/compare_cpu_gpu_cerebras.py path/to/model.onnx \\
           --cerebras-build build_pipe_dir/                          \\
           --cerebras-cycles 5771                                     \\
           --runs 1000
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

WSE2_CLOCK_HZ = 850_000_000


def _input_shape(onnx_path: Path) -> tuple[int, ...]:
    model = onnx.load(str(onnx_path))
    inp = model.graph.input[0]
    return tuple((d.dim_value or 1) for d in inp.type.tensor_type.shape.dim)


def _bench(onnx_path: Path, x: np.ndarray, providers: list[str], runs: int, warmup: int = 20) -> dict:
    """Median single-inference latency. `warmup` extra iters first to fill
    caches / JIT TensorRT engines / etc."""
    try:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    except Exception as exc:
        return {"error": f"{providers[0]} init failed: {exc}"}

    name = sess.get_inputs()[0].name
    feed = {name: x.astype(np.float32)}

    for _ in range(warmup):
        sess.run(None, feed)

    samples = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        sess.run(None, feed)
        samples.append(time.perf_counter_ns() - t0)

    used = sess.get_providers()[0]
    return {
        "provider": used,
        "median_ns": statistics.median(samples),
        "min_ns": min(samples),
        "p99_ns": int(statistics.quantiles(samples, n=100)[98]) if runs >= 100 else max(samples),
        "throughput_ips": 1e9 / statistics.median(samples),
    }


def _fmt_ns(ns: float) -> str:
    if ns < 1_000:
        return f"{ns:.0f} ns"
    if ns < 1_000_000:
        return f"{ns/1_000:.2f} us"
    return f"{ns/1_000_000:.2f} ms"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--runs", type=int, default=1000)
    p.add_argument("--cerebras-cycles", type=int, default=None,
                   help="per-inference cycles measured on the Cerebras sim "
                        "(read from sim_stats.json / total_cycles / N)")
    p.add_argument("--cerebras-build", type=Path, default=None,
                   help="optional: read sim_stats.json from this dir")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    shape = _input_shape(args.model)
    x = rng.standard_normal(shape, dtype=np.float32)

    print(f"model: {args.model}    input: {shape}")
    print(f"runs:  {args.runs} timed iterations (median) after 20 warmup\n")

    cpu = _bench(args.model, x, ["CPUExecutionProvider"], args.runs)
    cuda = _bench(args.model, x, ["CUDAExecutionProvider", "CPUExecutionProvider"], args.runs)
    trt = _bench(args.model, x, ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"], args.runs)

    rows = []
    if "error" not in cpu:
        rows.append(("CPU (ORT)", cpu["median_ns"], cpu["min_ns"], cpu["p99_ns"], cpu["throughput_ips"]))
    if "error" not in cuda and cuda.get("provider") == "CUDAExecutionProvider":
        rows.append(("GPU (ORT CUDA)", cuda["median_ns"], cuda["min_ns"], cuda["p99_ns"], cuda["throughput_ips"]))
    if "error" not in trt and trt.get("provider") == "TensorrtExecutionProvider":
        rows.append(("GPU (ORT TensorRT)", trt["median_ns"], trt["min_ns"], trt["p99_ns"], trt["throughput_ips"]))
    elif "error" not in trt:
        rows.append((f"GPU TRT (fell back to {trt.get('provider')})", trt["median_ns"], trt["min_ns"], trt["p99_ns"], trt["throughput_ips"]))

    cer_cycles = args.cerebras_cycles
    if cer_cycles is None and args.cerebras_build:
        sim_stats = args.cerebras_build / "sim_stats.json"
        if sim_stats.exists():
            stats = json.loads(sim_stats.read_text())
            cer_cycles = stats["cycle_count"]
            print(f"(read {cer_cycles:,} cycles from {sim_stats}; treating as per-inference)")
    if cer_cycles is not None:
        cer_ns = (cer_cycles / WSE2_CLOCK_HZ) * 1e9
        rows.append(("Cerebras WSE-2 (sim, proj)", cer_ns, cer_ns, cer_ns, 1e9 / cer_ns))

    if not rows:
        print("nothing benchmarked")
        return 1

    print(f"{'platform':<28} {'median':>10} {'min':>10} {'p99':>10}  {'throughput':>17}")
    print("-" * 80)
    for label, med, mn, p99, ips in rows:
        print(f"{label:<28} {_fmt_ns(med):>10} {_fmt_ns(mn):>10} {_fmt_ns(p99):>10}  {ips:>13,.0f} inf/s")

    print()
    fastest = min(rows, key=lambda r: r[1])
    if fastest[0].startswith("Cerebras"):
        print(f"Cerebras (projected) is fastest by:")
        for label, med, *_ in rows:
            if not label.startswith("Cerebras"):
                ratio = med / fastest[1]
                print(f"  {ratio:>5.2f}x faster than {label}")
    else:
        cer = next((r for r in rows if r[0].startswith("Cerebras")), None)
        if cer:
            ratio = cer[1] / fastest[1]
            print(f"{fastest[0]} is fastest. Cerebras projection is {ratio:.2f}x slower.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
