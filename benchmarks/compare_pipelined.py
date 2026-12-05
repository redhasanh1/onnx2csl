"""End-to-end CPU vs Cerebras-projected benchmark for the --pipelined emit path.

Usage:
    python benchmarks/compare_pipelined.py path/to/model.onnx [--build build_dir/]
                                                              [--cpu-runs 1000]
                                                              [--sim-runs 5]

What it measures:
  * CPU: wall-clock latency through onnxruntime CPU provider, median of N
    iterations (plus warmup). Same harness as compare_speed.py.
  * Cerebras: cycle count for the chained on-chip pipeline, harvested from
    the simulator's sim_stats.json after running --runs sim_runs in a single
    SdkRuntime session. Per-inference cycles = total / sim_runs. Projected
    wall clock = cycles / 850 MHz.

Honest framing: the Cerebras numbers are projected from the cycle-accurate
simulator at WSE-2's nominal 850 MHz clock — same methodology Cerebras uses
in published SDK benchmarks. Real silicon may be faster or slower; we don't
have hardware access.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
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


def _model_flops(onnx_path: Path) -> int:
    """2*M*K + M for each Gemm; M elements for each ReLU."""
    model = onnx.load(str(onnx_path))
    inits = {init.name: init for init in model.graph.initializer}
    total = 0
    for node in model.graph.node:
        if node.op_type == "Gemm":
            shape = list(inits[node.input[1]].dims)
            if len(shape) == 2:
                M, K = shape
                total += 2 * M * K + M
    return total


def bench_cpu(onnx_path: Path, x: np.ndarray, runs: int) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    feed = {name: x.astype(np.float32)}
    for _ in range(5):
        sess.run(None, feed)
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        sess.run(None, feed)
        samples.append(time.perf_counter_ns() - t0)
    return {
        "median_ns": statistics.median(samples),
        "min_ns": min(samples),
        "p99_ns": int(statistics.quantiles(samples, n=100)[98]) if runs >= 100 else max(samples),
    }


def _wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        s = "/mnt/" + s[0].lower() + s[2:]
    return s


def bench_cerebras_pipelined(build_dir: Path, x: np.ndarray, sim_runs: int) -> dict:
    """Drive WSL: copy build dir into /tmp/p_bench/, compile if needed, run
    the chained pipeline for sim_runs inferences in one session, harvest
    the cycle count, return per-inference projection."""
    if not shutil.which("wsl"):
        return {"error": "wsl not on PATH"}

    np.save(build_dir / "_bench_x.npy", x.astype(np.float32).reshape(-1))

    wsl_build = _wsl_path(build_dir)
    bash = (
        "set -eu; "
        "rm -rf /tmp/p_bench; mkdir -p /tmp/p_bench; "
        f"cp -r '{wsl_build}/.' /tmp/p_bench/; "
        "cd /tmp/p_bench; "
        "[ -d out ] || bash commands.sh > /dev/null 2>&1; "
        f"cs_python run.py --input _bench_x.npy --output _bench_y.npy --runs {sim_runs} "
        "> /dev/null 2>&1; "
        f"cp /tmp/p_bench/sim_stats.json '{wsl_build}/sim_stats.json'; "
        f"cp /tmp/p_bench/_bench_y.npy '{wsl_build}/_bench_y.npy'"
    )

    res = subprocess.run(
        ["wsl", "--", "bash", "-c", bash],
        capture_output=True, text=True, timeout=1800,
    )
    if res.returncode != 0:
        return {"error": f"wsl pipeline failed:\n{res.stderr[-1200:]}"}

    stats = json.loads((build_dir / "sim_stats.json").read_text())
    total = int(stats["cycle_count"])
    per_inf = total / sim_runs
    return {
        "session_cycles": total,
        "per_inference_cycles": per_inf,
        "sim_runs": sim_runs,
        "clock_hz": WSE2_CLOCK_HZ,
        "projected_ns": (per_inf / WSE2_CLOCK_HZ) * 1e9,
        "output": build_dir / "_bench_y.npy",
    }


def _fmt_ns(ns: float) -> str:
    if ns < 1_000:
        return f"{ns:.1f} ns"
    if ns < 1_000_000:
        return f"{ns/1_000:.2f} us"
    return f"{ns/1_000_000:.2f} ms"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--cpu-runs", type=int, default=1000)
    p.add_argument("--sim-runs", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    shape = _input_shape(args.model)
    x = rng.standard_normal(shape, dtype=np.float32)
    flops = _model_flops(args.model)

    meta = json.loads((args.build / "meta.json").read_text())
    dtype = meta.get("dtype", "fp32")

    print(f"model: {args.model}")
    print(f"  input shape: {shape}    FLOPs/inference: {flops:,}")
    print(f"  build: {args.build}    width={meta['width']}  dtype={dtype}\n")

    print(f"[CPU] ONNX Runtime, {args.cpu_runs} timed iterations after warmup")
    cpu = bench_cpu(args.model, x, args.cpu_runs)
    cpu_gflops = (flops / (cpu["median_ns"] / 1e9)) / 1e9
    print(f"  median: {_fmt_ns(cpu['median_ns'])}   min: {_fmt_ns(cpu['min_ns'])}   p99: {_fmt_ns(cpu['p99_ns'])}")
    print(f"  effective throughput: {cpu_gflops:.2f} GFLOPS\n")

    print(f"[Cerebras] pipelined chain, sim_runs={args.sim_runs} (W/b staged once)")
    cer = bench_cerebras_pipelined(args.build, x, args.sim_runs)
    if "error" in cer:
        print(f"  ERROR: {cer['error']}")
        return 2
    cer_per = cer["per_inference_cycles"]
    cer_gflops = (flops / (cer["projected_ns"] / 1e9)) / 1e9
    print(f"  per-inference cycles: {int(cer_per):,}   ({cer['session_cycles']:,} session / {cer['sim_runs']} runs)")
    print(f"  projected at {cer['clock_hz']/1e6:.0f} MHz: {_fmt_ns(cer['projected_ns'])}")
    print(f"  projected throughput: {cer_gflops:.2f} GFLOPS\n")

    cpu_ns = cpu["median_ns"]
    cer_ns = cer["projected_ns"]
    if cer_ns < cpu_ns:
        print(f"verdict: Cerebras (projected) is {cpu_ns / cer_ns:.2f}x faster than CPU")
    else:
        print(f"verdict: CPU is {cer_ns / cpu_ns:.2f}x faster than Cerebras (projected)")

    if cer.get("output") and cer["output"].exists():
        sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
        y_cpu = sess.run(None, {sess.get_inputs()[0].name: x.astype(np.float32)})[0].reshape(-1)
        y_cer = np.load(cer["output"]).reshape(-1)
        atol = 5e-2 if dtype == "fp16" else 1e-4
        match = "match" if np.allclose(y_cpu, y_cer, atol=atol, rtol=atol) else "MISMATCH"
        print(f"\noutput cross-check ({dtype}, atol={atol}): {match} (max abs err = {np.max(np.abs(y_cpu - y_cer)):.3e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
