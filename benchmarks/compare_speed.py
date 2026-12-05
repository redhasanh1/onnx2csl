"""End-to-end inference speed comparison: ONNX Runtime CPU vs Cerebras WSE-2 (sim).

What this measures:
  * CPU: wall-clock latency of full ONNX graph through onnxruntime.
  * Cerebras: cycle-accurate simulator cycles for each Gemm kernel,
    projected to wall-clock at the WSE-2's 850 MHz nominal clock.

Read this honestly — at v0 scale (a 64 -> 32 -> 10 MLP) neither side has
the room to look impressive. The whole MLP fits in CPU L1 cache, so
there's no memory wall to escape. The Cerebras advantage shows up only
on workloads where weights don't fit in cache and HBM round-trips
dominate, which v0's per-PE memory budget can't reach. v1 multi-PE
row-sharding lifts that ceiling.

Usage:
  python benchmarks/compare_speed.py path/to/model.onnx [--build build/]
                                                        [--runs 1000]
                                                        [--no-sim]

  --no-sim skips the WSL/simulator pass and only reports CPU numbers
  (useful when iterating CPU-only on a machine without the SDK).
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

WSE2_CLOCK_HZ = 850_000_000  # 850 MHz nominal


def _input_shape(onnx_path: Path) -> tuple[int, ...]:
    model = onnx.load(str(onnx_path))
    inp = model.graph.input[0]
    shape: list[int] = []
    for dim in inp.type.tensor_type.shape.dim:
        v = dim.dim_value
        shape.append(v if v > 0 else 1)
    return tuple(shape)


def _model_flops(onnx_path: Path) -> int:
    """Approximate FLOP count for one inference — sums 2 * M * K for each
    Gemm (matmul) and adds M for each bias add. ReLU is counted as M ops.
    """
    model = onnx.load(str(onnx_path))
    inits = {init.name: init for init in model.graph.initializer}
    total = 0
    for node in model.graph.node:
        if node.op_type == "Gemm":
            b_init = inits[node.input[1]]
            shape = list(b_init.dims)
            if len(shape) == 2:
                out_dim, in_dim = shape
                total += 2 * out_dim * in_dim + out_dim
        elif node.op_type == "Relu":
            for value_info in list(model.graph.value_info) + list(model.graph.output):
                if value_info.name == node.output[0]:
                    dims = [
                        d.dim_value or 1 for d in value_info.type.tensor_type.shape.dim
                    ]
                    total += int(np.prod(dims) or 0)
                    break
    return total


def bench_cpu(onnx_path: Path, x: np.ndarray, runs: int) -> dict:
    sess = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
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
    """Convert a Windows path to a /mnt/c/... path bash inside WSL can read."""
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        s = "/mnt/" + s[0].lower() + s[2:]
    return s


def _run_wsl(cmd: str, timeout: int = 1200) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["wsl", "--", "bash", "-c", cmd],
        capture_output=True, text=True, timeout=timeout,
    )


def bench_cerebras(build_dir: Path, x: np.ndarray, sim_runs: int = 1) -> dict:
    """Drive WSL one layer at a time. With sim_runs > 1 each layer's
    SdkRuntime session does N inferences with W/b staged once — the
    reported per-inference cycles are then total_cycles / sim_runs,
    which approximates the steady-state cost in a real serving stack.
    """
    if not shutil.which("wsl"):
        return {"error": "wsl not on PATH (Windows-only path)"}

    manifest = json.loads((build_dir / "manifest.json").read_text())

    wsl_build = _wsl_path(build_dir)
    setup = _run_wsl(
        f"set -eu; rm -rf /tmp/p1; mkdir -p /tmp/p1; cp -r '{wsl_build}/.' /tmp/p1/"
    )
    if setup.returncode != 0:
        return {"error": f"WSL setup failed:\n{setup.stderr[-500:]}"}

    current = x.astype(np.float32).reshape(-1)
    total_cycles = 0
    layer_breakdown: list[dict] = []

    for step in manifest["steps"]:
        if step["op"] == "Gemm":
            layer = step["layer_dir"]
            np.save(build_dir / layer / "_bench_in.npy", current)

            sync_in = _run_wsl(
                f"cp '{wsl_build}/{layer}/_bench_in.npy' /tmp/p1/{layer}/_bench_in.npy"
            )
            if sync_in.returncode != 0:
                return {"error": f"input sync failed for {layer}:\n{sync_in.stderr[-500:]}"}

            run = _run_wsl(
                f"set -eu; cd /tmp/p1/{layer}; "
                "[ -d out ] || bash commands.sh > /dev/null 2>&1; "
                f"cs_python run_layer.py --input _bench_in.npy --output _bench_out.npy "
                f"--runs {sim_runs} "
                "> /dev/null 2>&1",
                timeout=1800,
            )
            if run.returncode != 0:
                return {
                    "error": (
                        f"{layer} sim run failed (exit {run.returncode}):\n"
                        f"{run.stderr[-800:]}"
                    )
                }

            sync_out = _run_wsl(
                f"cp /tmp/p1/{layer}/sim_stats.json '{wsl_build}/{layer}/sim_stats.json'; "
                f"cp /tmp/p1/{layer}/_bench_out.npy '{wsl_build}/{layer}/_bench_out.npy'"
            )
            if sync_out.returncode != 0:
                return {"error": f"output sync failed for {layer}:\n{sync_out.stderr[-500:]}"}

            stats = json.loads((build_dir / layer / "sim_stats.json").read_text())
            session_cycles = int(stats["cycle_count"])
            per_inference = session_cycles / sim_runs
            total_cycles += per_inference
            layer_breakdown.append(
                {
                    "layer": layer,
                    "in_dim": step["in_dim"],
                    "out_dim": step["out_dim"],
                    "session_cycles": session_cycles,
                    "per_inference_cycles": per_inference,
                    "sim_runs": sim_runs,
                }
            )
            current = np.load(build_dir / layer / "_bench_out.npy")

        elif step["op"] == "Relu":
            current = np.maximum(current, 0.0)
        else:
            return {"error": f"unsupported op '{step['op']}'"}

    np.save(build_dir / "_bench_final.npy", current)

    return {
        "total_cycles": int(total_cycles),
        "sim_runs": sim_runs,
        "layers": layer_breakdown,
        "clock_hz": WSE2_CLOCK_HZ,
        "projected_ns": (total_cycles / WSE2_CLOCK_HZ) * 1e9,
        "final_output": build_dir / "_bench_final.npy",
    }


def _format_ns(ns: float) -> str:
    if ns < 1_000:
        return f"{ns:.1f} ns"
    if ns < 1_000_000:
        return f"{ns / 1_000:.2f} us"
    return f"{ns / 1_000_000:.2f} ms"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--runs", type=int, default=1000,
                   help="CPU side: timed iterations to compute median")
    p.add_argument("--sim-runs", type=int, default=5,
                   help="Cerebras side: inferences per session (W/b staged once); "
                        "per-inference cycles = session_cycles / sim_runs. "
                        "Capped at 5 because the simulator hangs at higher counts on "
                        "this SDK; investigation pending.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-sim", action="store_true",
                   help="skip the Cerebras simulator (CPU-only run)")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    shape = _input_shape(args.model)
    x = rng.standard_normal(shape, dtype=np.float32)
    flops = _model_flops(args.model)

    print(f"model: {args.model}")
    print(f"  input shape: {shape}")
    print(f"  approx FLOPs/inference: {flops:,}\n")

    print(f"[CPU] measuring ONNX Runtime CPU over {args.runs} runs...")
    cpu = bench_cpu(args.model, x, args.runs)
    print(f"  median: {_format_ns(cpu['median_ns'])}   min: {_format_ns(cpu['min_ns'])}   p99: {_format_ns(cpu['p99_ns'])}")
    cpu_gflops = (flops / (cpu["median_ns"] / 1e9)) / 1e9 if flops > 0 else 0
    print(f"  effective throughput: {cpu_gflops:.2f} GFLOPS\n")

    if args.no_sim:
        print("[Cerebras] skipped (--no-sim)\n")
        return 0

    print(f"[Cerebras] running fabric simulator with {args.sim_runs} inferences/session "
          f"(W/b staged once)...")
    cerebras = bench_cerebras(args.build, x, sim_runs=args.sim_runs)
    if "error" in cerebras:
        print(f"  ERROR: {cerebras['error']}")
        return 2

    print(f"  per-inference cycles (amortized over {args.sim_runs} runs): "
          f"{cerebras['total_cycles']:,}")
    for layer in cerebras.get("layers", []):
        print(
            f"    {layer['layer']:8} [{layer['in_dim']:>4} -> {layer['out_dim']:>4}]: "
            f"{int(layer['per_inference_cycles']):>8,} cycles/inference  "
            f"({layer['session_cycles']:,} session cycles / {layer['sim_runs']} runs)"
        )
    print(f"  projected at {cerebras['clock_hz'] / 1e6:.0f} MHz: {_format_ns(cerebras['projected_ns'])}")
    cer_gflops = (flops / (cerebras["projected_ns"] / 1e9)) / 1e9 if flops > 0 else 0
    print(f"  projected throughput: {cer_gflops:.2f} GFLOPS\n")

    cpu_ns = cpu["median_ns"]
    cer_ns = cerebras["projected_ns"]
    if cer_ns < cpu_ns:
        speedup = cpu_ns / cer_ns
        verdict = f"Cerebras (projected) is {speedup:.2f}x faster than CPU."
    else:
        slowdown = cer_ns / cpu_ns
        verdict = (
            f"CPU is {slowdown:.2f}x faster than Cerebras (projected) at this model size.\n"
            "  At small model sizes weights fit in CPU L1 cache and the CPU's SIMD path\n"
            "  is fed efficiently, so there's no memory-wall pressure for Cerebras to\n"
            "  exploit. The Cerebras advantage shows up at scales where weights don't\n"
            "  fit in cache, on workloads that amortize memcpy setup across many\n"
            "  inferences (persistent weights), or on models so large that GPU/CPU\n"
            "  inter-device traffic dominates. None of those are exercised by\n"
            "  single-shot small-MLP runs through this benchmark harness."
        )
    print(f"verdict: {verdict}")

    if cerebras.get("final_output"):
        sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
        y_cpu = sess.run(None, {sess.get_inputs()[0].name: x.astype(np.float32)})[0].reshape(-1)
        y_cer = np.load(cerebras["final_output"]).reshape(-1)

        # Pull dtype from first layer's meta to set a reasonable tolerance
        # (f16 accumulates more rounding than f32 — match expected precision).
        dtype = "fp32"
        for step in json.loads((args.build / "manifest.json").read_text())["steps"]:
            if step["op"] == "Gemm":
                meta = json.loads((args.build / step["layer_dir"] / "meta.json").read_text())
                dtype = meta.get("dtype", "fp32")
                break
        atol = 5e-3 if dtype == "fp16" else 1e-4
        rtol = 5e-3 if dtype == "fp16" else 1e-4

        max_abs = float(np.max(np.abs(y_cpu - y_cer)))
        match = "match" if np.allclose(y_cpu, y_cer, atol=atol, rtol=rtol) else "MISMATCH"
        print(f"\noutput cross-check ({dtype}, atol={atol}): {match} (max abs err = {max_abs:.3e})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
