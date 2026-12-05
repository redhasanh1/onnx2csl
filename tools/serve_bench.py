"""Benchmark a `python build/run.py --serve` session: spawn the
orchestrator, stream N inference requests over JSONL, report cold
(first inference) vs warm (subsequent) wall times.

Useful for:
  - Validating v1.36 persistent-session gain on multi-layer real
    models (the v1.36 commit only measured a tiny single-Gemm).
  - Capturing per-inference wall numbers to put in the silicon-
    pitch story alongside the per-kernel cycle measurements.

Usage:
    python tools/serve_bench.py BUILD_DIR --inferences 5 [--host-only]

The script generates random inputs matching the model's input_shape
(read from manifest.json), saves them to BUILD_DIR/_bench_x{i}.npy,
and dispatches them one per JSONL line. Each ack carries
elapsed_us; we summarize cold/warm/speedup.

`--host-only` runs without cs_python (numpy fallback) — useful for
sanity-checking the serve protocol without the SDK simulator.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build_dir", type=Path, help="path to the emit_cnn build dir")
    p.add_argument("-n", "--inferences", type=int, default=5,
                   help="number of inferences to run (default 5)")
    p.add_argument("--host-only", action="store_true",
                   help="pass --host-only to the served run.py")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--server-timeout-s", type=float, default=600.0,
                   help="kill the server if a single inference exceeds this")
    args = p.parse_args()

    build = args.build_dir.resolve()
    if not (build / "run.py").exists():
        print(f"error: {build}/run.py not found")
        return 1
    manifest = json.loads((build / "manifest.json").read_text())
    in_shape = tuple(manifest["input_shape"])
    in_names = manifest.get("input_tensor_names") or [manifest["input_tensor_name"]]

    rng = np.random.RandomState(args.seed)
    print(f"=== serve_bench: {build.name} | shape={in_shape} | n={args.inferences} ===")

    # Pre-generate inputs so the timing is server-only.
    if len(in_names) == 1:
        in_paths = []
        for i in range(args.inferences):
            X = rng.randn(*in_shape).astype(np.float32)
            p_in = build / f"_bench_x{i}.npy"
            np.save(p_in, X)
            in_paths.append(p_in)
    else:
        # Multi-input model: write a .npz per inference instead.
        in_paths = []
        for i in range(args.inferences):
            d = {n: rng.randn(*in_shape).astype(np.float32) for n in in_names}
            p_in = build / f"_bench_x{i}.npz"
            np.savez(p_in, **d)
            in_paths.append(p_in)

    cmd = [sys.executable, "run.py", "--serve"]
    if args.host_only:
        cmd.append("--host-only")
    proc = subprocess.Popen(
        cmd, cwd=str(build),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, bufsize=1,
    )
    # Read ready ack
    while True:
        line = proc.stdout.readline()
        if not line:
            print("server died before ready ack"); return 1
        s = line.lstrip()
        if s.startswith("{"):
            ack = json.loads(line)
            print(f"  server ready (pid={ack.get('pid')})")
            break
        # banner / log line — pass through
        print(f"  [server] {line.rstrip()}")

    elapsed_us: list[float] = []
    for i, p_in in enumerate(in_paths):
        p_out = build / f"_bench_y{i}.npy"
        req = {"input": str(p_in), "output": str(p_out)}
        proc.stdin.write(json.dumps(req) + "\n"); proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                print(f"server died during inference {i+1}"); return 1
            s = line.lstrip()
            if s.startswith("{"):
                resp = json.loads(line); break
            print(f"  [server] {line.rstrip()}")
        if not resp.get("ok"):
            print(f"  inference {i+1}: FAILED — {resp.get('error')}")
            return 1
        elapsed_us.append(resp["elapsed_us"])
        print(f"  inference {i+1}: {resp['elapsed_us']/1000:.1f} ms")

    proc.stdin.write(json.dumps({"action": "exit"}) + "\n"); proc.stdin.flush()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()

    print(f"\n=== summary ===")
    cold = elapsed_us[0]
    warm_list = elapsed_us[1:]
    print(f"  cold (inference 1):  {cold/1000:.1f} ms")
    if warm_list:
        warm_mean = statistics.mean(warm_list)
        warm_min  = min(warm_list)
        warm_max  = max(warm_list)
        print(f"  warm mean:           {warm_mean/1000:.1f} ms")
        print(f"  warm min/max:        {warm_min/1000:.1f} / {warm_max/1000:.1f} ms")
        print(f"  cold / warm_mean:    {cold/warm_mean:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
