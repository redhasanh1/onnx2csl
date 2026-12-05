"""v1.21 Cut 1.5 micro-benchmark.

Measures the session win directly: spawn the persistent cs_python child,
fire 14 LN dispatches at it (DistilBERT's full LN count, all at the same
shape so they share one SdkRuntime), measure total wall time. Compare
against today's per-call cs_python pattern (14 separate spawns, no
session reuse).

Reads layernorm_<i>/n16/ + layernorm_<i>/weights.npz from the existing
build_distilbert_lnpe build, so the kernel is the same one DistilBERT
end-to-end uses.

Run from /mnt/c/.../project1 root:
    python3 bench_ln_session.py [--baseline-only] [--session-only]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build_distilbert_lnpe"


def _stage_session_root(num_buckets: int) -> Path:
    """Mirror layernorm_*/ + ln_session_driver.py to /tmp."""
    scratch = Path(tempfile.mkdtemp(prefix="onnx2csl_bench_"))
    for i in range(num_buckets):
        src = BUILD / f"layernorm_{i}"
        if not src.exists():
            raise RuntimeError(f"missing {src}")
        shutil.copytree(src, scratch / src.name)
    shutil.copy2(BUILD / "ln_session_driver.py", scratch / "ln_session_driver.py")
    return scratch


def _read_json_line(stream) -> dict:
    while True:
        line = stream.readline()
        if not line:
            raise RuntimeError("child closed stdout unexpectedly")
        s = line.lstrip()
        if s.startswith("{"):
            return json.loads(line)
        sys.stderr.write(f"[child] {line}")
        sys.stderr.flush()


def session_run(num_lns: int) -> dict:
    """Spawn one persistent cs_python child, fire num_lns LN requests."""
    root = _stage_session_root(num_lns)
    print(f"[session] staged to {root}")
    t_spawn0 = time.perf_counter()
    proc = subprocess.Popen(
        ["cs_python", "ln_session_driver.py"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        cwd=str(root), text=True, bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1",
             "SINGULARITYENV_PYTHONUNBUFFERED": "1",
             "APPTAINERENV_PYTHONUNBUFFERED": "1"},
    )
    ack = _read_json_line(proc.stdout)
    t_ready = time.perf_counter()
    print(f"[session] child ready in {(t_ready - t_spawn0)*1000:.0f}ms (pid={ack.get('pid')})")

    rng = np.random.RandomState(42)
    per_call = []
    for i in range(num_lns):
        bucket = root / f"layernorm_{i}" / "n16"
        weights = root / f"layernorm_{i}" / "weights.npz"
        x = rng.randn(16, 768).astype(np.float32)
        x_path = root / f"_x_{i}.npy"
        y_path = root / f"_y_{i}.npy"
        np.save(x_path, x)
        req = {"action": "ln",
               "bucket_dir": str(bucket),
               "weights_path": str(weights),
               "x_path": str(x_path),
               "y_path": str(y_path)}
        t0 = time.perf_counter()
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        resp = _read_json_line(proc.stdout)
        t1 = time.perf_counter()
        if not resp.get("ok"):
            raise RuntimeError(f"LN {i} failed: {resp}")
        per_call.append({
            "idx": i,
            "wall_ms": (t1 - t0) * 1000.0,
            "child_wall_ms": resp.get("wall_ms"),
            "cycles_max": resp.get("cycles_max"),
            "cycles_min": resp.get("cycles_min"),
        })
        print(f"[session] LN {i:2d}  wall={(t1-t0)*1000:7.0f}ms  child_wall={resp.get('wall_ms', -1):7.0f}ms  cycles={resp.get('cycles_max')}")
    t_run_end = time.perf_counter()

    proc.stdin.write(json.dumps({"action": "exit"}) + "\n")
    proc.stdin.flush()
    proc.wait(timeout=15)
    t_done = time.perf_counter()

    # Cleanup
    shutil.rmtree(root, ignore_errors=True)
    return {
        "mode": "session",
        "num_lns": num_lns,
        "ready_ms": (t_ready - t_spawn0) * 1000.0,
        "run_total_ms": (t_run_end - t_ready) * 1000.0,
        "shutdown_ms": (t_done - t_run_end) * 1000.0,
        "per_call": per_call,
    }


def baseline_run(num_lns: int) -> dict:
    """Spawn one cs_python per LN — today's pattern."""
    root = _stage_session_root(num_lns)
    print(f"[baseline] staged to {root}")
    rng = np.random.RandomState(42)
    per_call = []
    t_start = time.perf_counter()
    for i in range(num_lns):
        bucket = root / f"layernorm_{i}" / "n16"
        x = rng.randn(16, 768).astype(np.float32)
        # bucket dir's run_layer.py reads weights from parent.
        x_path = bucket / "_tmp_in.npy"
        y_path = bucket / "_tmp_out.npy"
        np.save(x_path, x)
        t0 = time.perf_counter()
        result = subprocess.run(
            ["cs_python", "run_layer.py", "--input", str(x_path), "--output", str(y_path)],
            cwd=str(bucket), capture_output=True, text=True,
        )
        t1 = time.perf_counter()
        if result.returncode != 0:
            raise RuntimeError(f"baseline LN {i} failed: {result.stderr[-200:]}")
        per_call.append({"idx": i, "wall_ms": (t1 - t0) * 1000.0})
        print(f"[baseline] LN {i:2d}  wall={(t1-t0)*1000:7.0f}ms")
    t_end = time.perf_counter()

    shutil.rmtree(root, ignore_errors=True)
    return {"mode": "baseline", "num_lns": num_lns,
            "run_total_ms": (t_end - t_start) * 1000.0,
            "per_call": per_call}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--num-lns", type=int, default=14)
    p.add_argument("--baseline-only", action="store_true")
    p.add_argument("--session-only", action="store_true")
    args = p.parse_args()

    results = {}
    if not args.baseline_only:
        print("=" * 60)
        print(f"SESSION mode: 1 cs_python child, {args.num_lns} launches")
        print("=" * 60)
        results["session"] = session_run(args.num_lns)
    if not args.session_only:
        print()
        print("=" * 60)
        print(f"BASELINE mode: {args.num_lns} cs_python spawns, 1 launch each")
        print("=" * 60)
        results["baseline"] = baseline_run(args.num_lns)

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    if "session" in results:
        s = results["session"]
        first = s["per_call"][0]["wall_ms"]
        rest = sum(c["wall_ms"] for c in s["per_call"][1:])
        print(f"session: ready={s['ready_ms']:.0f}ms  first_LN={first:.0f}ms  "
              f"rest_{args.num_lns - 1}_LNs={rest:.0f}ms  total={s['run_total_ms']:.0f}ms")
    if "baseline" in results:
        b = results["baseline"]
        per_call_avg = sum(c["wall_ms"] for c in b["per_call"]) / len(b["per_call"])
        print(f"baseline: per-call avg={per_call_avg:.0f}ms  total={b['run_total_ms']:.0f}ms")
    if "session" in results and "baseline" in results:
        speedup = results["baseline"]["run_total_ms"] / results["session"]["run_total_ms"]
        print(f"speedup: {speedup:.2f}x")
    Path("/tmp/bench_ln_session.json").write_text(json.dumps(results, indent=2))
    print("wrote /tmp/bench_ln_session.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
