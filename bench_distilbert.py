"""DistilBERT v1.36 --serve benchmark: capture cold-vs-warm wall on a
real multi-layer model. Validates that the persistent session pool
amortizes per-layer apptainer mount cost across inferences.

Usage:
    python bench_distilbert.py [--host-only] [-n 3]
"""
from __future__ import annotations
import argparse, json, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--build", type=Path, default=Path("build_distilbert_lnpe"))
    p.add_argument("-n", "--inferences", type=int, default=3)
    p.add_argument("--host-only", action="store_true")
    args = p.parse_args()

    build = args.build.resolve()
    print(f"=== bench_distilbert: {build.name} | n={args.inferences} | "
          f"{'host-only' if args.host_only else 'cs_python'} ===")

    # Generate distinct random inputs (use the same shape as the existing _x.npz)
    seed_x = np.load(build / "_x.npz")
    in_paths = []
    for i in range(args.inferences):
        rng = np.random.RandomState(100 + i)
        d = {n: rng.randint(0, 30000, size=seed_x[n].shape, dtype=seed_x[n].dtype)
             for n in seed_x.files}
        # attention_mask should be 0/1
        if "attention_mask" in d:
            d["attention_mask"] = np.ones_like(d["attention_mask"])
        p_in = build / f"_bench_x{i}.npz"
        np.savez(p_in, **d)
        in_paths.append(p_in)

    cmd = [sys.executable, "run.py", "--serve"]
    if args.host_only:
        cmd.append("--host-only")
    print(f"  spawning: {' '.join(cmd)} (cwd={build})")
    proc = subprocess.Popen(cmd, cwd=str(build),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, bufsize=1)

    # Read ready ack
    while True:
        line = proc.stdout.readline()
        if not line:
            print("server died before ready"); return 1
        s = line.lstrip()
        if s.startswith("{"):
            print(f"  server ready: {line.strip()}")
            break
        sys.stdout.write(f"  [server] {line}")

    elapsed_us: list[float] = []
    for i, p_in in enumerate(in_paths):
        p_out = build / f"_bench_y{i}.npy"
        req = {"input": str(p_in), "output": str(p_out)}
        t0 = time.perf_counter()
        proc.stdin.write(json.dumps(req) + "\n"); proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                print(f"server died on inference {i+1}"); return 1
            s = line.lstrip()
            if s.startswith("{"):
                resp = json.loads(line); break
            # don't print every server log line — too noisy with 222 steps
            pass
        wall_s = time.perf_counter() - t0
        if not resp.get("ok"):
            print(f"  inference {i+1}: FAILED — {resp.get('error')}")
            return 1
        elapsed_us.append(resp["elapsed_us"])
        print(f"  inference {i+1}: server={resp['elapsed_us']/1e6:.2f}s  client_wall={wall_s:.2f}s")

    proc.stdin.write(json.dumps({"action": "exit"}) + "\n"); proc.stdin.flush()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()

    print(f"\n=== summary ===")
    cold = elapsed_us[0]
    warm = elapsed_us[1:]
    print(f"  cold (inference 1): {cold/1e6:.2f} s")
    if warm:
        warm_mean = statistics.mean(warm)
        warm_min = min(warm); warm_max = max(warm)
        print(f"  warm mean:          {warm_mean/1e6:.2f} s")
        print(f"  warm range:         {warm_min/1e6:.2f}—{warm_max/1e6:.2f} s")
        print(f"  cold/warm_mean:     {cold/warm_mean:.2f}x speedup")

    # Persist results
    out = {
        "build": str(build.name),
        "host_only": args.host_only,
        "n_inferences": args.inferences,
        "cold_us": cold,
        "warm_us": warm,
        "warm_mean_us": (statistics.mean(warm) if warm else None),
        "speedup_cold_over_warm_mean": (cold / statistics.mean(warm) if warm else None),
    }
    res_dir = Path("benchmarks")
    res_dir.mkdir(exist_ok=True)
    suffix = "_host" if args.host_only else "_serve"
    res_path = res_dir / f"bench_distilbert{suffix}.json"
    res_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {res_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
