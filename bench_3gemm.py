"""v1.38 validation: 3-Gemm MLP through `--serve` with parallel prewarm.

Builds a tiny 3-layer MLP (Gemm 16→16, ReLU, Gemm 16→16, ReLU, Gemm 16→16),
emits a build dir, compiles each Gemm, runs n inferences via the
session pool, captures cold/warm wall.

Run from WSL where cs_python is on PATH.
"""
from __future__ import annotations
import argparse, json, statistics, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper


def build_onnx(path: Path, K: int = 16) -> None:
    """3-Gemm MLP: x -> Gemm0 -> ReLU -> Gemm1 -> ReLU -> Gemm2 -> y"""
    rng = np.random.RandomState(11)
    x  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, K])
    y  = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, K])
    inits = []
    for i in range(3):
        W = (rng.randn(K, K) * 0.1).astype(np.float32)
        b = np.zeros(K, dtype=np.float32)
        inits.append(helper.make_tensor(f"W{i}", TensorProto.FLOAT, [K, K], W.flatten().tolist()))
        inits.append(helper.make_tensor(f"b{i}", TensorProto.FLOAT, [K], b.flatten().tolist()))
    nodes = [
        helper.make_node("Gemm", ["x",  "W0", "b0"], ["h0"], name="g0", alpha=1.0, beta=1.0, transA=0, transB=1),
        helper.make_node("Relu", ["h0"], ["h0r"], name="r0"),
        helper.make_node("Gemm", ["h0r","W1", "b1"], ["h1"], name="g1", alpha=1.0, beta=1.0, transA=0, transB=1),
        helper.make_node("Relu", ["h1"], ["h1r"], name="r1"),
        helper.make_node("Gemm", ["h1r","W2", "b2"], ["y"],  name="g2", alpha=1.0, beta=1.0, transA=0, transB=1),
    ]
    g = helper.make_graph(nodes, "3gemm_mlp", [x], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("-n", "--inferences", type=int, default=3)
    p.add_argument("--no-prewarm", action="store_true")
    p.add_argument("--host-only", action="store_true")
    args = p.parse_args()

    REPO = Path(__file__).resolve().parent
    sys.path.insert(0, str(REPO))
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    work = Path(tempfile.mkdtemp(prefix="3gemm_"))
    print(f"workdir = {work}")
    onnx_path = work / "mlp.onnx"
    build = work / "build"
    K = 16

    build_onnx(onnx_path, K=K)
    model = parse(onnx_path)
    om = onnx.load(str(onnx_path))
    in_shape = tuple((d.dim_value or 1) for d in om.graph.input[0].type.tensor_type.shape.dim)
    emit_cnn(model, build, in_shape, onnx_input_name="x")
    print(f"build dir: {build}")

    if not args.host_only:
        print("\n=== compiling 3 Gemm kernels (sequential) ===")
        for layer in ("gemm_0", "gemm_1", "gemm_2"):
            t0 = time.perf_counter()
            r = subprocess.run(["bash", "commands.sh"],
                               cwd=str(build / layer),
                               capture_output=True, text=True)
            dt = time.perf_counter() - t0
            if r.returncode != 0:
                print(f"  {layer}: COMPILE FAILED ({dt:.1f}s)")
                print(r.stderr[-500:])
                return 1
            print(f"  {layer}: compile OK ({dt:.1f}s)")

    rng = np.random.RandomState(7)
    for i in range(args.inferences):
        X = rng.randn(1, K).astype(np.float32)
        np.save(build / f"_x{i}.npy", X)

    cmd = [sys.executable, "run.py", "--serve"]
    if args.host_only: cmd.append("--host-only")
    if args.no_prewarm: cmd.append("--no-prewarm")
    print(f"\n=== launching --serve ({'host-only' if args.host_only else 'cs_python'}, "
          f"prewarm={'OFF' if args.no_prewarm else 'ON'}) ===")
    proc = subprocess.Popen(cmd, cwd=str(build),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, bufsize=1)

    spawn_t0 = time.perf_counter()
    while True:
        line = proc.stdout.readline()
        if not line:
            print("server died before ready"); return 1
        s = line.lstrip()
        if s.startswith("{"):
            print(f"  ready in {time.perf_counter()-spawn_t0:.2f}s: {line.strip()}")
            break
        sys.stdout.write(f"  [server] {line}")

    elapsed_us: list[float] = []
    for i in range(args.inferences):
        req = {"input": str(build / f"_x{i}.npy"), "output": str(build / f"_y{i}.npy")}
        t0 = time.perf_counter()
        proc.stdin.write(json.dumps(req) + "\n"); proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                print(f"server died on inference {i+1}"); return 1
            s = line.lstrip()
            if s.startswith("{"):
                resp = json.loads(line); break
        wall = time.perf_counter() - t0
        if not resp.get("ok"):
            print(f"  inference {i+1}: FAILED — {resp.get('error')}"); return 1
        elapsed_us.append(resp["elapsed_us"])
        print(f"  inference {i+1}: server={resp['elapsed_us']/1e6:.2f}s  client={wall:.2f}s")

    proc.stdin.write(json.dumps({"action": "exit"}) + "\n"); proc.stdin.flush()
    try: proc.wait(timeout=20)
    except subprocess.TimeoutExpired: proc.kill()

    print(f"\n=== summary ===")
    cold = elapsed_us[0]
    warm = elapsed_us[1:]
    print(f"  cold (inference 1):  {cold/1e6:.2f} s")
    if warm:
        wm = statistics.mean(warm)
        print(f"  warm mean:           {wm/1e6:.2f} s")
        print(f"  warm range:          {min(warm)/1e6:.2f}—{max(warm)/1e6:.2f} s")
        print(f"  cold/warm:           {cold/wm:.2f}x")

    out = {
        "model": "3gemm_mlp_K16",
        "host_only": args.host_only,
        "prewarm": not args.no_prewarm,
        "n_inferences": args.inferences,
        "elapsed_us_per_inference": elapsed_us,
        "cold_us": cold,
        "warm_us": warm,
        "warm_mean_us": (statistics.mean(warm) if warm else None),
        "speedup_cold_over_warm": (cold / statistics.mean(warm) if warm else None),
    }
    suffix = ("_host" if args.host_only else "_serve") + ("_noprewarm" if args.no_prewarm else "")
    res = REPO / "benchmarks" / f"bench_3gemm{suffix}.json"
    res.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
