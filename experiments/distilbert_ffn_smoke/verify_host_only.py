"""Day 17 #1a verification: run the 2D-MLP build dir in --host-only
mode and compare output to a numpy reference.

--host-only skips simfab but still exercises the orchestrator dispatch
for FusedMlp (which now picks the 2D path based on meta.kernel_kind).
The host_only branch runs the math in numpy with f16 cast points to
match what the on-PE kernel would produce. If outputs match numpy,
the path is wired correctly through the IR + dispatch."""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def main():
    repo = Path(__file__).resolve().parent.parent.parent
    build = repo / "experiments/distilbert_ffn_smoke/build_2d"
    onnx_path = repo / "experiments/distilbert_ffn_smoke/distilbert_ffn.onnx"

    # Load the same weights the ONNX has
    model = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    W1 = inits["W1"]; b1 = inits["b1"]
    W2 = inits["W2"]; b2 = inits["b2"]
    rng = np.random.default_rng(7)
    # Input matches what --host-only path expects: (B=1, H=768)
    x = (rng.standard_normal((1, 768)) * 0.5).astype(np.float32)
    in_path  = repo / "experiments/distilbert_ffn_smoke/x.npy"
    out_path = repo / "experiments/distilbert_ffn_smoke/y.npy"
    np.save(in_path, x)

    # Run the build in host-only mode
    cmd = [sys.executable, str(build / "run.py"),
           "--input", str(in_path), "--output", str(out_path),
           "--host-only"]
    print(f"running: {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-400:])
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        return 1
    y_us = np.load(out_path).astype(np.float32)

    # Numpy reference with fp16 cast points matching the kernel
    xc  = x.astype(np.float16).astype(np.float32)
    W1c = W1.astype(np.float16).astype(np.float32)
    b1c = b1.astype(np.float16).astype(np.float32)
    W2c = W2.astype(np.float16).astype(np.float32)
    b2c = b2.astype(np.float16).astype(np.float32)
    h = np.maximum(xc @ W1c.T + b1c, 0.0)
    y_ref = h @ W2c.T + b2c

    err = np.abs(y_us - y_ref)
    print(f"\ny_us shape:  {y_us.shape}")
    print(f"y_ref shape: {y_ref.shape}")
    print(f"max_abs_err: {err.max():.4e}")
    print(f"mean_abs_err: {err.mean():.4e}")
    # The host_only branch should be exact match (numpy == numpy).
    ok = err.max() < 1e-3
    print(f"PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
