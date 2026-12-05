"""Run the same input through ONNX Runtime and the WSE simulator, assert outputs match.

Usage:
    python benchmarks/compare_correctness.py path/to/model.onnx [--build build/] [--atol 1e-5]

Exit code 0 = bit-equivalent within tolerance. Non-zero = mismatch.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def _model_input_shape(onnx_path: Path) -> tuple[int, ...]:
    model = onnx.load(str(onnx_path))
    inp = model.graph.input[0]
    shape = []
    for dim in inp.type.tensor_type.shape.dim:
        v = dim.dim_value
        shape.append(v if v > 0 else 1)
    return tuple(shape)


def _run_onnx(onnx_path: Path, x: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return sess.run(None, {name: x.astype(np.float32)})[0]


def _run_wse(build_dir: Path, x: np.ndarray) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        in_path = tmp_path / "in.npy"
        out_path = tmp_path / "out.npy"
        np.save(in_path, x)
        subprocess.run(
            [sys.executable, "run.py", "--input", str(in_path), "--output", str(out_path)],
            cwd=build_dir,
            check=True,
        )
        return np.load(out_path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    shape = _model_input_shape(args.model)
    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal(shape, dtype=np.float32)

    print(f"input shape: {shape}")
    print("running ONNX Runtime (CPU)...")
    y_onnx = _run_onnx(args.model, x).reshape(-1)
    print(f"  output shape: {y_onnx.shape}")

    print("running WSE simulator...")
    y_wse = _run_wse(args.build, x).reshape(-1)
    print(f"  output shape: {y_wse.shape}")

    if y_onnx.shape != y_wse.shape:
        print(f"FAIL: shape mismatch ONNX {y_onnx.shape} vs WSE {y_wse.shape}")
        return 2

    abs_err = np.abs(y_onnx - y_wse)
    max_abs = float(abs_err.max())
    max_rel = float((abs_err / np.maximum(np.abs(y_onnx), 1e-12)).max())
    print(f"  max abs err: {max_abs:.3e}")
    print(f"  max rel err: {max_rel:.3e}")

    if np.allclose(y_onnx, y_wse, atol=args.atol, rtol=args.rtol):
        print("PASS: outputs match within tolerance")
        return 0

    print(f"FAIL: outputs differ beyond atol={args.atol} rtol={args.rtol}")
    print(f"  onnx[:5] = {y_onnx[:5]}")
    print(f"  wse[:5]  = {y_wse[:5]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
