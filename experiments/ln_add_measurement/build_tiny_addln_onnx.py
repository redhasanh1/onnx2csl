"""v1.65 Day 11.5: tiny Gemm -> Add -> LayerNorm ONNX for the fused
vs un-fused measurement. Mirrors the v1.65 Day 8 build_tiny_ffn_onnx
shape so wall-time numbers are directly comparable.

The Add takes two activation inputs (the Gemm output + a separate
residual input). This is the exact pattern transformer blocks
produce after self-attention or after the FFN, and it's what
`_detect_ln_add_pattern` folds into a FusedLnAddLayer.

Output: experiments/ln_add_measurement/tiny_addln.onnx
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def build(out_path: Path, D: int, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    # PyTorch nn.Linear export convention: Gemm with transB=1, W as [out, in].
    W = (rng.standard_normal((D, D)) * 0.1).astype(np.float32)
    b = (rng.standard_normal(D) * 0.05).astype(np.float32)
    gamma = rng.standard_normal(D).astype(np.float32)
    beta  = (rng.standard_normal(D) * 0.1).astype(np.float32)

    nodes = [
        helper.make_node(
            "Gemm", inputs=["x", "W", "b"], outputs=["g"],
            alpha=1.0, beta=1.0, transB=1, name="proj"),
        helper.make_node(
            "Add", inputs=["g", "r"], outputs=["sum"], name="residual"),
        helper.make_node(
            "LayerNormalization",
            inputs=["sum", "gamma", "beta"],
            outputs=["y"], name="ln", axis=-1, epsilon=1e-5),
    ]
    initializers = [
        numpy_helper.from_array(W,     name="W"),
        numpy_helper.from_array(b,     name="b"),
        numpy_helper.from_array(gamma, name="gamma"),
        numpy_helper.from_array(beta,  name="beta"),
    ]
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D]),
        helper.make_tensor_value_info("r", TensorProto.FLOAT, [1, D]),
    ]
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, D])]

    graph = helper.make_graph(nodes, "tiny_addln", inputs, outputs, initializers)
    model = helper.make_model(
        graph, producer_name="onnx2csl-v1.65-day11.5",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    print(f"wrote {out_path}  (D={D})")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path,
                   default=Path(__file__).resolve().parent / "tiny_addln.onnx")
    p.add_argument("--D", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build(args.out, args.D, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
