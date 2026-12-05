"""v1.65 Day 7 (Hasan's "Day 2"): build a tiny FFN ONNX model for the
fused-MLP vs decomposed comparison.

Produces a single Gemm-ReLU-Gemm subgraph (a transformer FFN block
without surrounding attention/LN, which would complicate the
comparison). Defaults to H=16 I=64 fp16 — the same shape the kernel
smokes use, so we have known-good measurements to project from.

Output: experiments/fused_mlp_measurement/tiny_ffn.onnx
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def build(out_path: Path, H: int, I: int, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    # PyTorch nn.Linear ONNX export uses Gemm with transB=1 and W as
    # [out_features, in_features]. We follow that convention so the
    # parser's GemmLayer extraction picks W up the same way it does
    # for real ONNX models.
    W1 = (rng.standard_normal((I, H)) * 0.1).astype(np.float32)
    b1 = (rng.standard_normal(I) * 0.05).astype(np.float32)
    W2 = (rng.standard_normal((H, I)) * 0.1).astype(np.float32)
    b2 = (rng.standard_normal(H) * 0.05).astype(np.float32)

    nodes = [
        helper.make_node(
            "Gemm", inputs=["x", "W1", "b1"], outputs=["h"],
            alpha=1.0, beta=1.0, transB=1, name="ffn_up"),
        helper.make_node(
            "Relu", inputs=["h"], outputs=["h_relu"], name="ffn_relu"),
        helper.make_node(
            "Gemm", inputs=["h_relu", "W2", "b2"], outputs=["y"],
            alpha=1.0, beta=1.0, transB=1, name="ffn_dn"),
    ]
    initializers = [
        numpy_helper.from_array(W1, name="W1"),
        numpy_helper.from_array(b1, name="b1"),
        numpy_helper.from_array(W2, name="W2"),
        numpy_helper.from_array(b2, name="b2"),
    ]
    inputs  = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, H])]
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, H])]

    graph = helper.make_graph(nodes, "tiny_ffn", inputs, outputs, initializers)
    model = helper.make_model(
        graph, producer_name="onnx2csl-v1.65-day7",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    print(f"wrote {out_path}  (H={H}, I={I}, shapes: W1=[{I},{H}] W2=[{H},{I}])")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path,
                   default=Path(__file__).resolve().parent / "tiny_ffn.onnx")
    p.add_argument("--H", type=int, default=16)
    p.add_argument("--I", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build(args.out, args.H, args.I, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
