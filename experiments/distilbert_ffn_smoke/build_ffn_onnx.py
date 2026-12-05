"""v1.65 Day 17 (#1a): build a tiny ONNX with a single Gemm-ReLU-Gemm
at exact DistilBERT FFN shape (H=768, I=3072).

The actual DistilBERT FFN uses GELU between the two Gemms; the parser
fold only matches Gemm-ReLU-Gemm today. This synthetic ONNX is the
smoke vehicle for the 2D fused MLP kernel until the fold is extended
to Gemm-GELU-Gemm (Day 17 follow-up).

The Gemm shapes and PyTorch nn.Linear export convention (transB=1,
W = [out, in]) match the real model so the 2D fold + emit path
exercises the same code paths a real DistilBERT FFN would hit.

Output: experiments/distilbert_ffn_smoke/distilbert_ffn.onnx
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def build(out_path: Path, H: int = 768, I: int = 3072, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((I, H)) * 0.02).astype(np.float32)
    b1 = (rng.standard_normal(I) * 0.01).astype(np.float32)
    W2 = (rng.standard_normal((H, I)) * 0.02).astype(np.float32)
    b2 = (rng.standard_normal(H) * 0.01).astype(np.float32)

    nodes = [
        helper.make_node("Gemm", inputs=["x", "W1", "b1"], outputs=["h"],
                         alpha=1.0, beta=1.0, transB=1, name="ffn_up"),
        helper.make_node("Relu", inputs=["h"], outputs=["h_relu"],
                         name="ffn_relu"),
        helper.make_node("Gemm", inputs=["h_relu", "W2", "b2"], outputs=["y"],
                         alpha=1.0, beta=1.0, transB=1, name="ffn_down"),
    ]
    inits = [
        numpy_helper.from_array(W1, "W1"),
        numpy_helper.from_array(b1, "b1"),
        numpy_helper.from_array(W2, "W2"),
        numpy_helper.from_array(b2, "b2"),
    ]
    inputs  = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, H])]
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, H])]

    graph = helper.make_graph(nodes, "distilbert_ffn", inputs, outputs, inits)
    model = helper.make_model(
        graph, producer_name="onnx2csl-v1.65-day17",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    print(f"wrote {out_path}  (H={H}, I={I})")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path,
                   default=Path(__file__).resolve().parent / "distilbert_ffn.onnx")
    p.add_argument("--H", type=int, default=768)
    p.add_argument("--I", type=int, default=3072)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build(args.out, args.H, args.I, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
