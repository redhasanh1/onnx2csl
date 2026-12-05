"""Export a tiny ONNX model that exercises ONLY the RMSNorm pattern
in the form HuggingFace LLaMA-family exports use:

    Pow(x, 2) -> ReduceMean(axis=-1) -> Add(eps) -> Sqrt
        -> Div(1.0, sqrt) -> Mul(x, inv_rms) -> Mul(gamma, normalized)

Used by tests/integration to verify the RMSNorm parser pattern
detector + RmsNorm orchestrator handler bit-match the ONNX Runtime
reference.

Output:  examples/tiny_rmsnorm.onnx  (single RMSNorm, [1, 8, 16] input,
                                      gamma vector at D=16).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main() -> None:
    rng = np.random.default_rng(0)
    D = 16
    M = 4
    eps = 1e-6
    gamma = rng.standard_normal(D).astype(np.float32)
    # Tiny Gemm at the tail so the parser's "needs ≥1 Gemm/MatMul/Conv"
    # gate is satisfied. The Gemm projects D=16 -> M=4 logits.
    proj = rng.standard_normal((D, M)).astype(np.float32)

    g = numpy_helper.from_array(gamma, "gamma")
    two = numpy_helper.from_array(np.array(2.0, dtype=np.float32), "const_two")
    eps_t = numpy_helper.from_array(np.array(eps, dtype=np.float32), "const_eps")
    one = numpy_helper.from_array(np.array(1.0, dtype=np.float32), "const_one")
    p = numpy_helper.from_array(proj, "proj")

    nodes = [
        helper.make_node("Pow", ["x", "const_two"], ["x_sq"], name="pow"),
        helper.make_node("ReduceMean", ["x_sq"], ["mean_sq"],
                         name="reduce_mean", axes=[-1], keepdims=1),
        helper.make_node("Add", ["mean_sq", "const_eps"], ["var_eps"], name="add"),
        helper.make_node("Sqrt", ["var_eps"], ["rms"], name="sqrt"),
        helper.make_node("Div", ["const_one", "rms"], ["inv_rms"], name="div"),
        helper.make_node("Mul", ["x", "inv_rms"], ["normalized"], name="mul0"),
        helper.make_node("Mul", ["gamma", "normalized"], ["rms_out"], name="mul1"),
        helper.make_node("MatMul", ["rms_out", "proj"], ["y"], name="proj_matmul"),
    ]

    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, D])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, M])
    graph = helper.make_graph(nodes, "tiny_rmsnorm",
                              inputs=[inp], outputs=[out],
                              initializer=[g, two, eps_t, one, p])
    model = helper.make_model(graph,
                              opset_imports=[helper.make_opsetid("", 17)],
                              producer_name="onnx2csl-test")
    model.ir_version = 9

    out_path = Path(__file__).resolve().parent / "tiny_rmsnorm.onnx"
    onnx.save(model, str(out_path))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
