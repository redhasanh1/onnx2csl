"""Export a tiny LLaMA-style FFN block — exercises RMSNorm + SwiGLU
+ projections in the exact ONNX op patterns HuggingFace LLaMA-family
exports use.

Architecture (one transformer block's FFN sub-layer, no attention):

    x  -> RMSNorm -> normed
    gate = MatMul(normed, W_gate)
    up   = MatMul(normed, W_up)
    silu_gate = Mul(gate, Sigmoid(gate))           # SiLU(gate) inline
    ffn_in    = Mul(silu_gate, up)                 # SwiGLU gating
    y         = MatMul(ffn_in, W_down)

This exercises both architectural pieces our v1.25 work added:
- RMSNorm (7-node Pow→ReduceMean→Add→Sqrt→Div(1,_)→Mul(x,_)→Mul(γ,_))
- SwiGLU (Sigmoid + 2× Mul on a gate-and-up split)

Hidden dim is intentionally small so ORT comparison runs in ms.

Output:  examples/tiny_llama_ffn.onnx
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main() -> None:
    rng = np.random.default_rng(7)
    D = 16        # hidden / model dim
    DH = 32       # FFN intermediate dim (typically 4×D in real LLaMA;
                  #                       SwiGLU scales this differently)
    eps = 1e-6
    gamma   = rng.standard_normal(D).astype(np.float32)
    W_gate  = rng.standard_normal((D, DH)).astype(np.float32) * 0.1
    W_up    = rng.standard_normal((D, DH)).astype(np.float32) * 0.1
    W_down  = rng.standard_normal((DH, D)).astype(np.float32) * 0.1

    inits = [
        numpy_helper.from_array(gamma, "gamma"),
        numpy_helper.from_array(np.array(2.0, dtype=np.float32), "const_two"),
        numpy_helper.from_array(np.array(eps,  dtype=np.float32), "const_eps"),
        numpy_helper.from_array(np.array(1.0,  dtype=np.float32), "const_one"),
        numpy_helper.from_array(W_gate, "W_gate"),
        numpy_helper.from_array(W_up,   "W_up"),
        numpy_helper.from_array(W_down, "W_down"),
    ]

    nodes = [
        # RMSNorm subgraph (matches LLaMA-family ONNX export pattern).
        helper.make_node("Pow", ["x", "const_two"], ["x_sq"], name="pow"),
        helper.make_node("ReduceMean", ["x_sq"], ["mean_sq"],
                         name="reduce_mean", axes=[-1], keepdims=1),
        helper.make_node("Add", ["mean_sq", "const_eps"], ["var_eps"], name="add_eps"),
        helper.make_node("Sqrt", ["var_eps"], ["rms"], name="sqrt"),
        helper.make_node("Div", ["const_one", "rms"], ["inv_rms"], name="div"),
        helper.make_node("Mul", ["x", "inv_rms"], ["normed_pre_g"], name="mul_norm_x"),
        helper.make_node("Mul", ["gamma", "normed_pre_g"], ["normed"], name="mul_norm_g"),
        # SwiGLU FFN: y = (silu(gate) * up) @ W_down where
        #             silu(gate) = gate * sigmoid(gate).
        helper.make_node("MatMul", ["normed", "W_gate"], ["gate"], name="proj_gate"),
        helper.make_node("MatMul", ["normed", "W_up"],   ["up"],   name="proj_up"),
        helper.make_node("Sigmoid", ["gate"], ["sig_gate"], name="sigmoid_gate"),
        helper.make_node("Mul", ["gate", "sig_gate"], ["silu_gate"], name="silu_mul"),
        helper.make_node("Mul", ["silu_gate", "up"], ["ffn_in"], name="swiglu_mul"),
        helper.make_node("MatMul", ["ffn_in", "W_down"], ["y"], name="proj_down"),
    ]

    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, D])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, D])
    graph = helper.make_graph(nodes, "tiny_llama_ffn",
                              inputs=[inp], outputs=[out],
                              initializer=inits)
    model = helper.make_model(graph,
                              opset_imports=[helper.make_opsetid("", 17)],
                              producer_name="onnx2csl-test")
    model.ir_version = 9

    out_path = Path(__file__).resolve().parent / "tiny_llama_ffn.onnx"
    onnx.save(model, str(out_path))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
