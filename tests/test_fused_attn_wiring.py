"""v1.43 wiring test: parser auto-detects MatMul → Softmax → MatMul,
folds into FusedAttentionLayer, emit_cnn produces a single
`_fused_attn_n*k*d*v*` build dir, manifest has one FusedAttention
step instead of three. Host-only run produces output equivalent to
the decomposed reference.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _build_attn_onnx(path: Path, N_q: int = 8, N_k: int = 64,
                     d_k: int = 64, d_v: int = 64,
                     with_div: bool = True) -> None:
    """Tiny 3-input attention model:
        q[N_q, d_k] → MatMul(q, k_t) → [Div by sqrt(d_k)] → Softmax → MatMul(., v) → y

    Inputs Q, K^T, V are all activations (no initializers folded in).
    The parser's _fold_attention_pattern should collapse the chain.
    """
    q  = helper.make_tensor_value_info("q",  TensorProto.FLOAT, [N_q, d_k])
    kt = helper.make_tensor_value_info("kt", TensorProto.FLOAT, [d_k, N_k])
    v  = helper.make_tensor_value_info("v",  TensorProto.FLOAT, [N_k, d_v])
    y  = helper.make_tensor_value_info("y",  TensorProto.FLOAT, [N_q, d_v])
    nodes = [
        helper.make_node("MatMul", ["q", "kt"], ["scores"], name="qk"),
    ]
    inits = []
    softmax_in = "scores"
    if with_div:
        scale_const = np.array([math.sqrt(float(d_k))], dtype=np.float32)
        inits.append(helper.make_tensor("scale", TensorProto.FLOAT, [1], scale_const.flatten().tolist()))
        nodes.append(helper.make_node("Div", ["scores", "scale"], ["scaled"], name="scale_div"))
        softmax_in = "scaled"
    nodes.append(helper.make_node("Softmax", [softmax_in], ["probs"], name="softmax", axis=-1))
    nodes.append(helper.make_node("MatMul", ["probs", "v"], ["y"], name="pv"))
    g = helper.make_graph(nodes, "attn", [q, kt, v], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_parser_folds_attention_pattern(tmp_path):
    """Parser detects the 4-op pattern (with Div) and emits one
    FusedAttentionLayer."""
    from onnx2csl.parser import parse, FusedAttentionLayer
    onnx_path = tmp_path / "attn.onnx"
    _build_attn_onnx(onnx_path, N_q=8, N_k=64, d_k=64, d_v=64, with_div=True)
    model = parse(onnx_path)
    fused = [l for l in model.layers if isinstance(l, FusedAttentionLayer)]
    assert len(fused) == 1, f"expected 1 FusedAttentionLayer, got {[type(l).__name__ for l in model.layers]}"
    fa = fused[0]
    assert fa.inputs == ["q", "kt", "v"], f"unexpected fused inputs {fa.inputs}"
    assert fa.output == "y"
    expected_scale = 1.0 / math.sqrt(64.0)
    assert abs(fa.scale - expected_scale) < 1e-6, f"scale={fa.scale} != {expected_scale}"


def test_parser_folds_attention_pattern_no_div(tmp_path):
    """Parser detects the 3-op pattern (no Div) and emits one
    FusedAttentionLayer with scale=1.0."""
    from onnx2csl.parser import parse, FusedAttentionLayer
    onnx_path = tmp_path / "attn_nodiv.onnx"
    _build_attn_onnx(onnx_path, N_q=8, N_k=64, d_k=64, d_v=64, with_div=False)
    model = parse(onnx_path)
    fused = [l for l in model.layers if isinstance(l, FusedAttentionLayer)]
    assert len(fused) == 1
    assert fused[0].scale == 1.0


def _build_attn_with_reshapes_onnx(path: Path, N_q: int = 8, N_k: int = 64,
                                    d_k: int = 64, d_v: int = 64) -> None:
    """v1.44 test fixture: attention with Reshape + Transpose between
    canonical ops, matches what real ONNX exports often emit.

       q  → MatMul(q, kt)
              → Reshape(scores, [-1, N_k])     # absorb shape op
              → Mul(by 1/sqrt(d_k))             # Mul instead of Div
              → Reshape(back to original)       # absorb shape op
              → Softmax(axis=-1)
              → Transpose(perm=[0,1])           # absorb shape op (no-op for 2D, but exercises the path)
              → MatMul(., v)
    """
    q  = helper.make_tensor_value_info("q",  TensorProto.FLOAT, [N_q, d_k])
    kt = helper.make_tensor_value_info("kt", TensorProto.FLOAT, [d_k, N_k])
    v  = helper.make_tensor_value_info("v",  TensorProto.FLOAT, [N_k, d_v])
    y  = helper.make_tensor_value_info("y",  TensorProto.FLOAT, [N_q, d_v])
    scale_const = np.array([1.0 / math.sqrt(float(d_k))], dtype=np.float32)
    rs1_shape = np.array([-1, N_k], dtype=np.int64)
    rs2_shape = np.array([N_q, N_k], dtype=np.int64)
    inits = [
        helper.make_tensor("scale", TensorProto.FLOAT, [1], scale_const.flatten().tolist()),
        helper.make_tensor("rs1_shape", TensorProto.INT64, [2], rs1_shape.flatten().tolist()),
        helper.make_tensor("rs2_shape", TensorProto.INT64, [2], rs2_shape.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("MatMul",    ["q", "kt"], ["scores"], name="qk"),
        helper.make_node("Reshape",   ["scores", "rs1_shape"], ["scores_r"], name="rs1"),
        helper.make_node("Mul",       ["scores_r", "scale"], ["scaled"], name="scale_mul"),
        helper.make_node("Reshape",   ["scaled", "rs2_shape"], ["scaled_r"], name="rs2"),
        helper.make_node("Softmax",   ["scaled_r"], ["probs"], name="softmax", axis=-1),
        helper.make_node("Transpose", ["probs"], ["probs_t"], name="t1", perm=[0, 1]),
        helper.make_node("MatMul",    ["probs_t", "v"], ["y"], name="pv"),
    ]
    g = helper.make_graph(nodes, "attn_rs", [q, kt, v], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_v44_parser_skips_reshape_transpose_and_accepts_mul(tmp_path):
    """v1.44: detector walks through Reshape + Transpose + Mul(by const)
    to find MatMul -> ... -> Softmax -> ... -> MatMul."""
    from onnx2csl.parser import parse, FusedAttentionLayer
    onnx_path = tmp_path / "attn_rs.onnx"
    _build_attn_with_reshapes_onnx(onnx_path, N_q=8, N_k=64, d_k=64, d_v=64)
    model = parse(onnx_path)
    fused = [l for l in model.layers if isinstance(l, FusedAttentionLayer)]
    assert len(fused) == 1, f"expected 1 fused, got {[type(l).__name__ for l in model.layers]}"
    fa = fused[0]
    assert fa.inputs == ["q", "kt", "v"]
    expected_scale = 1.0 / math.sqrt(64.0)
    assert abs(fa.scale - expected_scale) < 1e-6, f"scale={fa.scale} expected={expected_scale}"
    # All intermediate Reshape/Transpose/Mul should be absorbed
    other = [l for l in model.layers if not isinstance(l, FusedAttentionLayer)]
    assert all(type(l).__name__ not in ("ReshapeLayer", "TransposeLayer")
               for l in other), \
        f"intermediate shape ops not absorbed: {[type(l).__name__ for l in other]}"


def test_emit_fused_attn_writes_kernel_dir(tmp_path):
    """When --fused-attention-on-pe is set, emit_cnn writes the
    kernel build dir and manifest carries on_pe + shape metadata."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn
    onnx_path = tmp_path / "attn.onnx"
    build = tmp_path / "build"
    _build_attn_onnx(onnx_path, N_q=8, N_k=64, d_k=64, d_v=64, with_div=True)
    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    in_name = onnx_model.graph.input[0].name
    in_shape = (8, 64)
    in_names = [i.name for i in onnx_model.graph.input]

    emit_cnn(model, build, in_shape,
             onnx_input_name=in_name, onnx_input_names=in_names,
             fused_attention_on_pe=True, fused_attn_shape=(8, 64, 64, 64))

    kernel_dir = build / "_fused_attn_nq8_nk64_dk64_dv64"
    assert kernel_dir.is_dir()
    for f in ("layout.csl", "pe_program.csl", "meta.json", "commands.sh", "run_layer.py"):
        assert (kernel_dir / f).exists(), f"missing {f}"

    manifest = json.loads((build / "manifest.json").read_text())
    fa_steps = [s for s in manifest["steps"] if s.get("op") == "FusedAttention"]
    assert len(fa_steps) == 1
    s = fa_steps[0]
    assert s["on_pe"] is True
    assert s["layer_dir"] == "_fused_attn_nq8_nk64_dk64_dv64"
    assert s["kernel_N_q"] == 8 and s["N_k"] == 64
    assert s["d_k"] == 64 and s["d_v"] == 64

    meta = json.loads((kernel_dir / "meta.json").read_text())
    assert meta["op"] == "FusedAttention"


def test_emit_fused_attn_rejects_overshape(tmp_path):
    """Storage > 48KB SRAM should raise pre-cslc."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn
    onnx_path = tmp_path / "huge.onnx"
    build = tmp_path / "build"
    # K_t + V at N_k=128, d=64 = 64KB > 48KB
    _build_attn_onnx(onnx_path, N_q=8, N_k=128, d_k=64, d_v=64, with_div=True)
    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    in_name = onnx_model.graph.input[0].name
    in_names = [i.name for i in onnx_model.graph.input]
    try:
        emit_cnn(model, build, (8, 64),
                 onnx_input_name=in_name, onnx_input_names=in_names,
                 fused_attention_on_pe=True, fused_attn_shape=(8, 128, 64, 64))
        assert False, "expected ValueError for over-budget storage"
    except ValueError as e:
        assert "48 KB" in str(e) or "SRAM" in str(e)


def test_host_only_fused_attn_matches_decomposed(tmp_path):
    """Generated run.py with --host-only computes
    softmax(Q @ K^T / sqrt(d_k)) @ V and the result matches a direct
    numpy reference."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn
    onnx_path = tmp_path / "attn.onnx"
    build = tmp_path / "build"
    _build_attn_onnx(onnx_path, N_q=8, N_k=64, d_k=64, d_v=64, with_div=True)
    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    in_name = onnx_model.graph.input[0].name
    in_names = [i.name for i in onnx_model.graph.input]
    emit_cnn(model, build, (8, 64),
             onnx_input_name=in_name, onnx_input_names=in_names,
             fused_attention_on_pe=True, fused_attn_shape=(8, 64, 64, 64))

    rng = np.random.RandomState(13)
    Q  = rng.randn(8, 64).astype(np.float32) * 0.1
    K_t = rng.randn(64, 64).astype(np.float32) * 0.1   # this is K^T per the model
    V  = rng.randn(64, 64).astype(np.float32) * 0.1
    np.savez(build / "_inputs.npz", q=Q, kt=K_t, v=V)

    res = subprocess.run(
        [sys.executable, str(build / "run.py"),
         "--input", str(build / "_inputs.npz"),
         "--output", str(build / "_y.npy"),
         "--host-only"],
        cwd=build, capture_output=True, text=True,
    )
    assert res.returncode == 0, f"run.py failed: {res.stderr}\nstdout: {res.stdout[-500:]}"
    Y = np.load(build / "_y.npy")
    # Reference: Y = softmax(Q @ K^T / sqrt(d_k), axis=-1) @ V.
    # Note the model's first MatMul is MatMul(Q, K^T), so the
    # passed-in K^T variable here IS K^T already. The fused kernel
    # path's host fallback computes Q @ K_input directly and that's
    # the right answer when K_input == K^T.
    from scipy.special import softmax as scipy_softmax
    scores = (Q @ K_t) / math.sqrt(64.0)
    expected = (scipy_softmax(scores, axis=-1) @ V).astype(np.float32)
    np.testing.assert_allclose(Y, expected, rtol=0, atol=2e-5)
