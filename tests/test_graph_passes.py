"""v1.45 graph-level optimization tests.

One test per pass:
  1. _fold_constants:                Add(init, init) -> single initializer
  2. _eliminate_dead_layers:         unused subgraph dropped
  3. _detect_gelu_pattern (exact):   x*0.5*(1+Erf(x/sqrt(2))) -> GeluLayer
  4. _fuse_conv_relu:                Conv -> ReLU folded into ConvLayer.fused_relu
  5. _fuse_conv_relu (Clip / ReLU6): Conv -> Clip(0, 6) -> fused_relu + fused_clip_max=6
  6. _eliminate_redundant_transposes: Transpose pair with cancelling perms dropped
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _save(model, path: Path) -> None:
    m = helper.make_model(model, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


# ---------------------------------------------------------------------------
# Pass 1: constant folding
# ---------------------------------------------------------------------------

def test_fold_constants_add_two_initializers(tmp_path):
    """Add(init_a, init_b) where both inputs are initializers should be
    pre-computed at parse time. After the fold pass, the inner Add's
    BinaryOpLayer is gone and inits_extended carries the result.

    Build:  x → Gemm(x, W=I, b=0) → Mul(., c) → y
    where c = Add(c1_init, c2_init). The outer Mul stays
    (it has one activation input); the inner Add folds.
    """
    from onnx2csl.parser import parse, BinaryOpLayer
    K = 8
    W = np.eye(K, dtype=np.float32)
    bg = np.zeros(K, dtype=np.float32)
    c1 = np.full((K,), 0.5, dtype=np.float32)
    c2 = np.full((K,), 0.25, dtype=np.float32)
    inits = [
        helper.make_tensor("W",  TensorProto.FLOAT, [K, K], W.flatten().tolist()),
        helper.make_tensor("bg", TensorProto.FLOAT, [K],    bg.flatten().tolist()),
        helper.make_tensor("c1", TensorProto.FLOAT, [K],    c1.flatten().tolist()),
        helper.make_tensor("c2", TensorProto.FLOAT, [K],    c2.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["x", "W", "bg"], ["h"], name="gemm",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("Add", ["c1", "c2"], ["c"], name="add_consts"),
        helper.make_node("Mul", ["h", "c"],  ["y"], name="mul_outer"),
    ]
    xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, K])
    yo = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, K])
    g = helper.make_graph(nodes, "fold_consts", [xi], [yo], initializer=inits)
    onnx_path = tmp_path / "fold.onnx"
    _save(g, onnx_path)

    model = parse(onnx_path)
    # Only the outer Mul should remain as a BinaryOpLayer; the inner
    # Add over two initializers should have folded.
    binops = [l for l in model.layers if isinstance(l, BinaryOpLayer)]
    assert len(binops) == 1, f"expected 1 BinaryOpLayer (outer Mul), got {len(binops)}: " \
                              f"{[(type(l).__name__, l.name) for l in model.layers]}"
    assert binops[0].op == "Mul", f"surviving BinaryOpLayer should be Mul, got {binops[0].op}"
    # The folded sum lives in inits_extended now.
    folded = model._inits_extended.get("c")
    assert folded is not None, "inner Add result 'c' not in inits_extended"
    np.testing.assert_allclose(folded, c1 + c2, atol=0)


# ---------------------------------------------------------------------------
# Pass 2: dead-code elimination
# ---------------------------------------------------------------------------

def test_dce_drops_unreached_relu(tmp_path):
    """Add a ReluLayer whose output isn't consumed by the model output.
    DCE should drop it. Reference path Gemm → y stays."""
    from onnx2csl.parser import parse, ReluLayer
    K = 8
    W = np.eye(K, dtype=np.float32); b = np.zeros(K, dtype=np.float32)
    inits = [
        helper.make_tensor("W", TensorProto.FLOAT, [K, K], W.flatten().tolist()),
        helper.make_tensor("b", TensorProto.FLOAT, [K],    b.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["x", "W", "b"], ["y"], name="gemm",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        # An orphan Relu producing 'dead' — never referenced by graph output.
        helper.make_node("Relu", ["y"], ["dead"], name="orphan_relu"),
    ]
    xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, K])
    yo = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, K])
    g = helper.make_graph(nodes, "dce", [xi], [yo], initializer=inits)
    onnx_path = tmp_path / "dce.onnx"
    _save(g, onnx_path)
    model = parse(onnx_path)
    # The orphan Relu should be eliminated.
    relus = [l for l in model.layers if isinstance(l, ReluLayer)]
    assert len(relus) == 0, f"orphan ReluLayer not DCE'd: {[(type(l).__name__, l.name, l.output) for l in model.layers]}"


# ---------------------------------------------------------------------------
# Pass 3: GELU detection (exact)
# ---------------------------------------------------------------------------

def test_detect_exact_gelu(tmp_path):
    """Exact GELU canonical form:
       y = 0.5 * x * (1 + Erf(x / sqrt(2)))
    decomposed as the 5-op chain Div→Erf→Add→Mul→Mul.
    Should fold to a single GeluLayer with approximate='exact'.
    """
    from onnx2csl.parser import parse, GeluLayer
    K = 8
    W = np.eye(K, dtype=np.float32); b = np.zeros(K, dtype=np.float32)
    sqrt2 = np.array([math.sqrt(2.0)], dtype=np.float32)
    one = np.array([1.0], dtype=np.float32)
    half = np.array([0.5], dtype=np.float32)
    inits = [
        helper.make_tensor("W",      TensorProto.FLOAT, [K, K], W.flatten().tolist()),
        helper.make_tensor("b",      TensorProto.FLOAT, [K],    b.flatten().tolist()),
        helper.make_tensor("sqrt2",  TensorProto.FLOAT, [1],    sqrt2.flatten().tolist()),
        helper.make_tensor("one",    TensorProto.FLOAT, [1],    one.flatten().tolist()),
        helper.make_tensor("half",   TensorProto.FLOAT, [1],    half.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["x", "W", "b"], ["h"], name="gemm",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("Div", ["h", "sqrt2"], ["h_div"], name="div"),
        helper.make_node("Erf", ["h_div"],     ["e"],     name="erf"),
        helper.make_node("Add", ["e", "one"],  ["e_p1"],  name="add1"),
        helper.make_node("Mul", ["e_p1", "half"], ["e_p1_h"], name="mul_half"),
        helper.make_node("Mul", ["h", "e_p1_h"], ["y"],   name="mul_x"),
    ]
    xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, K])
    yo = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, K])
    g = helper.make_graph(nodes, "gelu_exact", [xi], [yo], initializer=inits)
    onnx_path = tmp_path / "gelu.onnx"
    _save(g, onnx_path)
    model = parse(onnx_path)
    gelus = [l for l in model.layers if isinstance(l, GeluLayer)]
    assert len(gelus) == 1, \
        f"expected 1 GeluLayer, got {[type(l).__name__ for l in model.layers]}"
    assert gelus[0].approximate == "exact"


# ---------------------------------------------------------------------------
# Pass 4: Conv+ReLU fusion
# ---------------------------------------------------------------------------

def test_fuse_conv_relu(tmp_path):
    """Conv → ReLU two-node graph should collapse to one ConvLayer
    with fused_relu=True; no ReluLayer in the IR."""
    from onnx2csl.parser import parse, ConvLayer, ReluLayer
    out_c, in_c, kh, kw = 4, 3, 3, 3
    H, W = 8, 8
    weight = np.random.RandomState(0).randn(out_c, in_c, kh, kw).astype(np.float32) * 0.1
    bias = np.zeros(out_c, dtype=np.float32)
    inits = [
        helper.make_tensor("W", TensorProto.FLOAT, [out_c, in_c, kh, kw], weight.flatten().tolist()),
        helper.make_tensor("b", TensorProto.FLOAT, [out_c], bias.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Conv", ["x", "W", "b"], ["h"], name="conv",
                         kernel_shape=[kh, kw], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1),
        helper.make_node("Relu", ["h"], ["y"], name="relu"),
    ]
    xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, in_c, H, W])
    yo = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, out_c, H, W])
    g = helper.make_graph(nodes, "conv_relu", [xi], [yo], initializer=inits)
    onnx_path = tmp_path / "convrelu.onnx"
    _save(g, onnx_path)
    model = parse(onnx_path)
    convs = [l for l in model.layers if isinstance(l, ConvLayer)]
    relus = [l for l in model.layers if isinstance(l, ReluLayer)]
    assert len(convs) == 1, f"expected 1 ConvLayer, got {len(convs)}"
    assert len(relus) == 0, f"ReluLayer not fused, got {len(relus)}"
    assert convs[0].fused_relu is True
    assert convs[0].fused_clip_max is None
    # The Conv's output should be the original Relu's output ('y'), so
    # downstream consumers (the model output here) still see the right name.
    assert convs[0].output == "y"


def test_fuse_conv_clip_relu6(tmp_path):
    """Conv → Clip(0, 6) (the ReLU6 pattern in MobileNetV2) folds to
    ConvLayer.fused_relu=True + fused_clip_max=6.0."""
    from onnx2csl.parser import parse, ConvLayer, ClipLayer
    out_c, in_c, kh, kw = 4, 3, 3, 3
    H, W = 8, 8
    weight = np.random.RandomState(0).randn(out_c, in_c, kh, kw).astype(np.float32) * 0.1
    bias = np.zeros(out_c, dtype=np.float32)
    mn = np.array([0.0], dtype=np.float32)
    mx = np.array([6.0], dtype=np.float32)
    inits = [
        helper.make_tensor("W",  TensorProto.FLOAT, [out_c, in_c, kh, kw], weight.flatten().tolist()),
        helper.make_tensor("b",  TensorProto.FLOAT, [out_c], bias.flatten().tolist()),
        helper.make_tensor("mn", TensorProto.FLOAT, [1], mn.flatten().tolist()),
        helper.make_tensor("mx", TensorProto.FLOAT, [1], mx.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Conv", ["x", "W", "b"], ["h"], name="conv",
                         kernel_shape=[kh, kw], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1),
        helper.make_node("Clip", ["h", "mn", "mx"], ["y"], name="clip"),
    ]
    xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, in_c, H, W])
    yo = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, out_c, H, W])
    g = helper.make_graph(nodes, "conv_clip", [xi], [yo], initializer=inits)
    onnx_path = tmp_path / "convclip.onnx"
    _save(g, onnx_path)
    model = parse(onnx_path)
    convs = [l for l in model.layers if isinstance(l, ConvLayer)]
    clips = [l for l in model.layers if isinstance(l, ClipLayer)]
    assert len(convs) == 1
    assert len(clips) == 0, "ClipLayer should be fused"
    assert convs[0].fused_relu is True
    assert convs[0].fused_clip_max == 6.0


# ---------------------------------------------------------------------------
# Pass 5: redundant transpose elimination
# ---------------------------------------------------------------------------

def test_drop_identity_transpose_pair(tmp_path):
    """Two consecutive Transpose ops with cancelling perms (perm B
    composed with perm A == identity) should both drop and the
    downstream consumer should see the original input.

    Build:  x → Transpose(perm=[1,0]) → Transpose(perm=[1,0]) → Gemm → y
    The Transpose pair is identity; should drop, leaving Gemm consume x.
    """
    from onnx2csl.parser import parse, TransposeLayer, GemmLayer
    K = 8
    W = np.eye(K, dtype=np.float32); b = np.zeros(K, dtype=np.float32)
    inits = [
        helper.make_tensor("W", TensorProto.FLOAT, [K, K], W.flatten().tolist()),
        helper.make_tensor("b", TensorProto.FLOAT, [K], b.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Transpose", ["x"], ["xt"],  name="t1", perm=[1, 0]),
        helper.make_node("Transpose", ["xt"], ["xtt"], name="t2", perm=[1, 0]),
        helper.make_node("Gemm", ["xtt", "W", "b"], ["y"], name="gemm",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
    ]
    xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [K, K])
    yo = helper.make_tensor_value_info("y", TensorProto.FLOAT, [K, K])
    g = helper.make_graph(nodes, "tr_pair", [xi], [yo], initializer=inits)
    onnx_path = tmp_path / "tr.onnx"
    _save(g, onnx_path)
    model = parse(onnx_path)
    transposes = [l for l in model.layers if isinstance(l, TransposeLayer)]
    gemms = [l for l in model.layers if isinstance(l, GemmLayer)]
    assert len(transposes) == 0, f"expected 0 TransposeLayers, got {len(transposes)}"
    assert len(gemms) == 1, f"Gemm vanished?"
    # The Gemm's input should now reference 'x' directly (rewired).
    assert gemms[0].inputs[0] == "x", \
        f"Gemm input not rewired to 'x', got {gemms[0].inputs[0]!r}"
