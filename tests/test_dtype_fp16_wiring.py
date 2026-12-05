"""v1.51 wiring test: --dtype fp16 propagates through emit_cnn so the
build directory contains the f16 kernel siblings (gemm_fp16.csl,
matmul_f16.csl, layernorm_f16.csl, rmsnorm_f16.csl) and the manifest
carries a per-step dtype field. Host-only run produces argmax-stable
output vs the fp32 build.

Erf/Softmax/Attention deliberately stay fp32 in v1.51 (poly coeffs span
8 OoM and underflow in IEEE f16). Mixed precision is v1.52+.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _build_gemm_relu_gemm_onnx(path: Path, K: int = 32, H: int = 64, M: int = 16) -> None:
    """Tiny MLP: x:[K] -> Gemm(W1:[H,K], b1:[H]) -> ReLU -> Gemm(W2:[M,H], b2:[M]) -> y:[M]."""
    rng = np.random.RandomState(0)
    W1 = rng.randn(H, K).astype(np.float32) * 0.1
    b1 = rng.randn(H).astype(np.float32) * 0.05
    W2 = rng.randn(M, H).astype(np.float32) * 0.1
    b2 = rng.randn(M).astype(np.float32) * 0.05
    x  = helper.make_tensor_value_info("x", TensorProto.FLOAT, [K])
    y  = helper.make_tensor_value_info("y", TensorProto.FLOAT, [M])
    inits = [
        helper.make_tensor("W1", TensorProto.FLOAT, [H, K], W1.flatten().tolist()),
        helper.make_tensor("b1", TensorProto.FLOAT, [H],    b1.flatten().tolist()),
        helper.make_tensor("W2", TensorProto.FLOAT, [M, H], W2.flatten().tolist()),
        helper.make_tensor("b2", TensorProto.FLOAT, [M],    b2.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["x", "W1", "b1"], ["h"],   name="g1",
                         alpha=1.0, beta=1.0, transA=0, transB=1),
        helper.make_node("Relu", ["h"], ["hr"],              name="relu"),
        helper.make_node("Gemm", ["hr", "W2", "b2"], ["y"],  name="g2",
                         alpha=1.0, beta=1.0, transA=0, transB=1),
    ]
    g = helper.make_graph(nodes, "tiny_mlp", [x], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_emit_cnn_fp16_swaps_gemm_kernel(tmp_path):
    """fp16 build should stage gemm_fp16.csl + layout_template_fp16.csl, and
    each Gemm step's meta.json + manifest carry dtype=fp16."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    build = tmp_path / "build_fp16"
    _build_gemm_relu_gemm_onnx(onnx_path)
    model = parse(onnx_path)
    emit_cnn(model, build, (32,), onnx_input_name="x", dtype="fp16")

    # Both gemm dirs should have the f16 kernel files.
    for gemm_idx in (0, 1):
        d = build / f"gemm_{gemm_idx}"
        assert d.is_dir(), f"missing {d}"
        # The pe_program.csl should be the FP16 kernel — check for the f16
        # type signature that's only in gemm_fp16.csl.
        pe = (d / "pe_program.csl").read_text()
        assert "f16" in pe, f"gemm_{gemm_idx}/pe_program.csl is not the f16 kernel"
        meta = json.loads((d / "meta.json").read_text())
        assert meta["dtype"] == "fp16"
        # run_layer.py is the FP16 template — has the f16 packing helper.
        rl = (d / "run_layer.py").read_text()
        assert "_pack_f16_pairs" in rl

    manifest = json.loads((build / "manifest.json").read_text())
    gemm_steps = [s for s in manifest["steps"] if s.get("op") == "Gemm"]
    assert len(gemm_steps) == 2
    for s in gemm_steps:
        assert s["dtype"] == "fp16"


def test_emit_cnn_fp32_default_unchanged(tmp_path):
    """Regression guard: dtype default still produces f32 kernels and meta."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    build = tmp_path / "build_fp32"
    _build_gemm_relu_gemm_onnx(onnx_path)
    model = parse(onnx_path)
    emit_cnn(model, build, (32,), onnx_input_name="x")  # default dtype=fp32

    for gemm_idx in (0, 1):
        d = build / f"gemm_{gemm_idx}"
        meta = json.loads((d / "meta.json").read_text())
        assert meta["dtype"] == "fp32"
        # f16 packing helper must NOT be present in the fp32 run_layer.py.
        assert "_pack_f16_pairs" not in (d / "run_layer.py").read_text()

    manifest = json.loads((build / "manifest.json").read_text())
    gemm_steps = [s for s in manifest["steps"] if s.get("op") == "Gemm"]
    for s in gemm_steps:
        assert s["dtype"] == "fp32"


def test_fp16_matmul_kernel_swap(tmp_path):
    """When --dtype fp16 + --matmul-on-pe, the shared MatMul kernel dir
    should stage matmul_f16.csl + matmul_f16_layout.csl."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [8, 64])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [64, 128])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 128])
    Wa = np.eye(64, dtype=np.float32)
    Wb = np.eye(128, dtype=np.float32)
    inits = [
        helper.make_tensor("Wa", TensorProto.FLOAT, [64, 64], Wa.flatten().tolist()),
        helper.make_tensor("ba", TensorProto.FLOAT, [64], np.zeros(64, dtype=np.float32).flatten().tolist()),
        helper.make_tensor("Wb", TensorProto.FLOAT, [128, 128], Wb.flatten().tolist()),
        helper.make_tensor("bb", TensorProto.FLOAT, [128], np.zeros(128, dtype=np.float32).flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["a", "Wa", "ba"], ["ha"], name="ga",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("Gemm", ["b", "Wb", "bb"], ["hb"], name="gb",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("MatMul", ["ha", "hb"], ["y"], name="mm"),
    ]
    g = helper.make_graph(nodes, "mm", [a, b], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx_path = tmp_path / "mm.onnx"
    onnx.save(m, str(onnx_path))

    build = tmp_path / "build"
    model = parse(onnx_path)
    emit_cnn(model, build, (8, 64),
             onnx_input_name="a", onnx_input_names=["a", "b"],
             matmul_on_pe=True, matmul_shape=(8, 64, 128),
             dtype="fp16")
    mm_kernel_dir = build / "_matmul_n8k64m128"
    pe = (mm_kernel_dir / "pe_program.csl").read_text()
    assert "f16" in pe, "matmul kernel should be the f16 variant"
    assert "@fmach" in pe and "@fmacs" not in pe.replace("// ", "").splitlines()[0:200].__str__() or "@fmach" in pe
    meta = json.loads((mm_kernel_dir / "meta.json").read_text())
    assert meta["dtype"] == "fp16"

    manifest = json.loads((build / "manifest.json").read_text())
    mm_steps = [s for s in manifest["steps"] if s.get("op") == "MatMul"]
    assert len(mm_steps) == 1
    assert mm_steps[0]["dtype"] == "fp16"
    assert mm_steps[0]["on_pe"] is True


def test_fp16_layernorm_kernel_swap(tmp_path):
    """LN under fp16 + --layernorm-on-pe: bucket dirs hold layernorm_f16.csl.

    Parser requires at least one Gemm/MatMul/Conv to accept the model, so
    we sandwich the LayerNorm between two trivial Gemms.
    """
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    x_val = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 16])
    y_val = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 16])
    rng = np.random.RandomState(0)
    Wpre = np.eye(16, dtype=np.float32)
    bpre = np.zeros(16, dtype=np.float32)
    Wpost = np.eye(16, dtype=np.float32)
    bpost = np.zeros(16, dtype=np.float32)
    gamma = rng.randn(16).astype(np.float32)
    beta  = rng.randn(16).astype(np.float32) * 0.1
    inits = [
        helper.make_tensor("Wpre", TensorProto.FLOAT, [16, 16], Wpre.flatten().tolist()),
        helper.make_tensor("bpre", TensorProto.FLOAT, [16], bpre.flatten().tolist()),
        helper.make_tensor("Wpost", TensorProto.FLOAT, [16, 16], Wpost.flatten().tolist()),
        helper.make_tensor("bpost", TensorProto.FLOAT, [16], bpost.flatten().tolist()),
        helper.make_tensor("gamma", TensorProto.FLOAT, [16], gamma.flatten().tolist()),
        helper.make_tensor("beta",  TensorProto.FLOAT, [16], beta.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["x", "Wpre", "bpre"], ["h"], name="g0",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("LayerNormalization", ["h", "gamma", "beta"], ["hn"],
                         name="ln", axis=-1, epsilon=1e-5),
        helper.make_node("Gemm", ["hn", "Wpost", "bpost"], ["y"], name="g1",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
    ]
    g = helper.make_graph(nodes, "ln_test", [x_val], [y_val], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx_path = tmp_path / "ln.onnx"
    onnx.save(m, str(onnx_path))

    build = tmp_path / "build"
    model = parse(onnx_path)
    emit_cnn(model, build, (4, 16), onnx_input_name="x",
             layernorm_on_pe=True, layernorm_seq_len=[4],
             dtype="fp16")

    bucket = build / "layernorm_0" / "n4"
    assert bucket.is_dir(), f"bucket dir missing: {bucket}"
    pe = (bucket / "pe_program.csl").read_text()
    assert "f16" in pe and "layernorm_f16" in pe.lower(), "LN bucket pe_program is not the f16 kernel"
    layout = (bucket / "layout.csl").read_text()
    assert "[*]f16" in layout
    meta = json.loads((bucket / "meta.json").read_text())
    assert meta["dtype"] == "fp16"
    rl = (bucket / "run_layer.py").read_text()
    assert "_pack_f16_pairs" in rl, "LN bucket run_layer.py missing f16 packing helper"

    manifest = json.loads((build / "manifest.json").read_text())
    ln_steps = [s for s in manifest["steps"] if s.get("op") == "LayerNorm"]
    assert len(ln_steps) == 1
    assert ln_steps[0]["dtype"] == "fp16"
    assert ln_steps[0]["on_pe"] is True


def test_fp16_rmsnorm_on_pe_emission(tmp_path):
    """RMSNorm under fp16 + buckets: gets on_pe=True with f16 kernel.

    The parser doesn't auto-detect RMSNorm from arbitrary ONNX ops
    reliably enough to use here, so we construct ParsedModel directly
    with a Gemm (to satisfy the compute-op invariant) plus an RmsNorm.
    """
    from onnx2csl.parser import ParsedModel, RmsNormLayer, GemmLayer
    from onnx2csl.cnn_emitter import emit_cnn

    rng = np.random.RandomState(0)
    Wpre = np.eye(16, dtype=np.float32)
    bpre = np.zeros(16, dtype=np.float32)
    gamma = rng.randn(16).astype(np.float32)
    g = GemmLayer(name="g_pre", weight=Wpre, bias=bpre,
                  inputs=["x"], output="h", in_dim=16, out_dim=16)
    rms = RmsNormLayer(name="rms_test", inputs=["h"], output="y",
                       weight=gamma, epsilon=1e-6)
    model = ParsedModel(layers=[g, rms], input_dim=16, output_dim=16)

    build = tmp_path / "build"
    emit_cnn(model, build, (4, 16), onnx_input_name="x",
             layernorm_seq_len=[4],  # repurposed as RMSNorm bucket spec
             dtype="fp16")

    rms_dir = build / "rmsnorm_0"
    bucket = rms_dir / "n4"
    assert bucket.is_dir(), f"RMSNorm bucket missing: {bucket}"
    pe = (bucket / "pe_program.csl").read_text()
    assert "f16" in pe and "rmsnorm_f16" in pe.lower()
    layout = (bucket / "layout.csl").read_text()
    assert "[*]f16" in layout
    assert '"beta"' not in layout, "RMSNorm layout must not export beta"
    meta = json.loads((bucket / "meta.json").read_text())
    assert meta["dtype"] == "fp16"
    rl = (bucket / "run_layer.py").read_text()
    assert "_pack_f16_pairs" in rl

    manifest = json.loads((build / "manifest.json").read_text())
    rms_steps = [s for s in manifest["steps"] if s.get("op") == "RmsNorm"]
    assert len(rms_steps) == 1
    assert rms_steps[0]["dtype"] == "fp16"
    assert rms_steps[0]["on_pe"] is True
    assert rms_steps[0]["kernel_buckets"] == [4]


def test_fp16_rmsnorm_under_fp32_stays_host(tmp_path):
    """Default dtype=fp32 should keep RMSNorm host-only (no on_pe)."""
    from onnx2csl.parser import ParsedModel, RmsNormLayer, GemmLayer
    from onnx2csl.cnn_emitter import emit_cnn

    rng = np.random.RandomState(0)
    Wpre = np.eye(16, dtype=np.float32)
    bpre = np.zeros(16, dtype=np.float32)
    gamma = rng.randn(16).astype(np.float32)
    g = GemmLayer(name="g_pre", weight=Wpre, bias=bpre,
                  inputs=["x"], output="h", in_dim=16, out_dim=16)
    rms = RmsNormLayer(name="rms", inputs=["h"], output="y",
                       weight=gamma, epsilon=1e-6)
    model = ParsedModel(layers=[g, rms], input_dim=16, output_dim=16)
    build = tmp_path / "build"
    emit_cnn(model, build, (4, 16), onnx_input_name="x",
             layernorm_seq_len=[4])  # default dtype=fp32

    # No bucket dirs should exist (no on-PE kernel emitted).
    assert not (build / "rmsnorm_0" / "n4").exists()
    manifest = json.loads((build / "manifest.json").read_text())
    rms_steps = [s for s in manifest["steps"] if s.get("op") == "RmsNorm"]
    assert len(rms_steps) == 1
    assert rms_steps[0]["dtype"] == "fp32"
    assert rms_steps[0]["on_pe"] is False


def test_fp16_host_only_argmax_matches_fp32(tmp_path):
    """End-to-end host-only run: fp16 build's output matches fp32 within a
    loose tolerance, AND argmax is identical (the silicon-pitch invariant)."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    _build_gemm_relu_gemm_onnx(onnx_path, K=32, H=64, M=16)

    # Build twice — fp32 reference and fp16 under test.
    build_f32 = tmp_path / "build_fp32"
    build_f16 = tmp_path / "build_fp16"
    model = parse(onnx_path)
    emit_cnn(model, build_f32, (32,), onnx_input_name="x")
    emit_cnn(parse(onnx_path), build_f16, (32,), onnx_input_name="x", dtype="fp16")

    # Run both --host-only with the same input.
    rng = np.random.RandomState(7)
    x = rng.randn(32).astype(np.float32)
    np.save(build_f32 / "x.npy", x)
    np.save(build_f16 / "x.npy", x)
    for build in (build_f32, build_f16):
        res = subprocess.run(
            [sys.executable, str(build / "run.py"),
             "--input", str(build / "x.npy"),
             "--output", str(build / "y.npy"),
             "--host-only"],
            cwd=build, capture_output=True, text=True,
        )
        assert res.returncode == 0, f"run.py {build.name} failed: {res.stderr}\n{res.stdout[-500:]}"

    y32 = np.load(build_f32 / "y.npy")
    y16 = np.load(build_f16 / "y.npy")

    # Loose tolerance — f16 has only ~10 bits of mantissa.
    np.testing.assert_allclose(y16, y32, rtol=0.05, atol=0.05)
    # Argmax-stability: the silicon-pitch invariant. This is what downstream
    # ops (softmax over logits, classification) actually rely on.
    assert np.argmax(y16) == np.argmax(y32), (
        f"argmax mismatch: f16={np.argmax(y16)} f32={np.argmax(y32)}\n"
        f"y16={y16}\n y32={y32}"
    )
