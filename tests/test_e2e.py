"""Smoke tests that don't require the Cerebras SDK.

These verify the parser/emitter pipeline produces a complete build/
directory from a tiny ONNX file. Tests that need cslc + the simulator
live in a separate suite gated by the CEREBRAS_SDK_AVAILABLE env var.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_tiny_mlp() -> Path:
    onnx_path = REPO_ROOT / "examples" / "tiny_mlp.onnx"
    if not onnx_path.exists():
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "examples" / "export_tiny_mlp.py")],
            check=True,
        )
    return onnx_path


def test_parser_accepts_tiny_mlp() -> None:
    from onnx2csl.parser import GemmLayer, ReluLayer, parse

    model = parse(_ensure_tiny_mlp())
    assert model.input_dim == 64
    assert model.output_dim == 10
    assert model.num_gemms == 2
    assert any(isinstance(layer, GemmLayer) for layer in model.layers)
    assert any(isinstance(layer, ReluLayer) for layer in model.layers)


def test_emitter_writes_full_build(tmp_path: Path) -> None:
    from onnx2csl.emitter import emit
    from onnx2csl.parser import parse

    model = parse(_ensure_tiny_mlp())
    out = emit(model, tmp_path / "build")

    assert (out / "manifest.json").exists()
    assert (out / "run.py").exists()
    assert (out / "gemm_0").is_dir()
    assert (out / "gemm_0" / "layout.csl").exists()
    assert (out / "gemm_0" / "pe_program.csl").exists()
    assert (out / "gemm_0" / "weights.npz").exists()
    assert (out / "gemm_0" / "commands.sh").exists()
    assert (out / "gemm_0" / "run_layer.py").exists()
    assert (out / "gemm_0" / "meta.json").exists()
    assert (out / "gemm_1").is_dir()

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["input_dim"] == 64
    assert manifest["output_dim"] == 10
    ops = [step["op"] for step in manifest["steps"]]
    assert ops == ["Gemm", "Relu", "Gemm"]

    # Sharding metadata is sane.
    meta_0 = json.loads((out / "gemm_0" / "meta.json").read_text())
    assert meta_0["M_real"] == 32
    assert meta_0["K"] == 64
    assert meta_0["M_padded"] == meta_0["width"] * meta_0["rows_per_pe"]
    assert meta_0["M_padded"] >= meta_0["M_real"]


def test_unsupported_op_raises() -> None:
    """Custom ONNX models with unsupported ops should fail loudly."""
    import onnx
    from onnx import TensorProto, helper

    from onnx2csl.parser import UnsupportedOpError, parse

    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    node = helper.make_node("Sigmoid", inputs=["x"], outputs=["y"], name="sig")
    graph = helper.make_graph([node], "test", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

    tmp = REPO_ROOT / "tests" / "_tmp_sigmoid.onnx"
    onnx.save(model, str(tmp))
    try:
        with pytest.raises(UnsupportedOpError):
            parse(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def test_tiny_rmsnorm_bit_exact_vs_ort(tmp_path: Path) -> None:
    """v1.25: parser detects the 7-node RMSNorm pattern (Pow→ReduceMean→
    Add→Sqrt→Div(1,_)→Mul(x,_)→Mul(γ,_)) and the orchestrator's
    numpy RmsNorm handler matches ORT bit-exactly within fp32 numerics.
    Same pattern is used by SmolLM / TinyLlama / LLaMA family."""
    import importlib.util
    import os
    import onnxruntime as ort
    from onnx2csl.emitter import emit
    from onnx2csl.parser import parse

    onnx_path = REPO_ROOT / "examples" / "tiny_rmsnorm.onnx"
    if not onnx_path.exists():
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "examples" / "export_tiny_rmsnorm.py")],
            check=True,
        )

    # Use the CNN emitter since RMSNorm steps are wired through it.
    from onnx2csl.cnn_emitter import emit_cnn
    import onnx as _onnx
    onnx_model = _onnx.load(str(onnx_path))
    in_shape = tuple((d.dim_value or 1)
                     for d in onnx_model.graph.input[0].type.tensor_type.shape.dim)
    in_name = onnx_model.graph.input[0].name

    model = parse(onnx_path)
    out = emit_cnn(model, tmp_path / "build_rms",
                   input_shape=in_shape, onnx_input_name=in_name)
    assert (out / "manifest.json").exists()
    manifest = json.loads((out / "manifest.json").read_text())
    assert any(s["op"] == "RmsNorm" for s in manifest["steps"]), \
        f"manifest has no RmsNorm step: ops={[s['op'] for s in manifest['steps']]}"

    # Run the emitted run.py against ORT.
    spec = importlib.util.spec_from_file_location("rms_run", out / "run.py")
    mod = importlib.util.module_from_spec(spec)
    cwd_save = os.getcwd()
    os.chdir(out)
    try:
        spec.loader.exec_module(mod)
        x = np.random.RandomState(42).randn(1, 8, 16).astype(np.float32)
        np.save(out / "_x.npy", x)
        mod.run(out / "_x.npy", out / "_y.npy", host_only=True)
        y_us = np.load(out / "_y.npy")
    finally:
        os.chdir(cwd_save)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    y_ort = sess.run(None, {in_name: x})[0]

    assert y_us.shape == y_ort.shape
    max_err = float(np.abs(y_us - y_ort).max())
    assert max_err < 1e-5, f"RMSNorm bit-exactness regressed: max_err={max_err:.3e}"


def test_ort_fallback_for_unsupported_op(tmp_path: Path) -> None:
    """v1.29: an op the parser doesn't recognize natively (here: Sign)
    falls through to an OrtFallback layer that captures the op as a
    standalone ONNX subgraph and runs it via onnxruntime at orchestrator
    time. Result must be bit-exact vs ORT-running-the-original-model.
    """
    import importlib.util
    import os
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
    from onnx2csl.cnn_emitter import emit_cnn
    from onnx2csl.parser import parse

    # tiny graph: x -> MatMul(W) -> Sign -> y
    rng = np.random.default_rng(11)
    D, M = 8, 4
    W = rng.standard_normal((D, M)).astype(np.float32)
    inits = [numpy_helper.from_array(W, "W")]
    nodes = [
        helper.make_node("MatMul", ["x", "W"], ["h"], name="mm"),
        helper.make_node("Sign", ["h"], ["y"], name="sign"),
    ]
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, M])
    graph = helper.make_graph(nodes, "tiny_sign",
                              inputs=[inp], outputs=[out],
                              initializer=inits)
    model = helper.make_model(graph,
                              opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx_path = tmp_path / "tiny_sign.onnx"
    onnx.save(model, str(onnx_path))

    parsed = parse(onnx_path)
    op_kinds = [type(layer).__name__ for layer in parsed.layers]
    assert "OrtFallbackLayer" in op_kinds, \
        f"Sign should fall back to OrtFallback; got layer types {op_kinds}"

    out_dir = emit_cnn(parsed, tmp_path / "build_sign",
                       input_shape=(1, D), onnx_input_name="x")
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert any(s["op"] == "OrtFallback" for s in manifest["steps"])

    # Run the emitted run.py against ORT on the same input.
    spec = importlib.util.spec_from_file_location("sign_run", out_dir / "run.py")
    mod = importlib.util.module_from_spec(spec)
    cwd_save = os.getcwd()
    os.chdir(out_dir)
    try:
        spec.loader.exec_module(mod)
        x = rng.standard_normal((1, D)).astype(np.float32)
        np.save(out_dir / "_x.npy", x)
        mod.run(out_dir / "_x.npy", out_dir / "_y.npy", host_only=True)
        y_us = np.load(out_dir / "_y.npy")
    finally:
        os.chdir(cwd_save)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    y_ort = sess.run(None, {"x": x})[0]
    # The transpiler's CV-path strips the leading batch dim at runtime
    # so y_us.shape may be (M,) where y_ort.shape is (1, M). Compare
    # values with a reshape — values must match bit-for-bit since both
    # paths ran the same ORT op underneath.
    np.testing.assert_array_equal(y_us.reshape(-1), y_ort.reshape(-1))


def test_tiny_llama_ffn_bit_exact_vs_ort(tmp_path: Path) -> None:
    """v1.26: a full LLaMA-style FFN block (RMSNorm + SwiGLU + 3
    projections) must be bit-exact vs ORT. Exercises the parser's
    RMSNorm pattern detector AND the SwiGLU op chain (Sigmoid + 2
    Mul) end-to-end."""
    import importlib.util
    import os
    import onnxruntime as ort
    from onnx2csl.cnn_emitter import emit_cnn
    from onnx2csl.parser import parse
    import onnx as _onnx

    onnx_path = REPO_ROOT / "examples" / "tiny_llama_ffn.onnx"
    if not onnx_path.exists():
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "examples" / "export_tiny_llama_ffn.py")],
            check=True,
        )

    onnx_model = _onnx.load(str(onnx_path))
    in_shape = tuple((d.dim_value or 1)
                     for d in onnx_model.graph.input[0].type.tensor_type.shape.dim)
    in_name = onnx_model.graph.input[0].name

    model = parse(onnx_path)
    out = emit_cnn(model, tmp_path / "build_llama_ffn",
                   input_shape=in_shape, onnx_input_name=in_name)
    manifest = json.loads((out / "manifest.json").read_text())
    ops = [s["op"] for s in manifest["steps"]]
    assert "RmsNorm" in ops, f"manifest missing RmsNorm step: {ops}"
    assert "Sigmoid" in ops, f"manifest missing Sigmoid step: {ops}"

    spec = importlib.util.spec_from_file_location("llama_ffn_run", out / "run.py")
    mod = importlib.util.module_from_spec(spec)
    cwd_save = os.getcwd()
    os.chdir(out)
    try:
        spec.loader.exec_module(mod)
        x = np.random.RandomState(0).randn(1, 8, 16).astype(np.float32)
        np.save(out / "_x.npy", x)
        mod.run(out / "_x.npy", out / "_y.npy", host_only=True)
        y_us = np.load(out / "_y.npy")
    finally:
        os.chdir(cwd_save)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    y_ort = sess.run(None, {in_name: x})[0]
    assert y_us.shape == y_ort.shape
    max_err = float(np.abs(y_us - y_ort).max())
    # SwiGLU + RMSNorm in tiny test should be near-bitwise (~1e-7);
    # cap at 1e-5 for headroom.
    assert max_err < 1e-5, f"LLaMA FFN bit-exactness regressed: max_err={max_err:.3e}"


def test_weights_match_onnx_initializers(tmp_path: Path) -> None:
    """The weights saved into weights.npz must match the ONNX file exactly."""
    import onnxruntime as ort

    from onnx2csl.emitter import emit
    from onnx2csl.parser import parse

    onnx_path = _ensure_tiny_mlp()
    model = parse(onnx_path)
    out = emit(model, tmp_path / "build")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1, model.input_dim), dtype=np.float32)
    y_onnx = sess.run(None, {sess.get_inputs()[0].name: x})[0].reshape(-1)

    # Replay the model in numpy using the saved (padded) weights to confirm parity.
    # Padded rows are zero so they don't affect the trimmed output.
    meta_0 = json.loads((out / "gemm_0" / "meta.json").read_text())
    meta_1 = json.loads((out / "gemm_1" / "meta.json").read_text())
    weights_0 = np.load(out / "gemm_0" / "weights.npz")
    weights_1 = np.load(out / "gemm_1" / "weights.npz")
    h_padded = weights_0["W"] @ x.reshape(-1) + weights_0["b"]
    h = np.maximum(h_padded[: meta_0["M_real"]], 0.0)
    y_padded = weights_1["W"] @ h + weights_1["b"]
    y_replayed = y_padded[: meta_1["M_real"]]

    np.testing.assert_allclose(y_onnx, y_replayed, atol=1e-5, rtol=1e-4)
