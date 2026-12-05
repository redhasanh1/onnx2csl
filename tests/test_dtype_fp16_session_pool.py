"""v1.51.5 wiring test: the persistent session driver pool now handles
fp16. Goal of v1.51.5: amortize apptainer mount across all kernel
launches under --dtype fp16 (was per-call in v1.51 — DistilBERT-scale
inferences would have paid 38 mounts × ~30s = ~20 min just on mounts).

We verify by inspecting the emitted driver scripts in the build dir:
  - `kernel_session_driver.py` (used for Gemm/Erf/Softmax) contains
    `_pack_f16_pairs` and the fp16 sibling handlers (`_load_gemm_fp16`,
    `_run_gemm_fp16`, `_run_unary_fp16`).
  - `ln_session_driver.py` carries the fp16 path inside `handle_ln`,
    plus `_pack_f16_pairs`.
  - The build dispatch (`run.py`) no longer routes fp16 Gemm through
    a per-call cs_python loop — call_kernel_session is the only path.
  - End-to-end: a tiny MLP build under --dtype fp16 + --host-only
    still produces argmax-stable output (regression for v1.51's
    test_fp16_host_only_argmax_matches_fp32).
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


def test_kernel_session_driver_carries_fp16_handlers(tmp_path):
    """The build's kernel_session_driver.py contains the fp16 load/run
    siblings + the f16 packing helper."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    build = tmp_path / "build_fp16"
    _build_gemm_relu_gemm_onnx(onnx_path)
    model = parse(onnx_path)
    emit_cnn(model, build, (32,), onnx_input_name="x", dtype="fp16")

    driver = (build / "kernel_session_driver.py").read_text()
    assert "_pack_f16_pairs" in driver, "fp16 packing helper missing from session driver"
    assert "def _load_gemm_fp16" in driver, "_load_gemm_fp16 sibling missing"
    assert "def _run_gemm_fp16" in driver, "_run_gemm_fp16 sibling missing"
    assert "def _run_unary_fp16" in driver, "_run_unary_fp16 sibling missing"
    # Dispatch reads meta dtype to pick the f16 path.
    assert 'meta.get("dtype") == "fp16"' in driver, "_load_layer dispatch must check meta dtype"
    # Both kernel_kind tags exist.
    assert '"gemm_fp16"' in driver and '"erf_fp16"' in driver and '"softmax_fp16"' in driver


def test_ln_session_driver_carries_fp16_path(tmp_path):
    """The build's ln_session_driver.py honors meta dtype and packs f16."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    # LN path requires a full CNN build with at least one LN layer; a
    # gemm-only model exercises kernel_session_driver but not the LN
    # one. Either way the LN driver script lives in every CNN build.
    onnx_path = tmp_path / "tiny_mlp.onnx"
    build = tmp_path / "build_fp16"
    _build_gemm_relu_gemm_onnx(onnx_path)
    model = parse(onnx_path)
    emit_cnn(model, build, (32,), onnx_input_name="x", dtype="fp16")

    driver = (build / "ln_session_driver.py").read_text()
    assert "_pack_f16_pairs" in driver, "ln_session_driver missing fp16 packing helper"
    # _key includes dtype so fp16 + fp32 buckets at the same (N, D, eps)
    # are different runtimes in the singleton dict.
    assert 'meta.get("dtype", "fp32")' in driver, "_key must include dtype"
    # handle_ln branches on dtype.
    assert 'is_fp16 = state.get("dtype") == "fp16"' in driver


def test_orchestrator_routes_fp16_gemm_through_pool(tmp_path):
    """v1.51 routed fp16 Gemm through a per-call cs_python loop. v1.51.5
    drops that — under fp16 the pool is the path. Verify by inspecting
    the orchestrator's run.py: no special fp16 fallback branch wrapping
    call_cs_python_layer for Gemm."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    build = tmp_path / "build_fp16"
    _build_gemm_relu_gemm_onnx(onnx_path)
    model = parse(onnx_path)
    emit_cnn(model, build, (32,), onnx_input_name="x", dtype="fp16")

    run_py = (build / "run.py").read_text()
    # The Gemm dispatch should have a single non-host_only path
    # (call_kernel_session). The v1.51 fp16 fallback wrapped
    # call_cs_python_layer in a per-row np.stack loop — that pattern
    # should be gone.
    assert "call_cs_python_layer(layer_dir, x_flat[i])" not in run_py, (
        "v1.51 fp16 Gemm fallback loop should be removed in v1.51.5"
    )
    # And the f32 fallback for fp16 builds should NOT be the only path.
    # call_kernel_session should be present in the Gemm branch.
    assert "call_kernel_session(layer_dir, x_flat)" in run_py


def test_fp16_host_only_argmax_still_matches_fp32(tmp_path):
    """Regression guard for v1.51's argmax-match property. Even with
    the persistent-pool changes, --host-only behavior is unchanged
    (the host path doesn't go near the session driver)."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    _build_gemm_relu_gemm_onnx(onnx_path, K=32, H=64, M=16)
    build_f32 = tmp_path / "build_fp32"
    build_f16 = tmp_path / "build_fp16"
    emit_cnn(parse(onnx_path), build_f32, (32,), onnx_input_name="x")
    emit_cnn(parse(onnx_path), build_f16, (32,), onnx_input_name="x", dtype="fp16")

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
        assert res.returncode == 0, f"run.py {build.name} failed: {res.stderr}\n{res.stdout[-400:]}"

    y32 = np.load(build_f32 / "y.npy")
    y16 = np.load(build_f16 / "y.npy")
    assert np.argmax(y16) == np.argmax(y32), (
        f"argmax mismatch: f16={np.argmax(y16)} f32={np.argmax(y32)}"
    )
