"""v1.52 wiring test: --dtype fp16 propagates through emit_cnn for the
polynomial Erf and Softmax kernels too. Per-step manifest dtype field
populated; the shared kernel dirs (_erf_n*d* and _softmax_n*d*) hold
the mixed-precision f16 sibling kernels.

Mixed precision: I/O buffers are f16, polynomial coefficients stay f32
(span 6+ OoM, a8/a9 of the exp poly are subnormal in f16 and would
flush). Internal compute stays f32, so kernel cycle count is unchanged
from v1.32/v1.34; the win is host-transfer bandwidth halving and clean
upstream-downstream dtype contract under --dtype fp16.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _build_gemm_erf_gemm_onnx(path: Path, K: int = 16, H: int = 16, M: int = 16) -> None:
    """Tiny graph: x:[K] -> Gemm -> Erf -> Gemm -> y:[M]. The Erf
    op is a stock ONNX node; the parser detects it as UnaryOpLayer."""
    rng = np.random.RandomState(0)
    W1 = rng.randn(H, K).astype(np.float32) * 0.1
    b1 = rng.randn(H).astype(np.float32) * 0.05
    W2 = rng.randn(M, H).astype(np.float32) * 0.1
    b2 = rng.randn(M).astype(np.float32) * 0.05
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [K])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [M])
    inits = [
        helper.make_tensor("W1", TensorProto.FLOAT, [H, K], W1.flatten().tolist()),
        helper.make_tensor("b1", TensorProto.FLOAT, [H],    b1.flatten().tolist()),
        helper.make_tensor("W2", TensorProto.FLOAT, [M, H], W2.flatten().tolist()),
        helper.make_tensor("b2", TensorProto.FLOAT, [M],    b2.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["x", "W1", "b1"], ["h1"], name="g1",
                         alpha=1.0, beta=1.0, transA=0, transB=1),
        helper.make_node("Erf",  ["h1"], ["he"], name="erf"),
        helper.make_node("Gemm", ["he", "W2", "b2"], ["y"], name="g2",
                         alpha=1.0, beta=1.0, transA=0, transB=1),
    ]
    g = helper.make_graph(nodes, "erf_test", [x], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def _build_gemm_softmax_gemm_onnx(path: Path, N: int = 4, D: int = 16, M: int = 16) -> None:
    """Tiny graph: x:[N,D] -> Gemm -> Softmax(axis=-1) -> Gemm -> y:[N,M]."""
    rng = np.random.RandomState(0)
    Wpre = np.eye(D, dtype=np.float32)
    bpre = np.zeros(D, dtype=np.float32)
    Wpost = np.eye(M, dtype=np.float32)  # M == D here
    bpost = np.zeros(M, dtype=np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [N, D])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [N, M])
    inits = [
        helper.make_tensor("Wpre", TensorProto.FLOAT, [D, D], Wpre.flatten().tolist()),
        helper.make_tensor("bpre", TensorProto.FLOAT, [D], bpre.flatten().tolist()),
        helper.make_tensor("Wpost", TensorProto.FLOAT, [M, M], Wpost.flatten().tolist()),
        helper.make_tensor("bpost", TensorProto.FLOAT, [M], bpost.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["x", "Wpre", "bpre"], ["h1"], name="g1",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("Softmax", ["h1"], ["hs"], name="sm", axis=-1),
        helper.make_node("Gemm", ["hs", "Wpost", "bpost"], ["y"], name="g2",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
    ]
    g = helper.make_graph(nodes, "sm_test", [x], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_emit_erf_fp16_swaps_kernel(tmp_path):
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "erf.onnx"
    build = tmp_path / "build_fp16"
    _build_gemm_erf_gemm_onnx(onnx_path, K=16, H=16, M=16)
    model = parse(onnx_path)
    emit_cnn(model, build, (16,), onnx_input_name="x",
             erf_on_pe=True, erf_shape=(1, 16),
             dtype="fp16")

    erf_dir = build / "_erf_n1d16"
    assert erf_dir.is_dir()
    pe = (erf_dir / "pe_program.csl").read_text()
    assert "f16" in pe and "erf_f16" in pe.lower()
    layout = (erf_dir / "layout.csl").read_text()
    assert "[*]f16" in layout
    meta = json.loads((erf_dir / "meta.json").read_text())
    assert meta["dtype"] == "fp16"
    rl = (erf_dir / "run_layer.py").read_text()
    assert "_pack_f16_pairs" in rl, "Erf kernel run_layer.py missing f16 packing helper"

    manifest = json.loads((build / "manifest.json").read_text())
    erf_steps = [s for s in manifest["steps"] if s.get("op") == "Erf"]
    assert len(erf_steps) == 1
    assert erf_steps[0]["dtype"] == "fp16"
    assert erf_steps[0]["on_pe"] is True


def test_emit_erf_fp32_default_unchanged(tmp_path):
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "erf.onnx"
    build = tmp_path / "build_fp32"
    _build_gemm_erf_gemm_onnx(onnx_path, K=16, H=16, M=16)
    model = parse(onnx_path)
    emit_cnn(model, build, (16,), onnx_input_name="x",
             erf_on_pe=True, erf_shape=(1, 16))  # default dtype=fp32

    erf_dir = build / "_erf_n1d16"
    pe = (erf_dir / "pe_program.csl").read_text()
    # The fp32 erf.csl must NOT carry "f16" anywhere meaningful.
    assert "[D]f16" not in pe
    assert "@fmach" not in pe  # f16 FMA must not appear in fp32 build
    meta = json.loads((erf_dir / "meta.json").read_text())
    assert meta["dtype"] == "fp32"
    rl = (erf_dir / "run_layer.py").read_text()
    assert "_pack_f16_pairs" not in rl


def test_emit_softmax_fp16_swaps_kernel(tmp_path):
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "sm.onnx"
    build = tmp_path / "build_fp16"
    _build_gemm_softmax_gemm_onnx(onnx_path, N=4, D=16, M=16)
    model = parse(onnx_path)
    emit_cnn(model, build, (4, 16), onnx_input_name="x",
             softmax_on_pe=True, softmax_shape=(4, 16),
             dtype="fp16")

    sm_dir = build / "_softmax_n4d16"
    assert sm_dir.is_dir()
    pe = (sm_dir / "pe_program.csl").read_text()
    assert "f16" in pe and "softmax_f16" in pe.lower()
    layout = (sm_dir / "layout.csl").read_text()
    assert "[*]f16" in layout
    meta = json.loads((sm_dir / "meta.json").read_text())
    assert meta["dtype"] == "fp16"
    rl = (sm_dir / "run_layer.py").read_text()
    assert "_pack_f16_pairs" in rl

    manifest = json.loads((build / "manifest.json").read_text())
    sm_steps = [s for s in manifest["steps"] if s.get("op") == "Softmax"]
    assert len(sm_steps) == 1
    assert sm_steps[0]["dtype"] == "fp16"
    assert sm_steps[0]["on_pe"] is True


def test_softmax_fp16_rejects_odd_D(tmp_path):
    """f16 transfers are u32-paired, so the buffer length MUST be even.
    The emitter should refuse a softmax build with odd D under fp16."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "sm.onnx"
    _build_gemm_softmax_gemm_onnx(onnx_path, N=4, D=16, M=16)
    model = parse(onnx_path)
    build = tmp_path / "build"
    try:
        emit_cnn(model, build, (4, 16), onnx_input_name="x",
                 softmax_on_pe=True, softmax_shape=(4, 17),  # odd D
                 dtype="fp16")
        assert False, "expected ValueError for odd D under fp16"
    except ValueError as e:
        assert "even" in str(e).lower() or "% 2" in str(e)


def test_erf_coefficients_stay_f32_in_fp16_build(tmp_path):
    """v1.52 design: under fp16, polynomial coefficients stay f32 (uniform
    pattern with softmax — softmax's a8/a9 are subnormal in f16). The
    coefficient broadcast vectors in erf_f16.csl must still be [D]f32."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "erf.onnx"
    build = tmp_path / "build_fp16"
    _build_gemm_erf_gemm_onnx(onnx_path, K=16, H=16, M=16)
    model = parse(onnx_path)
    emit_cnn(model, build, (16,), onnx_input_name="x",
             erf_on_pe=True, erf_shape=(1, 16),
             dtype="fp16")

    pe = (build / "_erf_n1d16" / "pe_program.csl").read_text()
    # Coefficient broadcast vectors must be f32. The var declaration may
    # have aligned whitespace (e.g. "var c1_vec:  [D]f32") so match the
    # var line and look for [D]f32 inside it.
    import re
    for cn in ("c1_vec", "c3_vec", "c5_vec", "c7_vec", "c9_vec", "c11_vec"):
        line = next((ln for ln in pe.splitlines() if f"var {cn}" in ln), None)
        assert line is not None, f"{cn} declaration missing"
        assert "[D]f32" in line and "[D]f16" not in line, (
            f"{cn} should be [D]f32 under fp16, got: {line!r}"
        )


def test_softmax_coefficients_stay_f32_in_fp16_build(tmp_path):
    """Same as above for softmax — its 11 coefficient vectors (a0..a9
    plus minK_vec) must remain f32. a8/a9 are SUBNORMAL in f16 and
    would flush, breaking exp accuracy at the [-K, 0] tail."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "sm.onnx"
    build = tmp_path / "build_fp16"
    _build_gemm_softmax_gemm_onnx(onnx_path, N=4, D=16, M=16)
    model = parse(onnx_path)
    emit_cnn(model, build, (4, 16), onnx_input_name="x",
             softmax_on_pe=True, softmax_shape=(4, 16),
             dtype="fp16")

    pe = (build / "_softmax_n4d16" / "pe_program.csl").read_text()
    for an in ("a0_vec", "a1_vec", "a2_vec", "a3_vec", "a4_vec",
               "a5_vec", "a6_vec", "a7_vec", "a8_vec", "a9_vec",
               "minK_vec"):
        assert f"var {an}:" in pe, f"{an} must exist in softmax_f16.csl"
        # All coefficient vectors should be [D]f32.
        # The check is at the var line; look for "[D]f32" near the name.
        # Simpler: just ensure no "[D]f16" coefficients leaked.
        coeff_line = next((line for line in pe.splitlines() if f"var {an}" in line), "")
        assert "[D]f32" in coeff_line, f"{an} should be [D]f32, got line: {coeff_line!r}"
