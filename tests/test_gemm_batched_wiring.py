"""v1.61.5 wiring test: --gemm-batch N + --dtype fp16 routes through
emit_cnn so each Gemm step compiles with gemm_batched_fp16.csl,
adjusts width to fit the [N, K] X buffer, and the manifest carries
batch_n. The persistent driver pool then dispatches via
_load_gemm_batched_fp16 / _run_gemm_batched_fp16.

These tests check structure + dispatch decisions; the actual on-simfab
cycle measurement was done by v1.61 Fix 2's
benchmarks/gemm_batched_fp16_v161_first.json.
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
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [K])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [M])
    inits = [
        helper.make_tensor("W1", TensorProto.FLOAT, [H, K], W1.flatten().tolist()),
        helper.make_tensor("b1", TensorProto.FLOAT, [H],    b1.flatten().tolist()),
        helper.make_tensor("W2", TensorProto.FLOAT, [M, H], W2.flatten().tolist()),
        helper.make_tensor("b2", TensorProto.FLOAT, [M],    b2.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["x", "W1", "b1"], ["h"], name="g1",
                         alpha=1.0, beta=1.0, transA=0, transB=1),
        helper.make_node("Relu", ["h"], ["hr"], name="relu"),
        helper.make_node("Gemm", ["hr", "W2", "b2"], ["y"], name="g2",
                         alpha=1.0, beta=1.0, transA=0, transB=1),
    ]
    g = helper.make_graph(nodes, "tiny_mlp", [x], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_gemm_batch_under_fp16_swaps_kernel(tmp_path):
    """--gemm-batch 8 + --dtype fp16 should stage gemm_batched_fp16.csl
    in every Gemm dir and write batch_n into meta.json."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    build = tmp_path / "build_batched"
    _build_gemm_relu_gemm_onnx(onnx_path, K=32, H=64, M=16)
    model = parse(onnx_path)
    emit_cnn(model, build, (32,), onnx_input_name="x",
             dtype="fp16", gemm_batch=8)

    for gemm_idx in (0, 1):
        d = build / f"gemm_{gemm_idx}"
        assert d.is_dir()
        pe = (d / "pe_program.csl").read_text()
        assert "gemm_batched_fp16" in pe.lower(), (
            f"gemm_{gemm_idx}/pe_program.csl is not the batched f16 kernel"
        )
        # The batched kernel has N as a param + outer N-loop.
        assert "param N: i16" in pe
        assert "for (@range(i16, N))" in pe
        layout = (d / "layout.csl").read_text()
        # Capital X/Y exports (vs lowercase x/y in the per-row kernel).
        assert '@export_name("X", [*]f16, true)' in layout
        assert '@export_name("Y", [*]f16, true)' in layout
        meta = json.loads((d / "meta.json").read_text())
        assert meta["dtype"] == "fp16"
        assert meta["batch_n"] == 8
        assert meta["op"] == "Gemm"
        cmds = (d / "commands.sh").read_text()
        assert "N:8" in cmds, "commands.sh must pass N:8 to cslc"


def test_gemm_batch_default_keeps_per_row_path(tmp_path):
    """Default gemm_batch=1 should keep the legacy gemm_fp16.csl
    per-row kernel (regression guard for v1.51-shipped builds)."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    build = tmp_path / "build_default"
    _build_gemm_relu_gemm_onnx(onnx_path, K=32, H=64, M=16)
    model = parse(onnx_path)
    # No gemm_batch arg -> default 1.
    emit_cnn(model, build, (32,), onnx_input_name="x", dtype="fp16")

    d = build / "gemm_0"
    pe = (d / "pe_program.csl").read_text()
    assert "gemm_batched" not in pe.lower()
    meta = json.loads((d / "meta.json").read_text())
    assert "batch_n" not in meta or meta.get("batch_n", 1) == 1


def test_gemm_batch_under_fp32_falls_through(tmp_path):
    """fp32 builds ignore --gemm-batch (no batched fp32 kernel exists).
    Should silently fall through to the legacy gemm.csl path."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    build = tmp_path / "build_fp32"
    _build_gemm_relu_gemm_onnx(onnx_path, K=32, H=64, M=16)
    model = parse(onnx_path)
    emit_cnn(model, build, (32,), onnx_input_name="x",
             dtype="fp32", gemm_batch=8)  # batch ignored under fp32

    d = build / "gemm_0"
    pe = (d / "pe_program.csl").read_text()
    assert "gemm_batched" not in pe.lower()
    meta = json.loads((d / "meta.json").read_text())
    assert "batch_n" not in meta


def test_gemm_batched_storage_check_picks_smaller_width(tmp_path):
    """The batched width picker must increase width to make room for
    the [N, K] X buffer when needed. At K=128 batch_n=16 fp16:
        per-PE budget = 47 KB
        X buffer = 16 * 128 * 2 = 4 KB (always present)
        W = rows_per_pe * 128 * 2
        With width=1: rows_per_pe = M_out -> W could overflow.
    """
    from onnx2csl.cnn_emitter import _pick_width_batched_fp16

    # Tight case: very small problem, batch fits at width=1.
    width, rpp = _pick_width_batched_fp16(out_dim=64, in_dim=64, batch_n=4)
    assert width >= 1 and rpp * width >= 64
    # Bigger: M=4096 K=768 batch_n=16 — needs wider sharding.
    width, rpp = _pick_width_batched_fp16(out_dim=4096, in_dim=768, batch_n=16)
    assert width >= 4
    # Per-PE budget check.
    per_pe = rpp * 768 * 2 + rpp * 2 + 16 * 768 * 2 + 16 * rpp * 2
    assert per_pe <= 47 * 1024


def test_gemm_batched_rejects_overshape(tmp_path):
    """When K and batch_n are both huge, even max-width can't fit.
    Picker must raise OverflowError."""
    from onnx2csl.cnn_emitter import _pick_width_batched_fp16
    try:
        _pick_width_batched_fp16(out_dim=8, in_dim=131072, batch_n=512)
        assert False, "expected OverflowError"
    except OverflowError as e:
        assert "doesn't fit" in str(e).lower() or "doesn" in str(e).lower()


def test_gemm_batched_persistent_driver_dispatch_string(tmp_path):
    """The emitted kernel_session_driver.py contains the batched
    load/run handlers + the dispatch reads meta['batch_n']."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    build = tmp_path / "build_batched"
    _build_gemm_relu_gemm_onnx(onnx_path, K=32, H=64, M=16)
    model = parse(onnx_path)
    emit_cnn(model, build, (32,), onnx_input_name="x",
             dtype="fp16", gemm_batch=8)

    drv = (build / "kernel_session_driver.py").read_text()
    assert "def _load_gemm_batched_fp16" in drv
    assert "def _run_gemm_batched_fp16" in drv
    assert 'meta.get("batch_n", 1)' in drv, "dispatch must read batch_n"
    assert '"gemm_batched_fp16"' in drv
    # Per-call pattern: ONE memcpy_h2d_rowbcast for all N rows + ONE launch.
    # The driver loops over chunks if total N > batch_n.
    assert "memcpy_h2d_rowbcast" in drv
    assert "n_chunks" in drv


def test_fp16_host_only_argmax_still_matches_under_batch(tmp_path):
    """Regression: argmax-stable host-only inference doesn't break
    when --gemm-batch 8 is configured. The host path doesn't go through
    the batched kernel anyway, but the build dir must remain valid."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_mlp.onnx"
    _build_gemm_relu_gemm_onnx(onnx_path, K=32, H=64, M=16)

    build_f16 = tmp_path / "build_f16_b8"
    emit_cnn(parse(onnx_path), build_f16, (32,), onnx_input_name="x",
             dtype="fp16", gemm_batch=8)

    rng = np.random.RandomState(7)
    x = rng.randn(32).astype(np.float32)
    np.save(build_f16 / "x.npy", x)
    res = subprocess.run(
        [sys.executable, str(build_f16 / "run.py"),
         "--input",  str(build_f16 / "x.npy"),
         "--output", str(build_f16 / "y.npy"),
         "--host-only"],
        cwd=build_f16, capture_output=True, text=True,
    )
    assert res.returncode == 0, f"run.py failed: {res.stderr}\n{res.stdout[-400:]}"
    # Just verify y exists + has the expected shape; argmax-match against
    # the reference fp32 build is covered by test_dtype_fp16_wiring.py.
    y = np.load(build_f16 / "y.npy")
    assert y.shape == (16,), f"unexpected y shape {y.shape}"
