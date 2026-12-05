"""v1.60 Day 5: SUMMA emitter wiring tests.

Verifies that --summa-on-pe + --summa-shape produce a build directory
with the SUMMA kernel files staged in a shared `_summa_p*_mt*_kt*_nt*`
dir, MatMul manifest steps gain a `summa: true` flag + grid params,
and the orchestrator's MatMul branch routes through call_cs_python_matmul
on the SUMMA kernel dir when shapes match.

These tests check structure and dispatch decisions, not simfab cycles.
v1.60 Days 3-4 already covered the simfab measurement at P=4 and P=8.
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


def _build_attn_matmul_onnx(path: Path, M: int, K: int, N: int) -> None:
    """Tiny 2-input MatMul model: a[M,K] @ b[K,N] = y[M,N]. The two
    inputs route through trivial Gemms first to keep them as runtime
    activations (initializer-B MatMuls get folded into Gemms by the
    parser; we want to exercise the dynamic 2-activation path SUMMA
    targets)."""
    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [M, K])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [K, N])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [M, N])
    Wa = np.eye(K, dtype=np.float32)
    Wb = np.eye(N, dtype=np.float32)
    inits = [
        helper.make_tensor("Wa", TensorProto.FLOAT, [K, K], Wa.flatten().tolist()),
        helper.make_tensor("ba", TensorProto.FLOAT, [K], np.zeros(K, dtype=np.float32).flatten().tolist()),
        helper.make_tensor("Wb", TensorProto.FLOAT, [N, N], Wb.flatten().tolist()),
        helper.make_tensor("bb", TensorProto.FLOAT, [N], np.zeros(N, dtype=np.float32).flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["a", "Wa", "ba"], ["ha"], name="ga",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("Gemm", ["b", "Wb", "bb"], ["hb"], name="gb",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("MatMul", ["ha", "hb"], ["y"], name="mm"),
    ]
    g = helper.make_graph(nodes, "summa_test", [a, b], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_emit_summa_writes_kernel_dir(tmp_path):
    """Build with --summa-on-pe + --summa-shape produces the shared
    SUMMA kernel dir + manifest references it."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "summa.onnx"
    build = tmp_path / "build_fp16"
    _build_attn_matmul_onnx(onnx_path, M=256, K=256, N=256)
    model = parse(onnx_path)
    emit_cnn(model, build, (256, 256),
             onnx_input_name="a", onnx_input_names=["a", "b"],
             summa_on_pe=True, summa_shape=(4, 64, 64, 64),
             dtype="fp16")

    kdir = build / "_summa_p4_mt64_kt64_nt64"
    assert kdir.is_dir(), f"missing {kdir}"
    for f in ("layout.csl", "pe_program.csl", "meta.json", "commands.sh", "run_layer.py"):
        assert (kdir / f).exists(), f"missing kernel file {f}"

    pe = (kdir / "pe_program.csl").read_text()
    assert "summa_gemm_f16" in pe.lower()
    assert "@fmach" in pe and "mpi_x.broadcast" in pe

    layout = (kdir / "layout.csl").read_text()
    assert "@set_rectangle(P, P)" in layout
    assert "[*]f16" in layout

    meta = json.loads((kdir / "meta.json").read_text())
    assert meta["op"] == "SummaGemm"
    assert meta["P"] == 4 and meta["Mt"] == 64 and meta["Kt"] == 64 and meta["Nt"] == 64
    assert meta["dtype"] == "fp16"
    assert meta["M"] == 256 and meta["K"] == 256 and meta["N"] == 256

    cmds = (kdir / "commands.sh").read_text()
    assert "--params=P:4,Mt:64,Kt:64,Nt:64" in cmds
    # Fabric: P+7=11 wide, P+2=6 high
    assert "--fabric-dims=11,6" in cmds


def test_summa_manifest_step_carries_grid_params(tmp_path):
    """MatMul manifest step gets summa=True + the P/Mt/Kt/Nt grid + the
    expected_M/K/N triple the orchestrator uses for runtime shape check."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "summa.onnx"
    build = tmp_path / "build_fp16"
    _build_attn_matmul_onnx(onnx_path, M=256, K=256, N=256)
    model = parse(onnx_path)
    emit_cnn(model, build, (256, 256),
             onnx_input_name="a", onnx_input_names=["a", "b"],
             summa_on_pe=True, summa_shape=(4, 64, 64, 64),
             dtype="fp16")

    manifest = json.loads((build / "manifest.json").read_text())
    mm_steps = [s for s in manifest["steps"] if s.get("op") == "MatMul"]
    assert len(mm_steps) == 1
    s = mm_steps[0]
    assert s["summa"] is True
    assert s["on_pe"] is True
    assert s["dtype"] == "fp16"
    assert s["P"] == 4 and s["Mt"] == 64 and s["Kt"] == 64 and s["Nt"] == 64
    assert s["expected_M"] == 256
    assert s["expected_K"] == 256
    assert s["expected_N"] == 256
    assert s["layer_dir"] == "_summa_p4_mt64_kt64_nt64"


def test_summa_rejects_overshape_storage(tmp_path):
    """Storage check: P=4 Mt=Kt=Nt=128 fp16 = 80 KB/PE > 48 KB cap. Must
    raise with the same actionable message as fused-attention emitter."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "summa.onnx"
    _build_attn_matmul_onnx(onnx_path, M=512, K=512, N=512)
    model = parse(onnx_path)
    build = tmp_path / "build_fail"
    try:
        emit_cnn(model, build, (512, 512),
                 onnx_input_name="a", onnx_input_names=["a", "b"],
                 summa_on_pe=True, summa_shape=(4, 128, 128, 128),
                 dtype="fp16")
        assert False, "expected ValueError for storage overflow"
    except ValueError as e:
        assert "48 KB" in str(e) or "SRAM" in str(e)


def test_summa_rejects_odd_per_pe_count(tmp_path):
    """f16 SUMMA requires Mt*Kt, Kt*Nt, Mt*Nt all even (u32-paired
    transfer). Mt=63 -> Mt*Kt=63*64=4032 (even), but Mt*Nt=63*64=4032
    (even). Try Mt=Kt=Nt=63 -> 63*63=3969 odd."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "summa.onnx"
    M = K = N = 63 * 4  # 252
    _build_attn_matmul_onnx(onnx_path, M=M, K=K, N=N)
    model = parse(onnx_path)
    build = tmp_path / "build_fail"
    try:
        emit_cnn(model, build, (M, K),
                 onnx_input_name="a", onnx_input_names=["a", "b"],
                 summa_on_pe=True, summa_shape=(4, 63, 63, 63),
                 dtype="fp16")
        assert False, "expected ValueError for odd per-PE counts under fp16"
    except ValueError as e:
        assert "even" in str(e).lower() or "u32-paired" in str(e)


def test_summa_takes_priority_over_matmul_on_pe(tmp_path):
    """When both --summa-on-pe and --matmul-on-pe are set, SUMMA wins
    (linear-vs-cubic scaling story; row-shard is the legacy path)."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "summa.onnx"
    _build_attn_matmul_onnx(onnx_path, M=256, K=256, N=256)
    model = parse(onnx_path)
    build = tmp_path / "build_both"
    emit_cnn(model, build, (256, 256),
             onnx_input_name="a", onnx_input_names=["a", "b"],
             summa_on_pe=True, summa_shape=(4, 64, 64, 64),
             # Pick a matmul-on-pe shape that fits SRAM (K=64 M=128 is
             # the classic small size); we're testing the SUMMA-wins
             # priority logic, not the matmul storage check.
             matmul_on_pe=True, matmul_shape=(8, 64, 128),
             dtype="fp16")

    manifest = json.loads((build / "manifest.json").read_text())
    mm = next(s for s in manifest["steps"] if s.get("op") == "MatMul")
    # SUMMA wins; row-shard kernel_N/K/M are NOT set.
    assert mm["summa"] is True
    assert "kernel_N" not in mm  # row-shard fields excluded
    assert mm["layer_dir"] == "_summa_p4_mt64_kt64_nt64"


def test_summa_without_shape_falls_through(tmp_path):
    """No --summa-shape -> no SUMMA dispatch even if --summa-on-pe is
    set. Silently fall through to existing behavior. (CLI rejects this
    in __main__.py, but the library API should be permissive.)"""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "summa.onnx"
    _build_attn_matmul_onnx(onnx_path, M=256, K=256, N=256)
    model = parse(onnx_path)
    build = tmp_path / "build_no_shape"
    emit_cnn(model, build, (256, 256),
             onnx_input_name="a", onnx_input_names=["a", "b"],
             summa_on_pe=True, summa_shape=None,
             dtype="fp16")

    # No SUMMA kernel dir.
    assert not list(build.glob("_summa_*"))
    manifest = json.loads((build / "manifest.json").read_text())
    mm = next(s for s in manifest["steps"] if s.get("op") == "MatMul")
    assert "summa" not in mm
