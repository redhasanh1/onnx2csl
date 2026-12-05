"""v1.40 wiring test: --matmul-on-pe produces a manifest with on_pe
MatMul steps + a shared `_matmul_n{N}k{K}m{M}` kernel dir. The
actual cs_python launch path is covered by the v1.39 standalone
kernel measurement; this test exercises the emitter + manifest
plumbing + host fallback.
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


def _build_gemm_matmul_onnx(path: Path, N: int = 8, K: int = 64, M: int = 128) -> None:
    """Tiny model with a TRUE 2-activation MatMul: two inputs go through
    separate Gemms then meet at MatMul. Initializer-B MatMuls get
    folded into Gemms by the parser, so we route B through a Gemm
    to keep it as a runtime activation.

       a:[N, K] → Gemm0(W=I) → h_a:[N, K]
       b:[K, M] → Gemm1(W=I) → h_b:[K, M]
       MatMul(h_a, h_b) → y:[N, M]
    """
    a  = helper.make_tensor_value_info("a", TensorProto.FLOAT, [N, K])
    b  = helper.make_tensor_value_info("b", TensorProto.FLOAT, [K, M])
    y  = helper.make_tensor_value_info("y", TensorProto.FLOAT, [N, M])
    Wa = np.eye(K, dtype=np.float32)
    bias_a = np.zeros(K, dtype=np.float32)
    Wb = np.eye(M, dtype=np.float32)
    bias_b = np.zeros(M, dtype=np.float32)
    inits = [
        helper.make_tensor("Wa", TensorProto.FLOAT, [K, K], Wa.flatten().tolist()),
        helper.make_tensor("bias_a", TensorProto.FLOAT, [K], bias_a.flatten().tolist()),
        helper.make_tensor("Wb", TensorProto.FLOAT, [M, M], Wb.flatten().tolist()),
        helper.make_tensor("bias_b", TensorProto.FLOAT, [M], bias_b.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Gemm", ["a", "Wa", "bias_a"], ["h_a"], name="g_a",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("Gemm", ["b", "Wb", "bias_b"], ["h_b"], name="g_b",
                         alpha=1.0, beta=1.0, transA=0, transB=0),
        helper.make_node("MatMul", ["h_a", "h_b"], ["y"], name="mm0"),
    ]
    g = helper.make_graph(nodes, "gemm_mm", [a, b], [y], initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_emit_matmul_on_pe_writes_kernel_dir(tmp_path):
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_gemm_mm.onnx"
    build = tmp_path / "build"
    _build_gemm_matmul_onnx(onnx_path, N=8, K=64, M=128)

    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    in_shape = tuple(d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim)
    in_name = onnx_model.graph.input[0].name

    emit_cnn(model, build, in_shape, onnx_input_name=in_name,
             matmul_on_pe=True, matmul_shape=(8, 64, 128))

    kernel_dir = build / "_matmul_n8k64m128"
    assert kernel_dir.is_dir(), f"missing {kernel_dir}"
    for f in ("layout.csl", "pe_program.csl", "meta.json", "commands.sh", "run_layer.py"):
        assert (kernel_dir / f).exists(), f"missing kernel file {f}"

    manifest = json.loads((build / "manifest.json").read_text())
    mm_steps = [s for s in manifest["steps"] if s.get("op") == "MatMul"]
    assert len(mm_steps) == 1
    s = mm_steps[0]
    assert s["on_pe"] is True
    assert s["layer_dir"] == "_matmul_n8k64m128"
    assert s["kernel_N"] == 8 and s["K"] == 64 and s["M"] == 128

    cmds = (kernel_dir / "commands.sh").read_text()
    assert "N:8,K:64,M:128" in cmds

    meta = json.loads((kernel_dir / "meta.json").read_text())
    assert meta["op"] == "MatMul"
    assert meta["kernel_N"] == 8 and meta["K"] == 64 and meta["M"] == 128


def test_matmul_on_pe_rejects_overshape_storage(tmp_path):
    """K=M=128 → 65 KB > 48 KB SRAM, must raise."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn
    onnx_path = tmp_path / "huge.onnx"
    build = tmp_path / "build"
    _build_gemm_matmul_onnx(onnx_path, N=8, K=128, M=128)
    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    in_shape = tuple(d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim)
    in_name = onnx_model.graph.input[0].name
    try:
        emit_cnn(model, build, in_shape, onnx_input_name=in_name,
                 matmul_on_pe=True, matmul_shape=(8, 128, 128))
        assert False, "expected ValueError for over-budget storage"
    except ValueError as e:
        assert "48 KB" in str(e) or "SRAM" in str(e)


def test_host_only_run_falls_back_to_numpy(tmp_path):
    """--host-only invocation of the generated run.py: the on_pe
    MatMul guard collapses to numpy.matmul. Output should match
    direct numpy A @ B since both Gemms are identity (W=I, bias=0).
    """
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_gemm_mm.onnx"
    build = tmp_path / "build"
    _build_gemm_matmul_onnx(onnx_path, N=8, K=64, M=128)
    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    # Multi-input model: build a single .npz with both inputs.
    rng = np.random.RandomState(7)
    A = rng.randn(8, 64).astype(np.float32)
    B = rng.randn(64, 128).astype(np.float32)
    np.savez(build.parent / "_inputs.npz", a=A, b=B)
    in_name = onnx_model.graph.input[0].name
    emit_cnn(model, build, (8, 64), onnx_input_name=in_name,
             onnx_input_names=["a", "b"],
             matmul_on_pe=True, matmul_shape=(8, 64, 128))
    # Move npz into build so run.py can find it
    import shutil as _sh
    _sh.move(str(build.parent / "_inputs.npz"), str(build / "_inputs.npz"))

    res = subprocess.run(
        [sys.executable, str(build / "run.py"),
         "--input", str(build / "_inputs.npz"),
         "--output", str(build / "_y.npy"),
         "--host-only"],
        cwd=build, capture_output=True, text=True,
    )
    assert res.returncode == 0, f"run.py failed: {res.stderr}\nstdout: {res.stdout[-500:]}"
    Y = np.load(build / "_y.npy")
    expected = (A @ B).astype(np.float32)
    np.testing.assert_allclose(Y, expected, rtol=0, atol=1e-4)
