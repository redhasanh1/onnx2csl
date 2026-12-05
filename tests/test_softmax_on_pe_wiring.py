"""v1.35 wiring test: --softmax-on-pe produces a manifest with on_pe
Softmax steps + a shared `_softmax_n{N}d{D}` kernel dir. The actual
cs_python launch path is covered by the v1.34 kernel measurement
(`benchmarks/softmax_v34_n*_d*.json`); this test exercises the
emitter+manifest plumbing.

We also verify that --host-only end-to-end still produces
scipy-equivalent output, so the host-fallback branch on the on_pe
Softmax step is correct.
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


def _build_gemm_softmax_onnx(path: Path, N: int = 8, D: int = 128) -> None:
    """Tiny model: Gemm(x, W=I, b=0) -> Softmax -> y."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [N, D])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [N, D])
    W = np.eye(D, dtype=np.float32)
    b = np.zeros((D,), dtype=np.float32)
    W_init = helper.make_tensor("W", TensorProto.FLOAT, list(W.shape), W.flatten().tolist())
    b_init = helper.make_tensor("b", TensorProto.FLOAT, list(b.shape), b.flatten().tolist())
    gemm = helper.make_node("Gemm", inputs=["x", "W", "b"], outputs=["h"],
                            name="gemm0", alpha=1.0, beta=1.0,
                            transA=0, transB=0)
    sm = helper.make_node("Softmax", inputs=["h"], outputs=["y"],
                          name="sm0", axis=-1)
    g = helper.make_graph([gemm, sm], "gemm_softmax", [x], [y],
                          initializer=[W_init, b_init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_emit_softmax_on_pe_writes_kernel_dir(tmp_path):
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_gemm_softmax.onnx"
    build = tmp_path / "build"
    _build_gemm_softmax_onnx(onnx_path, N=8, D=128)

    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    in_shape = tuple(d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim)
    in_name = onnx_model.graph.input[0].name

    emit_cnn(model, build, in_shape, onnx_input_name=in_name,
             softmax_on_pe=True, softmax_shape=(8, 128))

    kernel_dir = build / "_softmax_n8d128"
    assert kernel_dir.is_dir(), f"missing {kernel_dir}"
    for f in ("layout.csl", "pe_program.csl", "meta.json", "commands.sh", "run_layer.py"):
        assert (kernel_dir / f).exists(), f"missing kernel file {f}"

    manifest = json.loads((build / "manifest.json").read_text())
    sm_steps = [s for s in manifest["steps"] if s.get("op") == "Softmax"]
    assert len(sm_steps) == 1
    s = sm_steps[0]
    assert s["on_pe"] is True
    assert s["layer_dir"] == "_softmax_n8d128"
    assert s["kernel_N"] == 8 and s["kernel_D"] == 128

    cmds = (kernel_dir / "commands.sh").read_text()
    for c in ("a0_bits:", "a1_bits:", "a5_bits:", "a9_bits:", "negK_bits:"):
        assert c in cmds, f"commands.sh missing {c}"
    assert "N:8,D:128" in cmds

    meta = json.loads((kernel_dir / "meta.json").read_text())
    assert meta["kernel_N"] == 8 and meta["D"] == 128
    expected_keys = {"a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "negK"}
    assert set(meta["coefficient_bits_u32"].keys()) == expected_keys


def test_softmax_on_pe_rejects_overshape_d(tmp_path):
    """D > 768 must raise — kernel won't fit on a single PE."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn
    onnx_path = tmp_path / "huge.onnx"
    build = tmp_path / "build"
    _build_gemm_softmax_onnx(onnx_path, N=4, D=1024)
    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    in_shape = tuple(d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim)
    in_name = onnx_model.graph.input[0].name
    try:
        emit_cnn(model, build, in_shape, onnx_input_name=in_name,
                 softmax_on_pe=True, softmax_shape=(4, 1024))
        assert False, "expected ValueError for D=1024"
    except ValueError as e:
        assert "48KB" in str(e) or "768" in str(e)


def test_host_only_run_falls_back_to_scipy(tmp_path):
    """When generated run.py is invoked --host-only, the on_pe guard
    collapses to scipy; output should match scipy.special.softmax."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_gemm_softmax.onnx"
    build = tmp_path / "build"
    _build_gemm_softmax_onnx(onnx_path, N=8, D=128)
    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    in_shape = tuple(d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim)
    in_name = onnx_model.graph.input[0].name
    emit_cnn(model, build, in_shape, onnx_input_name=in_name,
             softmax_on_pe=True, softmax_shape=(8, 128))

    rng = np.random.RandomState(11)
    X = rng.uniform(-3.0, 3.0, size=(8, 128)).astype(np.float32)
    np.save(build / "_x.npy", X)

    res = subprocess.run(
        [sys.executable, str(build / "run.py"),
         "--input", str(build / "_x.npy"),
         "--output", str(build / "_y.npy"),
         "--host-only"],
        cwd=build, capture_output=True, text=True,
    )
    assert res.returncode == 0, f"run.py failed: {res.stderr}\nstdout: {res.stdout}"
    Y = np.load(build / "_y.npy")
    from scipy.special import softmax as scipy_softmax
    np.testing.assert_allclose(Y, scipy_softmax(X, axis=-1).astype(np.float32),
                               rtol=0, atol=1e-6)
    # Row sums == 1
    np.testing.assert_allclose(Y.sum(axis=-1), 1.0, rtol=0, atol=1e-5)
