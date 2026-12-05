"""v1.33 wiring test: --erf-on-pe produces a manifest with on_pe Erf
steps + a shared `_erf_n{N}d{D}` kernel dir. The actual cs_python
launch path is covered by the v1.32 kernel measurement
(`benchmarks/erf_kernel_d768_n16_v32.json`); this test exercises the
emitter+manifest plumbing.

We also verify that --host-only end-to-end (which forks the
generated run.py) still produces scipy-equivalent output, so the
host-fallback branch on the on_pe Erf step is correct.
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


def _build_gemm_erf_onnx(path: Path, N: int = 16, D: int = 768) -> None:
    """Tiny model: Gemm(x, W, b) -> Erf -> y. The Gemm is required by
    the parser (which insists on at least one compute op), but it's a
    trivial identity: W=I, b=0, so y == erf(x)."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [N, D])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [N, D])
    W = np.eye(D, dtype=np.float32)
    b = np.zeros((D,), dtype=np.float32)
    W_init = helper.make_tensor("W", TensorProto.FLOAT, list(W.shape), W.flatten().tolist())
    b_init = helper.make_tensor("b", TensorProto.FLOAT, list(b.shape), b.flatten().tolist())
    gemm = helper.make_node("Gemm", inputs=["x", "W", "b"], outputs=["h"],
                            name="gemm0", alpha=1.0, beta=1.0,
                            transA=0, transB=0)
    erf = helper.make_node("Erf", inputs=["h"], outputs=["y"], name="erf0")
    g = helper.make_graph([gemm, erf], "gemm_erf", [x], [y],
                          initializer=[W_init, b_init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_emit_erf_on_pe_writes_kernel_dir(tmp_path):
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_gemm_erf.onnx"
    build = tmp_path / "build"
    _build_gemm_erf_onnx(onnx_path, N=16, D=768)

    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    in_shape = tuple(d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim)
    in_name = onnx_model.graph.input[0].name

    emit_cnn(model, build, in_shape, onnx_input_name=in_name,
             erf_on_pe=True, erf_shape=(16, 768))

    kernel_dir = build / "_erf_n16d768"
    assert kernel_dir.is_dir(), f"missing {kernel_dir}"
    for f in ("layout.csl", "pe_program.csl", "meta.json", "commands.sh", "run_layer.py"):
        assert (kernel_dir / f).exists(), f"missing kernel file {f}"

    manifest = json.loads((build / "manifest.json").read_text())
    erf_steps = [s for s in manifest["steps"] if s.get("op") == "Erf"]
    assert len(erf_steps) == 1
    s = erf_steps[0]
    assert s["on_pe"] is True
    assert s["layer_dir"] == "_erf_n16d768"
    assert s["kernel_N"] == 16 and s["kernel_D"] == 768

    cmds = (kernel_dir / "commands.sh").read_text()
    for c in ("c1_bits:", "c3_bits:", "c5_bits:", "c7_bits:", "c9_bits:", "c11_bits:"):
        assert c in cmds, f"commands.sh missing {c}"
    assert "N:16,D:768" in cmds

    meta = json.loads((kernel_dir / "meta.json").read_text())
    assert meta["kernel_N"] == 16 and meta["D"] == 768
    assert set(meta["coefficient_bits_u32"].keys()) == {"c1", "c3", "c5", "c7", "c9", "c11"}


def test_host_only_run_falls_back_to_scipy(tmp_path):
    """When the generated run.py is invoked with --host-only, the
    on_pe guard at runtime (`on_pe_erf and not host_only`) collapses
    to scipy. This test runs the actual generated orchestrator and
    checks the output matches scipy.special.erf to fp32 noise."""
    from onnx2csl.parser import parse
    from onnx2csl.cnn_emitter import emit_cnn

    onnx_path = tmp_path / "tiny_gemm_erf.onnx"
    build = tmp_path / "build"
    _build_gemm_erf_onnx(onnx_path, N=16, D=768)
    model = parse(onnx_path)
    onnx_model = onnx.load(str(onnx_path))
    in_shape = tuple(d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim)
    in_name = onnx_model.graph.input[0].name
    emit_cnn(model, build, in_shape, onnx_input_name=in_name,
             erf_on_pe=True, erf_shape=(16, 768))

    rng = np.random.RandomState(7)
    X = rng.uniform(-3.0, 3.0, size=(16, 768)).astype(np.float32)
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
    from scipy.special import erf as scipy_erf
    np.testing.assert_allclose(Y, scipy_erf(X).astype(np.float32), rtol=0, atol=2e-7)
