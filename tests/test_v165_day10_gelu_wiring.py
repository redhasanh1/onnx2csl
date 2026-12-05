"""v1.65 Day 10 follow-up: --gelu-on-pe wiring through emit_cnn.

Mirrors the v1.52 erf-on-pe wiring tests.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnx2csl.cnn_emitter as ce
from onnx import helper, numpy_helper, TensorProto
from onnx2csl.cnn_emitter import (
    _emit_gelu_kernel, _gelu_coeff_bits, emit_cnn,
)
from onnx2csl.parser import GeluLayer, ParsedModel

REPO = Path(__file__).resolve().parent.parent


# ---------- helper functions ----------

def test_gelu_coeff_bits_returns_8_keys():
    bits = _gelu_coeff_bits()
    assert set(bits.keys()) == {f"q{i}" for i in range(8)}
    # All u32 values
    for v in bits.values():
        assert isinstance(v, int) and 0 <= v < 2**32


def test_emit_gelu_kernel_creates_files(tmp_path):
    _emit_gelu_kernel(tmp_path, N=1, D=64, dtype="fp16")
    for f in ("layout.csl", "pe_program.csl", "meta.json",
              "commands.sh", "run_layer.py"):
        assert (tmp_path / f).exists(), f"missing {f}"


def test_emit_gelu_meta_carries_coefficients(tmp_path):
    _emit_gelu_kernel(tmp_path, N=1, D=64, dtype="fp16")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["op"] == "Gelu"
    assert meta["kernel_N"] == 1
    assert meta["D"] == 64
    assert meta["dtype"] == "fp16"
    assert set(meta["coefficient_bits_u32"].keys()) == {f"q{i}" for i in range(8)}


def test_emit_gelu_commands_sh_passes_all_coefficients(tmp_path):
    _emit_gelu_kernel(tmp_path, N=1, D=64, dtype="fp16")
    cmd = (tmp_path / "commands.sh").read_text()
    bits = _gelu_coeff_bits()
    for k, v in bits.items():
        assert f"{k}_bits:{v}" in cmd, f"commands.sh missing {k}_bits:{v}"


def test_emit_gelu_rejects_fp32(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="fp16-only"):
        _emit_gelu_kernel(tmp_path, N=1, D=64, dtype="fp32")


def test_emit_gelu_rejects_odd_D(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="D % 2 == 0"):
        _emit_gelu_kernel(tmp_path, N=1, D=63, dtype="fp16")


# ---------- emit_cnn plumbing ----------

def _gelu_only_model() -> ParsedModel:
    return ParsedModel(
        layers=[GeluLayer(name="g", inputs=["x"], output="y", approximate="none")],
        input_dim=64, output_dim=64,
    )


def test_emit_cnn_gelu_on_pe_creates_shared_kernel_dir(tmp_path):
    """When --gelu-on-pe + --gelu-shape are set, a single shared
    kernel dir is emitted, regardless of how many GELU steps appear
    in the model."""
    build = tmp_path / "build"
    emit_cnn(_gelu_only_model(), build, input_shape=(1, 64),
             dtype="fp16",
             gelu_on_pe=True, gelu_shape=(1, 64))
    shared = build / "_gelu_n1d64"
    assert shared.exists(), f"missing shared kernel dir at {build}"
    meta = json.loads((shared / "meta.json").read_text())
    assert meta["op"] == "Gelu"
    assert meta["kernel_N"] == 1
    assert meta["D"] == 64


def test_emit_cnn_gelu_step_carries_on_pe_when_flag_set(tmp_path):
    """Manifest step for the GELU layer should include on_pe=True
    and layer_dir pointing to the shared kernel dir."""
    build = tmp_path / "build"
    emit_cnn(_gelu_only_model(), build, input_shape=(1, 64),
             dtype="fp16",
             gelu_on_pe=True, gelu_shape=(1, 64))
    manifest = json.loads((build / "manifest.json").read_text())
    gelu_step = next(s for s in manifest["steps"] if s.get("op") == "Gelu")
    assert gelu_step.get("on_pe") is True
    assert gelu_step.get("layer_dir") == "_gelu_n1d64"
    assert gelu_step.get("kernel_N") == 1
    assert gelu_step.get("D") == 64
    assert gelu_step.get("dtype") == "fp16"


def test_emit_cnn_gelu_default_off(tmp_path):
    """Without --gelu-on-pe the manifest step has no on_pe field —
    runtime falls through to host numpy gelu()."""
    build = tmp_path / "build"
    emit_cnn(_gelu_only_model(), build, input_shape=(1, 64),
             dtype="fp16")
    manifest = json.loads((build / "manifest.json").read_text())
    gelu_step = next(s for s in manifest["steps"] if s.get("op") == "Gelu")
    assert "on_pe" not in gelu_step or gelu_step["on_pe"] is False


# ---------- driver pool dispatch ----------

def _driver_src() -> str:
    return ce._KERNEL_SESSION_DRIVER


def test_pool_load_layer_dispatches_gelu_to_unary():
    """op == 'Gelu' must route to _load_unary with kind='gelu_fp16'."""
    src = _driver_src()
    chunk = src[src.index("def _load_layer"):]
    chunk = chunk[: chunk.index("def _run_layer")]
    assert 'if op == "Gelu":' in chunk
    assert '_load_unary(layer_dir, "gelu_fp16")' in chunk


def test_pool_run_layer_handles_gelu_fp16_kind():
    """kk == 'gelu_fp16' must route through _run_unary_fp16."""
    src = _driver_src()
    chunk = src[src.index("def _run_layer"):]
    chunk = chunk[: chunk.index("def shutdown")]
    assert '"gelu_fp16"' in chunk
    assert "_run_unary_fp16" in chunk


# ---------- orchestrator dispatch ----------

def test_orchestrator_handles_on_pe_gelu():
    """run.py template must route op=='Gelu' with on_pe=True through
    call_kernel_session (instead of host numpy gelu)."""
    src = (REPO / "onnx2csl" / "cnn_emitter.py").read_text()
    chunk_start = src.index('elif op == "Gelu":')
    chunk = src[chunk_start: chunk_start + 4000]
    assert "on_pe_gelu" in chunk
    assert "call_kernel_session" in chunk
    # Host fallback still present when on_pe=False or shape mismatch.
    assert "gelu(x, approximate=" in chunk


# ---------- CLI flag ----------

def _cli_src() -> str:
    return (REPO / "onnx2csl" / "__main__.py").read_text()


def test_cli_has_gelu_flags():
    src = _cli_src()
    assert '"--gelu-on-pe"' in src
    assert '"--gelu-shape"' in src


def test_cli_requires_fp16_for_gelu():
    src = _cli_src()
    assert "--gelu-on-pe requires --dtype fp16" in src


def test_cli_requires_even_D():
    src = _cli_src()
    assert "D must be even for u32-paired f16 transfer" in src


def test_cli_passes_gelu_shape_to_emit_cnn():
    src = _cli_src()
    assert "gelu_on_pe=args.gelu_on_pe" in src
    assert "gelu_shape=gelu_shape" in src


# ---------- end-to-end through the CLI ----------

def test_cli_end_to_end_gelu_on_pe(tmp_path):
    """Build a tiny Gemm->GELU ONNX, run it through `python -m onnx2csl
    --gelu-on-pe`, verify the shared kernel dir + meta + manifest.

    Parser rejects ONNXes with no Gemm/MatMul/Conv, so include a trivial
    identity Gemm (W=I, b=0) ahead of the GELU."""
    onnx_path = tmp_path / "tiny_gelu.onnx"
    rng = np.random.default_rng(0)
    W = np.eye(64, dtype=np.float32)
    B = np.zeros(64, dtype=np.float32)
    init_W = numpy_helper.from_array(W, name="W")
    init_B = numpy_helper.from_array(B, name="B")
    nodes = [
        helper.make_node("Gemm", inputs=["x", "W", "B"], outputs=["g"],
                          name="gemm_0", alpha=1.0, beta=1.0,
                          transA=0, transB=1),
        helper.make_node("Gelu", inputs=["g"], outputs=["y"], name="gelu_0",
                          approximate="none"),
    ]
    g = helper.make_graph(
        nodes, "tiny_gelu",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64])],
        initializer=[init_W, init_B],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 20)])
    onnx.save(model, str(onnx_path))

    build = tmp_path / "build"
    r = subprocess.run(
        [sys.executable, "-m", "onnx2csl", str(onnx_path),
         "--cnn", "--dtype", "fp16",
         "--gelu-on-pe", "--gelu-shape", "1,64",
         "--output", str(build)],
        capture_output=True, text=True, cwd=str(REPO),
    )
    assert r.returncode == 0, f"emit failed: {r.stderr}"

    # Shared kernel dir
    assert (build / "_gelu_n1d64").is_dir()
    # Manifest step has on_pe=True
    manifest = json.loads((build / "manifest.json").read_text())
    gelu_step = next(s for s in manifest["steps"] if s.get("op") == "Gelu")
    assert gelu_step.get("on_pe") is True
    assert gelu_step.get("layer_dir") == "_gelu_n1d64"
