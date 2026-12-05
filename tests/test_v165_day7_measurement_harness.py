"""v1.65 Day 7 (Hasan's "Day 2"): measurement harness for fused MLP
vs decomposed Gemm-ReLU-Gemm.

Validates:
  - Tiny FFN ONNX model can be built programmatically
  - Same model emits to a 2-Gemm build dir (legacy) AND a 1-FusedMlp
    build dir (fused) depending on the --fused-mlp-on-pe flag
  - Host-only runs produce equivalent output through both paths
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx

REPO = Path(__file__).resolve().parent.parent
EXP  = REPO / "experiments" / "fused_mlp_measurement"


def test_tiny_ffn_onnx_builder_exists():
    """The harness must exist as a runnable script."""
    assert (EXP / "build_tiny_ffn_onnx.py").exists()


def test_tiny_ffn_onnx_is_valid(tmp_path):
    """Builder runs without error and produces a passing checker."""
    out = tmp_path / "tiny_ffn.onnx"
    result = subprocess.run(
        [sys.executable, str(EXP / "build_tiny_ffn_onnx.py"),
         "--out", str(out), "--H", "16", "--I", "64"],
        capture_output=True, text=True, check=True,
    )
    assert out.exists()
    model = onnx.load(str(out))
    onnx.checker.check_model(model)


def test_tiny_ffn_has_gemm_relu_gemm_topology(tmp_path):
    """The whole point: model must have the exact Gemm-Relu-Gemm
    subgraph that the parser detector folds. Otherwise no FusedMlp
    layer gets created."""
    out = tmp_path / "tiny_ffn.onnx"
    subprocess.run(
        [sys.executable, str(EXP / "build_tiny_ffn_onnx.py"),
         "--out", str(out)],
        check=True, capture_output=True,
    )
    model = onnx.load(str(out))
    op_types = [n.op_type for n in model.graph.node]
    assert op_types == ["Gemm", "Relu", "Gemm"]


def test_emit_without_fused_mlp_flag_keeps_two_gemms(tmp_path):
    """The flag is opt-in. Without --fused-mlp-on-pe the parser does
    NOT fold; the build has 2 separate gemm dirs."""
    onnx_path = tmp_path / "tiny_ffn.onnx"
    subprocess.run(
        [sys.executable, str(EXP / "build_tiny_ffn_onnx.py"),
         "--out", str(onnx_path)],
        check=True, capture_output=True,
    )
    build = tmp_path / "build_legacy"
    subprocess.run(
        [sys.executable, "-m", "onnx2csl", str(onnx_path),
         "--cnn", "--dtype", "fp16", "--output", str(build)],
        check=True, capture_output=True, cwd=str(REPO),
    )
    assert (build / "gemm_0").is_dir()
    assert (build / "gemm_1").is_dir()
    assert not (build / "fused_mlp_0").exists()


def test_emit_with_fused_mlp_flag_folds_into_one(tmp_path):
    """With --fused-mlp-on-pe the parser folds Gemm-ReLU-Gemm into one
    FusedMlpLayer; build has ONE fused_mlp_0 dir and ZERO gemm dirs."""
    onnx_path = tmp_path / "tiny_ffn.onnx"
    subprocess.run(
        [sys.executable, str(EXP / "build_tiny_ffn_onnx.py"),
         "--out", str(onnx_path)],
        check=True, capture_output=True,
    )
    build = tmp_path / "build_fused"
    subprocess.run(
        [sys.executable, "-m", "onnx2csl", str(onnx_path),
         "--cnn", "--dtype", "fp16", "--fused-mlp-on-pe",
         "--output", str(build)],
        check=True, capture_output=True, cwd=str(REPO),
    )
    assert (build / "fused_mlp_0").is_dir()
    assert not (build / "gemm_0").exists()
    # Fused dir has weights.npz with all 4 (W1, b1, W2, b2)
    weights = np.load(build / "fused_mlp_0" / "weights.npz")
    assert set(weights.files) == {"W1", "b1", "W2", "b2"}


def test_fused_meta_carries_correct_dims(tmp_path):
    """meta.json should reflect H=16 I=64 from the ONNX shapes."""
    onnx_path = tmp_path / "tiny_ffn.onnx"
    subprocess.run(
        [sys.executable, str(EXP / "build_tiny_ffn_onnx.py"),
         "--out", str(onnx_path), "--H", "16", "--I", "64"],
        check=True, capture_output=True,
    )
    build = tmp_path / "build_fused"
    subprocess.run(
        [sys.executable, "-m", "onnx2csl", str(onnx_path),
         "--cnn", "--dtype", "fp16", "--fused-mlp-on-pe",
         "--output", str(build)],
        check=True, capture_output=True, cwd=str(REPO),
    )
    meta = json.loads((build / "fused_mlp_0" / "meta.json").read_text())
    assert meta["in_dim"]    == 16
    assert meta["inter_dim"] == 64
    assert meta["out_dim"]   == 16
    assert meta["kernel_kind"] == "fused_mlp"


def test_legacy_vs_fused_host_only_numerically_close(tmp_path):
    """Same ONNX, both build paths. Run with --host-only on both.
    Outputs must agree to within fp16 precision noise (1e-3 is
    generous; observed 2.65e-4)."""
    onnx_path = tmp_path / "tiny_ffn.onnx"
    subprocess.run(
        [sys.executable, str(EXP / "build_tiny_ffn_onnx.py"),
         "--out", str(onnx_path)],
        check=True, capture_output=True,
    )

    np.random.seed(0)
    x = np.random.randn(1, 16).astype(np.float32)
    x_path = tmp_path / "x.npy"
    np.save(x_path, x)

    builds = {}
    for tag, extra in (("legacy", []), ("fused", ["--fused-mlp-on-pe"])):
        b = tmp_path / f"build_{tag}"
        subprocess.run(
            [sys.executable, "-m", "onnx2csl", str(onnx_path),
             "--cnn", "--dtype", "fp16", *extra, "--output", str(b)],
            check=True, capture_output=True, cwd=str(REPO),
        )
        builds[tag] = b

    ys = {}
    for tag, b in builds.items():
        y_path = tmp_path / f"y_{tag}.npy"
        subprocess.run(
            [sys.executable, str(b / "run.py"),
             "--input", str(x_path), "--output", str(y_path),
             "--host-only"],
            check=True, capture_output=True,
        )
        ys[tag] = np.load(y_path)
    # Both 16-element vectors
    assert ys["legacy"].shape == ys["fused"].shape == (16,)
    err = float(np.abs(ys["legacy"] - ys["fused"]).max())
    assert err < 1e-3, f"legacy vs fused diverge by {err}, fp16 noise should be <1e-3"
