"""v1.22 batched inference correctness tests (host-only path).

Runs each model at batch=1 and batch=4 through the host-only path and
asserts every batch element's argmax matches batch=1 reference for the
same input replicated. Catches the v1.22 Reshape-leading-1 bug — at
batch>1, HuggingFace ONNX exports' hardcoded leading-1 in Reshape
targets used to absorb the batch dim into seq.

Tests assume the build_* directories already exist with compiled out/
artifacts (or that --host-only is sufficient — most tests use it).
Skip if the build dir is missing.

Run:
    pytest tests/test_batched_inference.py -v
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_run(build_dir: Path):
    """Import the build's run.py as a module."""
    run_py = build_dir / "run.py"
    if not run_py.exists():
        pytest.skip(f"build dir not present: {build_dir}")
    spec = importlib.util.spec_from_file_location(f"_run_{build_dir.name}", run_py)
    mod = importlib.util.module_from_spec(spec)
    cwd_save = os.getcwd()
    os.chdir(build_dir)
    try:
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cwd_save)
    return mod


def _run_inference(build_dir: Path, x_input, host_only: bool = True) -> np.ndarray:
    """Run a single inference through build_dir/run.py's run() helper.

    x_input: either a Path to an .npy/.npz, or a dict of named arrays
    (in which case we save it to a temp .npz and pass the path).
    """
    mod = _load_run(build_dir)
    tmp_in = build_dir / "_test_in.npz" if isinstance(x_input, dict) else build_dir / "_test_in.npy"
    tmp_out = build_dir / "_test_out.npy"
    if isinstance(x_input, dict):
        np.savez(tmp_in, **x_input)
    else:
        np.save(tmp_in, x_input)
    cwd_save = os.getcwd()
    os.chdir(build_dir)
    try:
        mod.run(tmp_in, tmp_out, host_only=host_only)
    finally:
        os.chdir(cwd_save)
    y = np.load(tmp_out)
    tmp_in.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    return y


@pytest.mark.parametrize("build_name", ["build_distilbert_lnpe"])
def test_distilbert_batch4_argmax_matches_b1(build_name: str) -> None:
    """DistilBERT [4, 16] inputs → each output's argmax matches the
    batch=1 reference for the same input replicated."""
    build = REPO_ROOT / build_name
    if not (build / "_x.npz").exists():
        pytest.skip(f"{build}/_x.npz not present (run a batch=1 inference first to generate)")

    ref = np.load(build / "_x.npz")
    if "input_ids" not in ref or "attention_mask" not in ref:
        pytest.skip("expected DistilBERT-style _x.npz with input_ids + attention_mask")

    # Run batch=1 reference.
    y_b1 = _run_inference(build, dict(ref), host_only=True)
    assert y_b1.shape[0] == 1, f"batch=1 reference produced shape {y_b1.shape}"

    # Replicate input 4 times and run batched.
    x_b4 = {k: np.tile(ref[k], (4, *([1] * (ref[k].ndim - 1)))) for k in ref.keys()}
    y_b4 = _run_inference(build, x_b4, host_only=True)
    assert y_b4.shape[0] == 4, f"batched output shape {y_b4.shape} should have batch=4"
    assert y_b4.shape[1:] == y_b1.shape[1:], "non-batch dims must match"

    # Each of 4 should bit-match batch=1 reference.
    for i in range(4):
        argmax_match = bool((y_b4[i].argmax(-1) == y_b1[0].argmax(-1)).all())
        max_err = float(np.abs(y_b4[i] - y_b1[0]).max())
        assert argmax_match, f"sample {i} argmax mismatch (max_err={max_err:.3e})"
        # fp32 numerics allow up to ~1e-3 drift; v1.20 baseline is ~1.6e-4
        assert max_err < 1e-2, f"sample {i} max_abs_err={max_err:.3e} too large"


@pytest.mark.parametrize("build_name", ["build_vit_lnpe", "build_vit"])
def test_vit_batch4_argmax_matches_b1(build_name: str) -> None:
    """ViT-Base/16 [4, 3, 224, 224] inputs → each output's argmax
    (predicted ImageNet class) matches the batch=1 reference."""
    build = REPO_ROOT / build_name
    if not (build / "_x.npy").exists():
        pytest.skip(f"{build}/_x.npy not present")

    x_b1 = np.load(build / "_x.npy")
    assert x_b1.shape[0] == 1, f"reference _x.npy expected batch=1, got {x_b1.shape}"

    y_b1 = _run_inference(build, x_b1, host_only=True)
    assert y_b1.shape[0] == 1

    x_b4 = np.tile(x_b1, (4, 1, 1, 1))
    y_b4 = _run_inference(build, x_b4, host_only=True)
    assert y_b4.shape[0] == 4
    assert y_b4.shape[1:] == y_b1.shape[1:]

    for i in range(4):
        argmax_match = bool(y_b4[i].argmax() == y_b1[0].argmax())
        max_err = float(np.abs(y_b4[i] - y_b1[0]).max())
        assert argmax_match, f"sample {i} argmax mismatch (max_err={max_err:.3e})"
        assert max_err < 1e-3, f"sample {i} max_abs_err={max_err:.3e} too large for ViT"


@pytest.mark.parametrize("build_name", ["build_resnet18", "build_mobilenetv2", "build_squeezenet"])
def test_cv_batch4_argmax_matches_b1(build_name: str) -> None:
    """CV models [4, 3, 224, 224] inputs → each output's argmax matches
    the batch=1 reference for the same image replicated. Catches the
    v1.24 ONNX-Reshape-allowzero + CV-batched-loop fix.
    """
    build = REPO_ROOT / build_name
    # Find a batch=1 reference input. _xb.npy may already be batched
    # (ResNet-18 ships with batch=4); we'll slice it.
    ref_path = None
    for fn in ("_x.npy", "_x.npz", "_xb.npy"):
        if (build / fn).exists():
            ref_path = build / fn
            break
    if ref_path is None:
        pytest.skip(f"{build}: no _x.npy/_x.npz/_xb.npy reference input")

    x_b1 = np.load(ref_path)
    if x_b1.ndim != 4:
        pytest.skip(f"{build}: reference input shape {x_b1.shape} not (B,C,H,W)")
    if x_b1.shape[0] != 1:
        x_b1 = x_b1[:1]

    y_b1 = _run_inference(build, x_b1, host_only=True)

    x_b4 = np.tile(x_b1, (4, 1, 1, 1))
    y_b4 = _run_inference(build, x_b4, host_only=True)
    assert y_b4.shape[0] == 4, f"batched output shape {y_b4.shape} should have batch=4"

    # CV-stripped builds drop the leading dim at B=1 (e.g. y_b1.shape =
    # (1000, 1) for SqueezeNet, or (1000,) for ResNet) — the batched
    # case stacks per-image outputs so y_b4[i] should equal the bare y_b1.
    # Transformer-style builds preserve batch in y_b1 ((1, 1000)); pull
    # the single image out for comparison.
    if y_b1.ndim == y_b4.ndim - 1:
        y_b1_single = y_b1
    elif y_b1.shape[0] == 1 and y_b1.ndim == y_b4.ndim:
        y_b1_single = y_b1[0]
    else:
        pytest.fail(f"unexpected b1/b4 shape pair: {y_b1.shape} vs {y_b4.shape}")
    assert y_b4.shape[1:] == y_b1_single.shape, (
        f"per-image dims mismatch: y_b4[i]={y_b4.shape[1:]}, y_b1_single={y_b1_single.shape}"
    )

    for i in range(4):
        argmax_match = bool(y_b4[i].argmax() == y_b1_single.argmax())
        max_err = float(np.abs(y_b4[i] - y_b1_single).max())
        assert argmax_match, f"sample {i} argmax mismatch (max_err={max_err:.3e})"
        # CV CNNs should be very close — same input replicated.
        assert max_err < 1e-3, f"sample {i} max_abs_err={max_err:.3e} too large"


def test_distilbert_distinct_inputs_distinct_outputs() -> None:
    """Sanity: 4 different inputs in a batch produce 4 different
    outputs (otherwise we might be silently broadcasting)."""
    build = REPO_ROOT / "build_distilbert_lnpe"
    if not (build / "_x.npz").exists():
        pytest.skip("build_distilbert_lnpe/_x.npz not present")
    ref = np.load(build / "_x.npz")
    if "input_ids" not in ref:
        pytest.skip("expected DistilBERT-style _x.npz")

    rng = np.random.RandomState(0)
    vocab = 30522
    seq = ref["input_ids"].shape[-1]
    x_b4 = {
        "input_ids": rng.randint(0, vocab, size=(4, seq), dtype=np.int64),
        "attention_mask": np.ones((4, seq), dtype=np.int64),
    }
    y_b4 = _run_inference(build, x_b4, host_only=True)
    assert y_b4.shape[0] == 4

    # Outputs should differ (different inputs → different logits).
    diffs = []
    for i in range(4):
        for j in range(i + 1, 4):
            diffs.append(float(np.abs(y_b4[i] - y_b4[j]).max()))
    # If batch broadcasting collapses, all diffs would be ~0.
    assert min(diffs) > 1e-3, (
        f"4 distinct inputs produced near-identical outputs (min diff "
        f"{min(diffs):.3e}); suggests batch dim is broadcasting incorrectly"
    )
