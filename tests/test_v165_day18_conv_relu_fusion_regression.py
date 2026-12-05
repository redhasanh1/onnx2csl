"""v1.65 Day 18 / #6: Conv+BN+ReLU fusion regression test.

The K2.6 review listed Conv+BN+ReLU fusion as an open item; it's
actually been shipped since v1.5:
  - v1.2 _fold_batchnorm_into_conv: folds BN into preceding Conv's
    weight + bias at parse time
  - v1.5 _fuse_conv_relu: folds following Relu or Clip(0, max) into
    the Conv's fused_relu / fused_clip_max fields, drops the activation

This test pins the fusion behavior on real public models so the fold
doesn't quietly regress.
"""
from __future__ import annotations
import os
from pathlib import Path

import pytest

from onnx2csl.parser import parse

REPO = Path(__file__).resolve().parent.parent


def _count_fused(layers):
    """Return (total_conv, fused_relu, fused_clip_max) counts."""
    convs = [l for l in layers if getattr(l, "op", None) == "Conv"]
    fused = sum(1 for c in convs if getattr(c, "fused_relu", False))
    clipped = sum(1 for c in convs
                   if getattr(c, "fused_clip_max", None) is not None)
    return len(convs), fused, clipped


@pytest.mark.skipif(
    not (REPO / "public_models" / "resnet18-v1-7.onnx").exists(),
    reason="resnet18-v1-7.onnx not fetched"
)
def test_resnet18_fuses_conv_relu():
    """ResNet-18: 9 of 20 Convs have a directly-following ReLU and
    should fuse. The other 11 feed into Add (residual branches)
    where fusion would change semantics."""
    m = parse(REPO / "public_models" / "resnet18-v1-7.onnx")
    total, fused, clipped = _count_fused(m.layers)
    assert total == 20, f"expected 20 Convs in ResNet-18, got {total}"
    assert fused == 9, (
        f"ResNet-18 Conv-with-fused-ReLU count regressed: expected 9, "
        f"got {fused}. _fuse_conv_relu may be broken or the model "
        f"changed."
    )


@pytest.mark.skipif(
    not (REPO / "public_models" / "mobilenetv2-12.onnx").exists(),
    reason="mobilenetv2-12.onnx not fetched"
)
def test_mobilenetv2_fuses_conv_clip6():
    """MobileNetV2 uses Clip(0, 6) as ReLU6. _fuse_conv_relu treats
    Clip with min=0 the same as ReLU + records max in fused_clip_max."""
    m = parse(REPO / "public_models" / "mobilenetv2-12.onnx")
    total, fused, clipped = _count_fused(m.layers)
    assert total == 52, f"expected 52 Convs in MobileNetV2, got {total}"
    assert fused == 35, (
        f"MobileNetV2 Conv-with-fused-Clip count regressed: expected 35, "
        f"got {fused}."
    )
    assert clipped == fused, (
        f"every fused Clip(0, 6) should also set fused_clip_max; "
        f"fused={fused}, clipped={clipped}"
    )
