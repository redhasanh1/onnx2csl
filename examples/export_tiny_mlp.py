"""Export a tiny FP32 MLP to ONNX for use as the v0 transpiler test target.

Architecture: 64 -> 32 (ReLU) -> 10. Three ONNX operators total: Gemm, Relu, Gemm.

Sizes are intentionally small. v0 compiles each Gemm onto a single PE,
and a Cerebras WSE-2 PE has ~48 KB of SRAM. A real MNIST input layer
(784 -> 128) needs ~400 KB of weight storage, which is 8x over budget.
v1 will lift this limit by row-sharding W across a PxP grid.

Weights are deterministically initialized so the resulting ONNX file is
byte-stable across runs (useful for diffing CI artifacts).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT_PATH = Path(__file__).parent / "tiny_mlp.onnx"
INPUT_DIM = 64
HIDDEN_DIM = 32
OUTPUT_DIM = 10


def build_model() -> nn.Module:
    torch.manual_seed(42)
    np.random.seed(42)
    model = nn.Sequential(
        nn.Linear(INPUT_DIM, HIDDEN_DIM),
        nn.ReLU(),
        nn.Linear(HIDDEN_DIM, OUTPUT_DIM),
    )
    model.eval()
    return model


def main() -> None:
    model = build_model()
    dummy_input = torch.randn(1, INPUT_DIM, dtype=torch.float32)

    # dynamo=False uses the legacy TorchScript exporter, which is more
    # predictable for tiny static-shape MLPs and avoids the new exporter's
    # console-print issues on Windows cp1252 terminals.
    torch.onnx.export(
        model,
        dummy_input,
        OUT_PATH,
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
        dynamic_axes=None,
        dynamo=False,
    )

    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"wrote {OUT_PATH} ({size_kb:.1f} KB)")
    print(f"  shape: [1, {INPUT_DIM}] -> [1, {OUTPUT_DIM}]")
    print(f"  ops: Gemm, Relu, Gemm")


if __name__ == "__main__":
    main()
