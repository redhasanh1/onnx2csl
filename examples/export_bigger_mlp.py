"""Export a larger FP32 MLP to ONNX so v0.5 multi-PE sharding actually
exercises >1 PE.

Architecture: 256 -> 128 (ReLU) -> 10. Layer 1 has 32,896 weights — too
big to fit on a single PE (the safe per-PE budget is ~8,000 f32 values),
so the emitter is forced to row-shard W across 8 PEs (width=8). That's
the configuration that lets us see Cerebras parallelism in the cycle counts.

Layer 2 still fits on 1 PE.

Weights are deterministically initialized for byte-stable artifacts.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT_PATH = Path(__file__).parent / "bigger_mlp.onnx"
INPUT_DIM = 256
HIDDEN_DIM = 128
OUTPUT_DIM = 10


def build_model() -> nn.Module:
    torch.manual_seed(7)
    np.random.seed(7)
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
    weight_count = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM * OUTPUT_DIM
    print(f"wrote {OUT_PATH} ({size_kb:.1f} KB)")
    print(f"  shape: [1, {INPUT_DIM}] -> [1, {OUTPUT_DIM}]")
    print(f"  ops: Gemm, Relu, Gemm")
    print(f"  weight count: {weight_count:,} (forces multi-PE sharding for layer 1)")


if __name__ == "__main__":
    main()
