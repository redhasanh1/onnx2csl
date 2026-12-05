"""Export a 384 -> 128 -> 10 MLP that forces width=8 sharding.

Layer 1's W shard at width=4 would be 32 rows * 384 cols = 12,288 floats per
PE — over the 10,000-float per-PE budget. So _pick_width has to pick width=8,
which exercises a code path that previously failed on the simulator.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT_PATH = Path(__file__).parent / "huge_mlp.onnx"
INPUT_DIM = 384
HIDDEN_DIM = 128
OUTPUT_DIM = 10


def main() -> None:
    torch.manual_seed(11)
    np.random.seed(11)
    model = nn.Sequential(
        nn.Linear(INPUT_DIM, HIDDEN_DIM),
        nn.ReLU(),
        nn.Linear(HIDDEN_DIM, OUTPUT_DIM),
    )
    model.eval()

    torch.onnx.export(
        model,
        torch.randn(1, INPUT_DIM, dtype=torch.float32),
        OUT_PATH,
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
        dynamic_axes=None,
        dynamo=False,
    )

    weights = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM * OUTPUT_DIM
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"  shape: [1, {INPUT_DIM}] -> [1, {OUTPUT_DIM}]")
    print(f"  ops: Gemm, Relu, Gemm")
    print(f"  weight count: {weights:,} (forces width=8 for layer 1)")


if __name__ == "__main__":
    main()
