"""Export a single Conv2d layer to ONNX for fast iteration on the
transpiler's Conv path. Use this to test Conv-related changes in seconds
instead of running a whole MNIST CNN in minutes.

Architecture: a *one-op* network — Conv5x5 with bias, SAME_UPPER pad,
1 -> 4 channels on a 1x1x8x8 input. Total simulator work: 64 spatial
positions * one tiny GEMV each = ~few thousand cycles, runs in ~10s.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT_PATH = Path(__file__).parent / "single_conv.onnx"


def main() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(
        # padding=2 with kernel=5 stride=1 produces SAME output size.
        nn.Conv2d(1, 4, kernel_size=5, padding=2, bias=True),
    )
    model.eval()

    dummy = torch.randn(1, 1, 8, 8)
    torch.onnx.export(
        model, dummy, OUT_PATH,
        input_names=["input"], output_names=["output"],
        opset_version=18, do_constant_folding=True, dynamo=False,
    )

    # Save deterministic test input + reference output.
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1, 1, 8, 8), dtype=np.float32)
    np.save(OUT_PATH.parent / "single_conv_x.npy", x)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT_PATH), providers=["CPUExecutionProvider"])
    y_cpu = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.save(OUT_PATH.parent / "single_conv_y_cpu.npy", y_cpu)
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"  input shape: {x.shape}")
    print(f"  output shape: {y_cpu.shape}  (CPU baseline saved)")
    print(f"  output[0, 0, 0, :4] = {y_cpu[0, 0, 0, :4]}")


if __name__ == "__main__":
    main()
