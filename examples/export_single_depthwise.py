"""Tiny depthwise Conv (group=in_channels) for the v1.5 fast-iteration loop.

Single op: 8 input channels, 3x3 kernel per channel, no cross-channel
mixing. This is the "depthwise" half of MobileNet's separable conv.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT = Path(__file__).parent / "single_depthwise.onnx"


class DepthwiseOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.dw = nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8, bias=True)

    def forward(self, x):
        return self.dw(x)


def main() -> None:
    torch.manual_seed(0)
    model = DepthwiseOnly().eval()

    dummy = torch.randn(1, 8, 16, 16)
    torch.onnx.export(
        model, dummy, OUT,
        input_names=["input"], output_names=["output"],
        opset_version=18, do_constant_folding=False, dynamo=False,
    )

    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, 8, 16, 16), dtype=np.float32)
    np.save(OUT.parent / "single_depthwise_x.npy", x)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    y_cpu = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.save(OUT.parent / "single_depthwise_y_cpu.npy", y_cpu)

    print(f"wrote {OUT}")
    print(f"  input shape:  {x.shape}")
    print(f"  output shape: {y_cpu.shape}")
    print(f"  ORT output [0,0,0,:4]: {y_cpu[0, 0, 0, :4]}")


if __name__ == "__main__":
    main()
