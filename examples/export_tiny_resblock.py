"""Export a minimal ResNet-style residual block to ONNX. Tests v1.3's
named-tensor IR + ResidualAdd layer.

    input -> Conv1 -> ReLU -> Conv2 -> Add(input) -> ReLU -> output

Same-channel residual (no 1x1 shortcut) so the Add inputs match
without a projection conv. PyTorch's `h + x` exports as a plain ONNX
Add node — neither input is an initializer, so our parser recognizes
it as a ResidualAddLayer.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(__file__).parent / "tiny_resblock.onnx"


class TinyResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 4, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(4, 4, kernel_size=3, padding=1, bias=True)

    def forward(self, x):
        h = F.relu(self.conv1(x))
        h = self.conv2(h)
        return F.relu(h + x)  # residual then activation


def main() -> None:
    torch.manual_seed(0)
    model = TinyResBlock().eval()

    dummy = torch.randn(1, 4, 8, 8)
    torch.onnx.export(
        model, dummy, OUT,
        input_names=["input"], output_names=["output"],
        opset_version=18, do_constant_folding=False, dynamo=False,
    )

    rng = np.random.default_rng(11)
    x = rng.standard_normal((1, 4, 8, 8), dtype=np.float32)
    np.save(OUT.parent / "tiny_resblock_x.npy", x)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    y_cpu = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.save(OUT.parent / "tiny_resblock_y_cpu.npy", y_cpu)

    print(f"wrote {OUT}")
    print(f"  input shape:  {x.shape}")
    print(f"  output shape: {y_cpu.shape}")
    print(f"  ORT output [0,0,0,:4]: {y_cpu[0, 0, 0, :4]}")


if __name__ == "__main__":
    main()
