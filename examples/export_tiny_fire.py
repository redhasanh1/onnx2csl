"""SqueezeNet Fire module: 1x1 squeeze -> [1x1 expand || 3x3 expand] -> concat.

Tests v1.6's feature Concat. The squeeze conv produces a thin
(low-channel) bottleneck; the two parallel expand convs both consume
that bottleneck and their outputs are concatenated along the channel
axis.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(__file__).parent / "tiny_fire.onnx"


class TinyFire(nn.Module):
    def __init__(self, in_c=8, squeeze_c=4, expand_c=8):
        super().__init__()
        self.squeeze = nn.Conv2d(in_c, squeeze_c, 1, bias=True)
        self.expand1 = nn.Conv2d(squeeze_c, expand_c, 1, bias=True)
        self.expand3 = nn.Conv2d(squeeze_c, expand_c, 3, padding=1, bias=True)

    def forward(self, x):
        s = F.relu(self.squeeze(x))
        e1 = F.relu(self.expand1(s))
        e3 = F.relu(self.expand3(s))
        return torch.cat([e1, e3], dim=1)


def main() -> None:
    torch.manual_seed(0)
    model = TinyFire().eval()
    dummy = torch.randn(1, 8, 8, 8)
    torch.onnx.export(
        model, dummy, OUT,
        input_names=["input"], output_names=["output"],
        opset_version=18, do_constant_folding=False, dynamo=False,
    )

    rng = np.random.default_rng(99)
    x = rng.standard_normal((1, 8, 8, 8), dtype=np.float32)
    np.save(OUT.parent / "tiny_fire_x.npy", x)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    y_cpu = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.save(OUT.parent / "tiny_fire_y_cpu.npy", y_cpu)

    print(f"wrote {OUT}")
    print(f"  input:  {x.shape}")
    print(f"  output: {y_cpu.shape}  (expect channels = 2*expand_c = 16)")


if __name__ == "__main__":
    main()
