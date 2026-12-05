"""Conv -> BatchNorm exported to ONNX. Tests v1.2's BN-fold parser pass.

PyTorch's nn.BatchNorm2d in eval() mode behaves as a deterministic
affine transform (uses running_mean and running_var, not batch
statistics). Exported ONNX has a `BatchNormalization` op that our
parser folds into the preceding Conv at parse time, so the transpiler
emits a single Conv layer with rescaled weights and bias.

If the fold is correct, simulator output matches ONNX Runtime
bit-exactly (or at least within fp32 rounding noise).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT = Path(__file__).parent / "single_conv_bn.onnx"


def main() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1, bias=True),
        nn.BatchNorm2d(4),
    )
    # Force BN running stats to non-trivial values so the fold actually
    # changes the math. (Default running_mean=0, running_var=1, gamma=1,
    # beta=0 makes BN an identity — would pass even if fold was a no-op.)
    bn = model[1]
    with torch.no_grad():
        bn.running_mean.copy_(torch.tensor([0.1, -0.2, 0.05, 0.3]))
        bn.running_var .copy_(torch.tensor([0.5,  1.5, 0.8, 1.2]))
        bn.weight      .copy_(torch.tensor([1.5,  0.7, 1.2, 0.9]))   # gamma
        bn.bias        .copy_(torch.tensor([0.1, -0.1, 0.05, 0.0]))  # beta
    model.eval()

    dummy = torch.randn(1, 1, 8, 8)
    torch.onnx.export(
        model, dummy, OUT,
        input_names=["input"], output_names=["output"],
        opset_version=18, do_constant_folding=False,  # don't let ORT pre-fold the BN
        dynamo=False,
    )

    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, 1, 8, 8), dtype=np.float32)
    np.save(OUT.parent / "single_conv_bn_x.npy", x)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    y_cpu = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.save(OUT.parent / "single_conv_bn_y_cpu.npy", y_cpu)

    print(f"wrote {OUT}")
    print(f"  input shape:  {x.shape}")
    print(f"  output shape: {y_cpu.shape}")
    print(f"  ORT output [0,0,0,:4]: {y_cpu[0, 0, 0, :4]}")
    # Verify the BN actually changed things (fold needs to do real work)
    print(f"  BN gamma:        {bn.weight.detach().numpy()}")
    print(f"  BN beta:         {bn.bias.detach().numpy()}")
    print(f"  BN running_mean: {bn.running_mean.numpy()}")
    print(f"  BN running_var:  {bn.running_var.numpy()}")


if __name__ == "__main__":
    main()
