"""Tiny transformer-style FFN: LayerNorm -> Linear -> GELU -> Linear -> residual.

The MLP half of a transformer block (no attention). Tests v1.7's GELU
+ LayerNorm in the configuration that actually appears in BERT/ViT/GPT.
Input is [seq_len, d_model] — 2D, not 1D, exercising our new
batched-Gemm orchestrator path.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT = Path(__file__).parent / "tiny_xfmr_mlp.onnx"


class TinyXfmrMLP(nn.Module):
    def __init__(self, d_model=8, d_ff=16):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()  # exact (approximate='none')
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # x: [seq_len, d_model]
        h = self.ln(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.fc2(h)
        return x + h


def main() -> None:
    torch.manual_seed(0)
    model = TinyXfmrMLP().eval()
    seq, dm = 4, 8
    dummy = torch.randn(seq, dm)
    torch.onnx.export(
        model, dummy, OUT,
        input_names=["input"], output_names=["output"],
        opset_version=20, do_constant_folding=False, dynamo=False,
    )

    rng = np.random.default_rng(202)
    x = rng.standard_normal((seq, dm), dtype=np.float32)
    np.save(OUT.parent / "tiny_xfmr_mlp_x.npy", x)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    y_cpu = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.save(OUT.parent / "tiny_xfmr_mlp_y_cpu.npy", y_cpu)

    print(f"wrote {OUT}")
    print(f"  input:  {x.shape}")
    print(f"  output: {y_cpu.shape}")


if __name__ == "__main__":
    main()
