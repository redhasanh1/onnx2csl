"""Tiny single-head self-attention.

Hand-built (not nn.MultiheadAttention) so we control exactly what ops
appear in the export. Tests v1.8's Transpose + dynamic MatMul (the
Q @ K^T operation where both inputs are activations).

    q, k, v = Linear(x), Linear(x), Linear(x)        # [seq, d]
    scores  = q @ k.T / sqrt(d)                      # [seq, seq]
    attn    = softmax(scores, axis=-1)               # [seq, seq]
    out     = attn @ v                               # [seq, d]
    return  x + out                                  # residual
"""
from pathlib import Path
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(__file__).parent / "tiny_attention.onnx"


class TinyAttention(nn.Module):
    def __init__(self, d_model=8):
        super().__init__()
        self.d = d_model
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)

    def forward(self, x):
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        return x + out


def main() -> None:
    torch.manual_seed(0)
    model = TinyAttention().eval()
    seq, dm = 4, 8
    dummy = torch.randn(seq, dm)
    torch.onnx.export(
        model, dummy, OUT,
        input_names=["input"], output_names=["output"],
        opset_version=20, do_constant_folding=False, dynamo=False,
    )

    rng = np.random.default_rng(303)
    x = rng.standard_normal((seq, dm), dtype=np.float32)
    np.save(OUT.parent / "tiny_attention_x.npy", x)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    y_cpu = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.save(OUT.parent / "tiny_attention_y_cpu.npy", y_cpu)
    print(f"wrote {OUT}, in={x.shape}, out={y_cpu.shape}")


if __name__ == "__main__":
    main()
