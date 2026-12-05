"""Full transformer encoder block (single-head): LN -> Attn -> residual ->
LN -> MLP(GELU) -> residual. The unit of computation in BERT/ViT/GPT.

Tests v1.8's complete transformer machinery: Transpose + dynamic MatMul
(attention) + LayerNorm + GELU + batched Gemm + residual.
"""
from pathlib import Path
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(__file__).parent / "tiny_xfmr_block.onnx"


class TinyXfmrBlock(nn.Module):
    def __init__(self, d_model=8, d_ff=16):
        super().__init__()
        self.d = d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # Attention sub-layer
        h = self.ln1(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d)
        attn = F.softmax(scores, dim=-1)
        a = self.proj(torch.matmul(attn, v))
        x = x + a
        # MLP sub-layer
        h = self.ln2(x)
        h = self.fc2(F.gelu(self.fc1(h)))
        return x + h


def main() -> None:
    torch.manual_seed(0)
    model = TinyXfmrBlock().eval()
    seq, dm = 4, 8
    dummy = torch.randn(seq, dm)
    torch.onnx.export(
        model, dummy, OUT,
        input_names=["input"], output_names=["output"],
        opset_version=20, do_constant_folding=False, dynamo=False,
    )

    rng = np.random.default_rng(404)
    x = rng.standard_normal((seq, dm), dtype=np.float32)
    np.save(OUT.parent / "tiny_xfmr_block_x.npy", x)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    y_cpu = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.save(OUT.parent / "tiny_xfmr_block_y_cpu.npy", y_cpu)
    print(f"wrote {OUT}, in={x.shape}, out={y_cpu.shape}")


if __name__ == "__main__":
    main()
