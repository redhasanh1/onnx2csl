"""Train a tiny CNN on sklearn's digits dataset (8x8 images, 10 classes),
export to ONNX, and save test data + ONNX-Runtime baseline predictions for
the cs_python-side demo.

Architecture:
    Conv2d(1 -> 8, 3x3, pad=1)    # [1, 8, 8] -> [8, 8, 8]
    ReLU
    Flatten                        # [512]
    Linear(512 -> 10)              # logits

This is the smallest meaningful CNN that exercises Conv -> ReLU -> Flatten
-> Gemm — i.e. the full transpiler path including im2col + batched
GEMV per Conv layer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

OUT_DIR = Path(__file__).parent
ONNX_PATH = OUT_DIR / "digits_cnn.onnx"
TEST_X_PATH = OUT_DIR / "digits_cnn_test_X.npy"
TEST_Y_PATH = OUT_DIR / "digits_cnn_test_y.npy"
CPU_PRED_PATH = OUT_DIR / "digits_cnn_test_cpu_preds.npy"


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.fc = nn.Linear(8 * 8 * 8, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = x.flatten(1)
        return self.fc(x)


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float32) / 16.0
    # Reshape to [N, 1, 8, 8] for the CNN.
    X = X.reshape(-1, 1, 8, 8)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    model = TinyCNN()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()

    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr).long()

    print("training tiny CNN...")
    for epoch in range(150):
        model.train()
        logits = model(X_tr_t)
        loss = loss_fn(logits, y_tr_t)
        opt.zero_grad(); loss.backward(); opt.step()
        if (epoch + 1) % 30 == 0:
            with torch.no_grad():
                model.eval()
                acc = (logits.argmax(1).numpy() == y_tr).mean()
                print(f"  epoch {epoch + 1:3d}  loss={loss.item():.4f}  train_acc={acc:.3f}")

    model.eval()
    with torch.no_grad():
        preds_te = model(torch.from_numpy(X_te)).argmax(1).numpy()
    test_acc = (preds_te == y_te).mean()
    print(f"\ntest accuracy: {test_acc:.4f} on {len(y_te)} samples")

    torch.onnx.export(
        model,
        torch.randn(1, 1, 8, 8),
        ONNX_PATH,
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
    )
    np.save(TEST_X_PATH, X_te.astype(np.float32))
    np.save(TEST_Y_PATH, y_te.astype(np.int64))

    # ONNX Runtime baseline preds for the cs_python demo (cs_python container
    # lacks onnxruntime, so we precompute on the Windows side).
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    cpu_preds = np.zeros(len(X_te), dtype=np.int64)
    for i in range(len(X_te)):
        logits = sess.run(None, {in_name: X_te[i:i + 1].astype(np.float32)})[0]
        cpu_preds[i] = int(logits.argmax(1)[0])
    np.save(CPU_PRED_PATH, cpu_preds)
    cpu_acc = (cpu_preds == y_te).mean()
    print(f"ONNX Runtime CPU baseline accuracy: {cpu_acc:.4f}")

    print(f"\nwrote {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"      {TEST_X_PATH} (shape {X_te.shape})")
    print(f"      {TEST_Y_PATH} (shape {y_te.shape})")
    print(f"      {CPU_PRED_PATH} (shape {cpu_preds.shape})")


if __name__ == "__main__":
    main()
