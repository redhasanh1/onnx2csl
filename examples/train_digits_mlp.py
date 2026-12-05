"""Train a real 64 -> 32 -> 10 MLP classifier on sklearn's digits dataset
(8x8 hand-drawn digit images, 1,797 samples, 10 classes), export to ONNX,
and save the test split for end-to-end demos against the --pipelined
transpiler.

The architecture matches our tiny_mlp shape so the trained model compiles
cleanly through `python -m onnx2csl --pipelined --dtype fp16`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

OUT_DIR = Path(__file__).parent
ONNX_PATH = OUT_DIR / "digits_mlp.onnx"
TEST_X_PATH = OUT_DIR / "digits_test_X.npy"
TEST_Y_PATH = OUT_DIR / "digits_test_y.npy"


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    X, y = load_digits(return_X_y=True)
    X = (X.astype(np.float32) / 16.0)  # normalize to [0, 1]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    model = nn.Sequential(
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 10),
    )

    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()

    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr).long()

    print("training...")
    for epoch in range(200):
        model.train()
        logits = model(X_tr_t)
        loss = loss_fn(logits, y_tr_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (epoch + 1) % 50 == 0:
            with torch.no_grad():
                model.eval()
                acc = (logits.argmax(1).numpy() == y_tr).mean()
                print(f"  epoch {epoch + 1:3d}  loss={loss.item():.4f}  train_acc={acc:.3f}")

    model.eval()
    with torch.no_grad():
        logits_te = model(torch.from_numpy(X_te))
        preds_te = logits_te.argmax(1).numpy()
        test_acc = (preds_te == y_te).mean()
    print(f"\ntest accuracy: {test_acc:.4f} on {len(y_te)} samples")

    torch.onnx.export(
        model,
        torch.randn(1, 64),
        ONNX_PATH,
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
    )
    np.save(TEST_X_PATH, X_te.astype(np.float32))
    np.save(TEST_Y_PATH, y_te.astype(np.int64))

    # Save the ONNX Runtime baseline predictions so digits_demo.py can compare
    # against them inside the cs_python container (which lacks onnxruntime).
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    cpu_preds = np.zeros(len(X_te), dtype=np.int64)
    for i in range(len(X_te)):
        logits = sess.run(None, {in_name: X_te[i:i+1].astype(np.float32)})[0]
        cpu_preds[i] = int(logits.argmax(1)[0])
    cpu_pred_path = OUT_DIR / "digits_test_cpu_preds.npy"
    np.save(cpu_pred_path, cpu_preds)
    cpu_acc = (cpu_preds == y_te).mean()
    print(f"\nONNX Runtime CPU baseline accuracy: {cpu_acc:.4f}  saved -> {cpu_pred_path}")

    print(f"\nwrote {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"      {TEST_X_PATH} (shape {X_te.shape})")
    print(f"      {TEST_Y_PATH} (shape {y_te.shape})")
    print(f"      ops: Gemm, Relu, Gemm  — fits --pipelined --dtype fp16")


if __name__ == "__main__":
    main()
