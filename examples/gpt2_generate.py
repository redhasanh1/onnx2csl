"""GPT-2 autoregressive generation demo through our transpiler.

Greedy decoding (argmax sampling) for N steps, compared against the
same loop run directly through ONNX Runtime. If our transpiler is
correct, the generated token sequences must match exactly.

Usage:
    python examples/gpt2_generate.py --steps 16 --build-dir build_gpt2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort


# 8-token GPT-2 BPE prompt: "Hello, I'm a language model."
PROMPT = [15496, 11, 314, 1101, 257, 3303, 2746, 13]
SEQ_LEN = 16  # must match the value used to simplify the ONNX file


def _step(input_ids: list[int], pad_to: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(input_ids)
    padded = input_ids + [0] * (pad_to - n)
    mask = [1] * n + [0] * (pad_to - n)
    return (np.array([padded], dtype=np.int64),
            np.array([mask],  dtype=np.int64))


def generate_ort(model_path: Path, prompt: list[int], steps: int) -> list[int]:
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    ids = list(prompt)
    for _ in range(steps):
        if len(ids) >= SEQ_LEN:
            break
        ids_p, mask_p = _step(ids, SEQ_LEN)
        out = sess.run(None, {"input_ids": ids_p, "attention_mask": mask_p})[0]
        ids.append(int(out[0, len(ids) - 1].argmax()))
    return ids


def generate_us(build_dir: Path, prompt: list[int], steps: int, python_exe: str) -> list[int]:
    ids = list(prompt)
    for _ in range(steps):
        if len(ids) >= SEQ_LEN:
            break
        ids_p, mask_p = _step(ids, SEQ_LEN)
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            in_path = Path(f.name)
        with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
            out_path = Path(f.name)
        try:
            np.savez(in_path, input_ids=ids_p, attention_mask=mask_p)
            subprocess.run(
                [python_exe, str(build_dir / "run.py"),
                 "--input", str(in_path), "--output", str(out_path), "--host-only"],
                check=True, capture_output=True,
            )
            out = np.load(out_path)
            ids.append(int(out[0, len(ids) - 1].argmax()))
        finally:
            in_path.unlink(missing_ok=True)
            out_path.unlink(missing_ok=True)
    return ids


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, default=Path("build_gpt2"))
    p.add_argument("--model", type=Path, default=Path("public_models/gpt2_simp.onnx"))
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()

    print(f"prompt: {PROMPT}")
    print(f"  generating up to {args.steps} more tokens (capped at SEQ_LEN={SEQ_LEN}=...)")
    print()

    print("== ORT direct ==")
    ids_ort = generate_ort(args.model, PROMPT, args.steps)
    print(f"  {ids_ort}")
    print(f"  generated:  {ids_ort[len(PROMPT):]}")

    print()
    print("== our transpiler (host-only) ==")
    ids_us = generate_us(args.build_dir, PROMPT, args.steps, sys.executable)
    print(f"  {ids_us}")
    print(f"  generated:  {ids_us[len(PROMPT):]}")

    print()
    if ids_us == ids_ort:
        print(f"[MATCH] all {len(ids_us) - len(PROMPT)} generated tokens identical to ORT")
        return 0
    else:
        first_diverge = next(
            (i for i in range(len(PROMPT), min(len(ids_us), len(ids_ort))) if ids_us[i] != ids_ort[i]),
            None,
        )
        print(f"[DIVERGE] at position {first_diverge}: us={ids_us[first_diverge]}, ort={ids_ort[first_diverge]}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
