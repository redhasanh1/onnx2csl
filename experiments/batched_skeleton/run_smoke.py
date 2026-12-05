"""v1.70 Day 1 smoke: verify B independent slices coexist in one launch.

Compile (run inside the SDK apptainer):
    cslc layout.csl --params=batch_size:2,width:2 \\
         --memcpy --channels=1 --arch=wse2 \\
         --fabric-dims=9,4 --fabric-offsets=4,1 -o out

Then:
    cs_python run_smoke.py --batch-size 2 --width 2 --bindir out

Acceptance: for each PE at (Px, Py), the read-back Y[Py, Px, :] equals
[Py, Px]. That confirms the layout's per-PE slice_id + pe_in_slice
parameterization compiles and is reachable from the host.
"""
from __future__ import annotations
import argparse
import os

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore  # pylint: disable=import-error
    SdkRuntime, MemcpyDataType, MemcpyOrder,
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--width",      type=int, default=2)
    p.add_argument("--bindir",     default="out")
    args = p.parse_args()
    B, W = args.batch_size, args.width
    print(f"v1.70 Day 1 smoke: batch_size={B} width={W}")

    runner = SdkRuntime(args.bindir)
    sym_Y = runner.get_id("Y")
    runner.load(); runner.run()
    runner.launch("main", nonblock=False)

    # Each PE owns 2 u16 words. SDK memcpy works in u32, so 2 u16 = 1 u32.
    Y_u32 = np.zeros(W * B * 1, dtype=np.uint32)
    runner.memcpy_d2h(Y_u32, sym_Y, 0, 0, W, B, 1, streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False, order=MemcpyOrder.ROW_MAJOR)
    runner.stop()

    Y = Y_u32.view(np.uint16).reshape(B, W, 2)
    expected = np.zeros_like(Y)
    for py in range(B):
        for px in range(W):
            expected[py, px] = [py, px]

    ok = bool(np.array_equal(Y, expected))
    print(f"  Y readback (row=Py, col=Px, [slice_id, pe_in_slice]):")
    for py in range(B):
        for px in range(W):
            print(f"    PE(Px={px}, Py={py}): Y={tuple(Y[py, px])}  (expected {tuple(expected[py, px])})")
    print(f"correctness: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
