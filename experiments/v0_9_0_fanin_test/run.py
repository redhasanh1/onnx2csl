#!/usr/bin/env cs_python
"""v0.9.0 fan-in test: verify multi-color WTT receive into one PE."""
from __future__ import annotations

import argparse
import os

import numpy as np

os.environ.setdefault("CSL_SUPPRESS_SIMFAB_TRACE", "1")

from cerebras.sdk.runtime.sdkruntimepybind import (  # type: ignore
    SdkRuntime,
    MemcpyDataType,
    MemcpyOrder,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="out")
    args = parser.parse_args()

    runner = SdkRuntime(args.name)
    runner.load()
    runner.run()

    # Read 8 floats from the sink PE (1,0) via D2H streaming.
    out_u32 = np.zeros(8, dtype=np.uint32)
    runner.memcpy_d2h(
        out_u32, 1,
        1, 0, 1, 1, 8,
        streaming=True, data_type=MemcpyDataType.MEMCPY_32BIT,
        nonblock=False, order=MemcpyOrder.COL_MAJOR,
    )
    runner.stop()

    out = out_u32.view(np.float32).copy()
    expected = np.array([1, 2, 3, 4, 10, 20, 30, 40], dtype=np.float32)
    print(f"got      = {out}")
    print(f"expected = {expected}")
    if np.array_equal(out, expected):
        print("PASS — multi-color WTT fan-in works on 2 colors")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
