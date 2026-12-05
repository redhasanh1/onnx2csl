#!/usr/bin/env cs_python
"""v1.65 Day 14-15 re-probe: does SdkLayout.compile(f16_type=CB16)
actually reinterpret f16 vars as cb16? Compile + run the same kernel
under both F16 and CB16 modes, compare output bits.

If x_bits read back matches the input bits but y_bits differs between
F16 and CB16 modes, the format flag is active in PE arithmetic.
"""
from __future__ import annotations
import argparse
import struct
import sys

from cerebras.sdk.runtime.sdkruntimepybind import (
    FP16TYPE, SdkLayout, SdkRuntime, SdkTarget, SimfabConfig, get_platform,
)


def f16_to_u16(v: float) -> int:
    import numpy as np
    return int(np.float16(v).view("uint16"))


def run_once(label: str, f16_type: FP16TYPE, input_bits: int):
    config = SimfabConfig(dump_core=True)
    platform = get_platform(None, config, SdkTarget.WSE2)
    layout = SdkLayout(platform)
    code = layout.create_code_region("./gv.csl", "gv", 1, 1)
    code.set_param_all("input_bits", input_bits)
    artifacts = layout.compile(out_prefix=f"out_{label}",
                                cslc_prefix="", f16_type=f16_type)
    runtime = SdkRuntime(artifacts, platform, memcpy_required=False)
    runtime.load(); runtime.run(); runtime.stop()
    x_bits = runtime.read_symbol(0, 0, "x_bits", dtype="uint16")[0]
    y_bits = runtime.read_symbol(0, 0, "y_bits", dtype="uint16")[0]
    print(f"[{label}] input={input_bits:#06x}  x_bits={x_bits:#06x}  y_bits={y_bits:#06x}")
    return int(x_bits), int(y_bits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--value", type=float, default=3.14159)
    args = p.parse_args()

    in_bits = f16_to_u16(args.value)
    print(f"input value={args.value}  IEEE f16 bits=0x{in_bits:04x}")

    x_f16, y_f16 = run_once("f16", FP16TYPE.F16, in_bits)
    x_cb, y_cb   = run_once("cb16", FP16TYPE.CB16, in_bits)

    print()
    print(f"F16 mode:   x={x_f16:#06x}  y={y_f16:#06x}")
    print(f"CB16 mode:  x={x_cb:#06x}   y={y_cb:#06x}")
    print(f"x changed?  {x_f16 != x_cb}")
    print(f"y changed?  {y_f16 != y_cb}")
    if x_f16 == x_cb and y_f16 == y_cb:
        print("VERDICT: f16_type flag has NO observable effect on PE arithmetic for this kernel.")
        return 1
    else:
        print("VERDICT: f16_type flag DOES change PE behavior. cb16 path is real.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
