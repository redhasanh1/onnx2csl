#!/usr/bin/env bash
set +e
cs_python -c "
from cerebras.sdk.runtime.sdkruntimepybind import FP16TYPE
print('FP16TYPE enum values:')
for name in dir(FP16TYPE):
    if not name.startswith('_'):
        val = getattr(FP16TYPE, name)
        print(f'  FP16TYPE.{name} = {val!r} (int={int(val)})')
" 2>&1
