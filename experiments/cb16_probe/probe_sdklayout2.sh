#!/usr/bin/env bash
set +e
cs_python -c "
import inspect
from cerebras.sdk.runtime.sdkruntimepybind import SdkLayout
print('SdkLayout:', SdkLayout)
print('---compile signature---')
try:
    sig = inspect.signature(SdkLayout.compile)
    print(sig)
    for name, p in sig.parameters.items():
        print(f'  {name}={p.default!r}  kind={p.kind}')
except Exception as e:
    print('inspect failed:', e)
print('---attrs related to f16/cb16---')
attrs = [a for a in dir(SdkLayout) if ('f16' in a.lower() or 'cb' in a.lower() or 'compile' in a.lower())]
print(attrs)
print('---help(compile) head---')
print(SdkLayout.compile.__doc__)
" 2>&1
echo ---
cs_python -c "
import re
import os
# Find sdkruntimepybind source/docs
for root, dirs, files in os.walk('/cbcore/py_root/cerebras'):
    for f in files:
        if 'sdkruntimepybind' in f or 'sdklayout' in f.lower():
            print(os.path.join(root, f))
" 2>&1
