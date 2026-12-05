#!/usr/bin/env bash
# Probe: does SdkLayout exist in our SDK? Does .compile() accept f16_type?
set +e
cs_python -c "
import inspect
from cerebras.sdk.sdk_utils import SdkLayout
print('SdkLayout:', SdkLayout)
sig = inspect.signature(SdkLayout.compile)
print('compile signature:', sig)
for name, p in sig.parameters.items():
    print(f'  param: {name} = {p.default!r}  (kind={p.kind})')
" 2>&1
echo ---
cs_python -c "
import cerebras
print('cerebras module path:', cerebras.__path__)
" 2>&1
echo --- searching for f16_type:
find /opt/cerebras /usr/lib/python3*/site-packages/cerebras/ -name "*.py" 2>/dev/null | xargs grep -l "f16_type" 2>/dev/null | head -5
