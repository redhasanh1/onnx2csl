#!/usr/bin/env bash
set +e
cslc --help 2>&1 | grep -iE "cb16|f16.type|bf16|fp16" | head -10
echo --- full cslc options matching cb/16/fp:
cslc --help 2>&1 | grep -iE "cb|16|fp" | head -30
echo --- end
