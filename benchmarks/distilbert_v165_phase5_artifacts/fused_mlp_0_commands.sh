#!/usr/bin/env bash
# v1.65 Day 16: 2D-grid fused MLP block. activation=gelu
#   in=out_dim=768, inter_dim=3072, B=16
#   grid 32x32, H_per_pe=24 I_per_pe=96
set -eu

cslc layout.csl \
    --params=HIDDEN:768,INTER:3072,H_per_pe:24,I_per_pe:96,B:16,P_row:32,P_col:32,q0_bits:1061961879,q1_bits:3188192363,q2_bits:1017172652,q3_bits:3138365315,q4_bits:960060539,q5_bits:3072321092,q6_bits:883021198,q7_bits:2978959616 \
    --memcpy --channels=1 \
    --arch=wse2 \
    --fabric-dims=39,34 --fabric-offsets=4,1 \
    -o out
