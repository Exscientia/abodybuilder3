#!/bin/bash
# ABodyBuilder3 数据集 inference (test+valid 250 样本, SDAA)
export LD_LIBRARY_PATH=/opt/openmm/lib:/opt/tecoai/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=/data/application/xuqiang/abodybuilder3/src:$PYTHONPATH
cd /data/application/xuqiang/abodybuilder3
/usr/bin/python3.11 src/abodybuilder3/stages/inference.py \
    --model plddt \
    --output-dir output 2>&1
