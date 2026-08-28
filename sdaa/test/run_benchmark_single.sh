#!/bin/bash
# ABodyBuilder3 单样本推理性能 + 峰值显存测试 (SDAA)
export LD_LIBRARY_PATH=/opt/openmm/lib:/opt/tecoai/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=/data/application/xuqiang/abodybuilder3/src:$PYTHONPATH
cd /data/application/xuqiang/abodybuilder3
/usr/bin/python3.11 sdaa/test/benchmark_single.py \
    --ckpt output/plddt-loss/best_second_stage.ckpt \
    --iters 20 \
    --out sdaa/test/pred_6yio_sdaa.pdb
