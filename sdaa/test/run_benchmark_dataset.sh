#!/bin/bash
# ABodyBuilder3 数据集性能统计 (SDAA, 250 样本)
export LD_LIBRARY_PATH=/opt/openmm/lib:/opt/tecoai/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=/data/application/xuqiang/abodybuilder3/src:$PYTHONPATH
cd /data/application/xuqiang/abodybuilder3
/usr/bin/python3.11 sdaa/test/benchmark_dataset.py \
    --pred_dir output/plddt-loss/pred \
    --ckpt output/plddt-loss/best_second_stage.ckpt \
    --max_samples 250 \
    --iters 3
