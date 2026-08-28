#!/bin/bash
# ABodyBuilder3 数据集精度评测 (SDAA, 250 样本 RMSD 对标官方)
export LD_LIBRARY_PATH=/opt/openmm/lib:/opt/tecoai/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=/data/application/xuqiang/abodybuilder3/src:$PYTHONPATH
cd /data/application/xuqiang/abodybuilder3
/usr/bin/python3.11 sdaa/test/eval_accuracy.py --base output/plddt-loss
