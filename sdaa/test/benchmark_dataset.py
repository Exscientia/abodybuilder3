#!/usr/bin/env python
"""ABodyBuilder3 数据集性能测试脚本

从 test 集官方预测 PDB (output/plddt-loss/pred/*.pdb) 提取 VH/VL 序列，
逐样本跑模型推理，统计：
  - 样本数 / 序列长度分布
  - 单样本平均推理延迟（avg / p50 / p95）
  - 峰值显存
  - 总耗时

用法：
    python benchmark_dataset.py [--pred_dir output/plddt-loss/pred] [--ckpt output/plddt-loss/best_second_stage.ckpt] [--max_samples 250] [--iters 3]
"""

import argparse
import time
from pathlib import Path

import torch
try:
    # [sdaa-adapt] PyTorch 2.6+ 默认 weights_only=True，ckpt 内含 ConfigDict 需白名单
    from ml_collections.config_dict.config_dict import ConfigDict

    torch.serialization.add_safe_globals([ConfigDict])
except ImportError:
    pass

# 3-letter -> 1-letter
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def parse_pdb_sequence(pdb_path: str) -> dict:
    """从 PDB 提取每条链的残基序列（跳过 UNK）。"""
    chains = {}  # chain -> {residue_idx -> aa}
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            chain = line[21]
            resname = line[17:20].strip()
            resseq = int(line[22:26])
            atomname = line[12:16].strip()
            if atomname != "CA":  # 每个残基只取 CA 一次
                continue
            if resname not in AA3TO1:
                continue
            chains.setdefault(chain, {})[resseq] = AA3TO1[resname]

    seqs = {}
    for chain, resmap in chains.items():
        ordered = [resmap[i] for i in sorted(resmap.keys())]
        seqs[chain] = "".join(ordered)
    return seqs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", default="output/plddt-loss/pred")
    parser.add_argument("--ckpt", default="output/plddt-loss/best_second_stage.ckpt")
    parser.add_argument("--max_samples", type=int, default=250)
    parser.add_argument("--iters", type=int, default=3, help="每个样本重复次数取均值")
    args = parser.parse_args()

    from abodybuilder3.lightning_module import LitABB3
    from abodybuilder3.utils import string_to_input

    # [sdaa-adapt] SDAA 专用：固定使用 sdaa 设备
    import torch.sdaa

    assert torch.sdaa.is_available(), "SDAA device not available!"
    device = "sdaa:0"
    try:
        gpu_name = torch.sdaa.get_device_name(0)
    except Exception:
        gpu_name = "sdaa"
    print(f"[env] torch={torch.__version__} device={device} gpu={gpu_name}")

    # 加载模型
    # [sdaa-adapt] map_location="cpu" 兼容无 CUDA 环境（龙芯 SDAA）
    module = LitABB3.load_from_checkpoint(args.ckpt, map_location="cpu")
    model = module.model.to(device)
    model.eval()
    print(f"[load] model loaded: {args.ckpt}")

    # 收集样本
    pdb_files = sorted(Path(args.pred_dir).glob("*.pdb"))[: args.max_samples]
    print(f"[data] found {len(pdb_files)} samples in {args.pred_dir}")

    seq_lens = []
    latencies = []
    failed = 0

    for i, pdb_path in enumerate(pdb_files):
        seqs = parse_pdb_sequence(str(pdb_path))
        heavy = seqs.get("H", "")
        light = seqs.get("L", "")
        if not heavy or not light:
            failed += 1
            continue
        seq_lens.append(len(heavy) + len(light))

        ab_input = string_to_input(heavy=heavy, light=light)
        batch = {
            k: (v.unsqueeze(0).to(device) if k not in ["single", "pair"] else v.to(device))
            for k, v in ab_input.items()
        }

        # warmup + 计时
        with torch.no_grad():
            model(batch, batch["aatype"])
            torch.sdaa.synchronize()

        sample_lat = []
        with torch.no_grad():
            for _ in range(args.iters):
                t0 = time.perf_counter()
                model(batch, batch["aatype"])
                torch.sdaa.synchronize()
                sample_lat.append((time.perf_counter() - t0) * 1000)
        latencies.append(sum(sample_lat) / len(sample_lat))

        if (i + 1) % 50 == 0:
            print(f"  processed {i+1}/{len(pdb_files)}")

    # 统计
    import numpy as np

    seq_lens = np.array(seq_lens)
    lat = np.array(latencies)
    print("=" * 60)
    print(f"samples_ok={len(lat)} failed={failed}")
    print(f"seq_len: mean={seq_lens.mean():.1f} min={seq_lens.min()} max={seq_lens.max()} "
          f"p50={np.median(seq_lens):.0f}")
    print(f"latency: mean={lat.mean():.2f}ms p50={np.median(lat):.2f}ms "
          f"p95={np.percentile(lat, 95):.2f}ms min={lat.min():.2f}ms max={lat.max():.2f}ms")
    peak = torch.sdaa.max_memory_allocated() / 1024 / 1024
    print(f"peak_mem: {peak:.1f} MiB (torch-sdaa)")
    print(f"throughput: {len(lat) / (lat.sum() / 1000):.2f} samples/s (serial)")
    print("=" * 60)


if __name__ == "__main__":
    main()
