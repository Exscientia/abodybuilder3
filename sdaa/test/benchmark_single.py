#!/usr/bin/env python
"""ABodyBuilder3 单样本推理性能 + 峰值显存测试脚本 (SDAA 适配版)

在 CUDA 版 benchmark_single.py 基础上做最小改造，支持太初 SDAA 设备：
  1. 设备探测优先 sdaa，其次 cuda，最后 cpu
  2. synchronize / max_memory_allocated / 设备信息按设备类型分发
  3. 无 nvidia-smi 的平台自动降级（返回 -1，改用 torch 侧显存统计）

用法：
    python benchmark_single.py [--ckpt output/plddt-loss/best_second_stage.ckpt] [--iters 20] [--out pred_6yio.pdb]
"""

import argparse
import subprocess
import time

import torch

# PyTorch 2.6+ 默认 weights_only=True，ckpt 内含 ml_collections.ConfigDict，
# 需显式加入安全全局白名单（ckpt 来自官方/自训，可信）。
try:
    from ml_collections.config_dict.config_dict import ConfigDict

    torch.serialization.add_safe_globals([ConfigDict])
except ImportError:
    pass


def get_nvidia_smi_mem() -> float:
    """通过 nvidia-smi 查询 GPU 显存占用 (MiB)；无 nvidia-smi 时返回 -1。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return float(out.strip().split("\n")[0])
    except Exception:
        return -1.0


def resolve_device():
    """优先 sdaa，其次 cuda，最后 cpu。"""
    if hasattr(torch, "sdaa") and torch.sdaa.is_available():
        return "sdaa:0"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sync(device: str):
    """按设备类型执行同步，保证计时准确。"""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("sdaa"):
        torch.sdaa.synchronize()


def device_name(device: str) -> str:
    try:
        if device.startswith("cuda"):
            return torch.cuda.get_device_name(0)
        if device.startswith("sdaa"):
            return torch.sdaa.get_device_name(0)
    except Exception:
        pass
    return "N/A"


def peak_mem_mib(device: str) -> float:
    """torch 侧峰值显存 (MiB)。"""
    try:
        if device.startswith("cuda"):
            return torch.cuda.max_memory_allocated() / 1024 / 1024
        if device.startswith("sdaa"):
            return torch.sdaa.max_memory_allocated() / 1024 / 1024
    except Exception:
        pass
    return -1.0


def total_mem_mib(device: str) -> float:
    """设备总显存 (MiB)。"""
    try:
        if device.startswith("cuda"):
            return torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        if device.startswith("sdaa"):
            return torch.sdaa.get_device_properties(0).total_memory / 1024 / 1024
    except Exception:
        pass
    return -1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default="output/plddt-loss/best_second_stage.ckpt",
        help="模型 checkpoint 路径",
    )
    parser.add_argument("--iters", type=int, default=20, help="计时迭代次数")
    parser.add_argument("--out", default="pred_6yio.pdb", help="输出 PDB 路径")
    args = parser.parse_args()

    from abodybuilder3.lightning_module import LitABB3
    from abodybuilder3.utils import string_to_input, output_to_pdb, add_atom37_to_output

    device = resolve_device()
    print(f"[env] torch={torch.__version__} device={device} "
          f"gpu={device_name(device)}")

    # ---------- 加载模型 ----------
    print(f"[load] loading checkpoint: {args.ckpt}")
    t0 = time.perf_counter()
    module = LitABB3.load_from_checkpoint(args.ckpt, map_location="cpu")
    model = module.model.to(device)
    model.eval()
    t_load = time.perf_counter() - t0
    print(f"[load] done in {t_load:.2f}s, params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # ---------- 构造单样本输入（论文示例 6yio） ----------
    heavy = "QVQLVQSGAEVKKPGSSVKVSCKASGGTFSSLAISWVRQAPGQGLEWMGGIIPIFGTANYAQKFQGRVTITADESTSTAYMELSSLRSEDTAVYYCARGGSVSGTLVDFDIWGQGTMVTVSS"
    light = "DIQMTQSPSTLSASVGDRVTITCRASQSISSWLAWYQQKPGKAPKLLIYKASSLESGVPSRFSGSGSGTEFTLTISSLQPDDFATYYCQQYNIYPITFGGGTKVEIK"
    n_res = len(heavy) + len(light)

    ab_input = string_to_input(heavy=heavy, light=light)
    batch = {
        k: (v.unsqueeze(0).to(device) if k not in ["single", "pair"] else v.to(device))
        for k, v in ab_input.items()
    }

    # ---------- warmup ----------
    with torch.no_grad():
        model(batch, batch["aatype"])
    sync(device)
    print(f"[warmup] done, seq_len={n_res} residues")

    # ---------- 计时推理 ----------
    latencies = []
    with torch.no_grad():
        for i in range(args.iters):
            t0 = time.perf_counter()
            model(batch, batch["aatype"])
            sync(device)
            latencies.append((time.perf_counter() - t0) * 1000)  # ms

    latencies.sort()
    avg = sum(latencies) / len(latencies)
    print(f"[perf] iters={args.iters} avg={avg:.2f}ms p50={latencies[len(latencies)//2]:.2f}ms "
          f"p95={latencies[int(len(latencies)*0.95)]:.2f}ms min={latencies[0]:.2f}ms max={latencies[-1]:.2f}ms")

    # ---------- 峰值显存 ----------
    peak_mem = peak_mem_mib(device)
    print(f"[mem] peak alloc={peak_mem:.1f} MiB")
    print(f"[mem] nvidia-smi used (after inference)={get_nvidia_smi_mem():.0f} MiB")
    print(f"[mem] device total={total_mem_mib(device):.0f} MiB")

    # ---------- 输出 PDB ----------
    with torch.no_grad():
        output = model(batch, batch["aatype"])
    pdb = output_to_pdb(add_atom37_to_output(output, ab_input["aatype"].to(device)), ab_input)
    with open(args.out, "w") as f:
        f.write(pdb)
    n_atom_lines = sum(1 for line in pdb.splitlines() if line.startswith("ATOM"))
    print(f"[out] wrote {args.out}: {len(pdb)} bytes, {n_atom_lines} ATOM lines")

    # ---------- 汇总 ----------
    print("=" * 60)
    print(f"RESULT seq_len={n_res} load={t_load:.2f}s avg_latency={avg:.2f}ms "
          f"peak_mem={peak_mem:.1f}MiB atoms={n_atom_lines}")


if __name__ == "__main__":
    main()
