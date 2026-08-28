#!/usr/bin/env python
"""ABodyBuilder3 精度评测脚本（分链对齐，仅输出三项 RMSD）

对 test+valid 集预测（pred/）与真值（true/）PDB 重算 RMSD：
  - rmsd_H：重链单独对齐后的 RMSD
  - rmsd_L：轻链单独对齐后的 RMSD
  - rmsd_cdrh3：重链内 CDRH3 残基的 RMSD

复用官方代码：abodybuilder3.loss.aligned_rmsd.aligned_fv_and_cdrh3_rmsd
用法：
    python eval_accuracy.py [--base output/plddt-loss]
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from abodybuilder3.loss.aligned_rmsd import aligned_fv_and_cdrh3_rmsd

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def parse_pdb_chains(pdb_path: str) -> dict:
    """从 PDB 提取每条链的 backbone 坐标（N,CA,C,O，按残基编号排序）。"""
    chains = {}
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            chain = line[21]
            resseq = int(line[22:26])
            atomname = line[12:16].strip()
            resname = line[17:20].strip()
            if atomname not in ("N", "CA", "C", "O"):
                continue
            if resname not in AA3TO1:
                continue
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            chains.setdefault(chain, {}).setdefault(resseq, {})[atomname] = (x, y, z)

    out = {}
    for chain, residues in chains.items():
        resseqs = sorted(residues.keys())
        n = len(resseqs)
        coords = np.zeros((n, 4, 3), dtype=np.float32)
        for i, rs in enumerate(resseqs):
            for j, an in enumerate(("N", "CA", "C", "O")):
                if an in residues[rs]:
                    coords[i, j] = residues[rs][an]
        out[chain] = {"coords": coords, "resseqs": np.array(resseqs)}
    return out


def region_to_chain_masks(region: list) -> tuple:
    """官方 region 列表按链拆分（H 在前，L 在后，fwl1 为 L 起点）。"""
    n = len(region)
    l_start = next((i for i, r in enumerate(region) if r == "fwl1"), n)
    return region[:l_start], region[l_start:]


def chain_rmsd(coords_t: np.ndarray, coords_p: np.ndarray, mask: np.ndarray) -> float:
    """单链对齐后的 RMSD（复用官方 aligned_fv_and_cdrh3_rmsd）。

    mask 全零 → 返回整链 seq_rmsd；mask 含 CDRH3 → 返回 cdrh3_rmsd。
    """
    out = aligned_fv_and_cdrh3_rmsd(
        coords_truth=torch.from_numpy(coords_t).unsqueeze(0),
        coords_prediction=torch.from_numpy(coords_p).unsqueeze(0),
        sequence_mask=torch.from_numpy(np.ones(len(coords_t), dtype=np.float32)).unsqueeze(0),
        cdrh3_mask=torch.from_numpy(mask.astype(np.float32)).unsqueeze(0),
        batch_average=False,
    )
    if mask.sum() > 0:
        return out["cdrh3_rmsd"].item()
    return out["seq_rmsd"].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="output/plddt-loss")
    parser.add_argument("--max_samples", type=int, default=250)
    args = parser.parse_args()

    base = Path(args.base)
    pred_dir = base / "pred"
    true_dir = base / "true"
    plddt_dir = base / "plddt"

    ids = sorted(p.stem for p in pred_dir.glob("*.pdb"))[: args.max_samples]
    print(f"[data] {len(ids)} samples from {base}")

    results = []
    n_fail = 0
    warns = 0

    for i, sid in enumerate(ids):
        try:
            pdb_true = parse_pdb_chains(str(true_dir / f"{sid}.pdb"))
            pdb_pred = parse_pdb_chains(str(pred_dir / f"{sid}.pdb"))
            heavy = "H" if "H" in pdb_true else sorted(pdb_true.keys())[0]
            light = "L" if "L" in pdb_true else sorted(pdb_true.keys())[-1]

            reg = torch.load(plddt_dir / f"{sid}.pt", weights_only=False)["region"]
            reg_h, reg_l = region_to_chain_masks(reg)

            n_h = min(len(reg_h), pdb_true[heavy]["coords"].shape[0], pdb_pred[heavy]["coords"].shape[0])
            n_l = min(len(reg_l), pdb_true[light]["coords"].shape[0], pdb_pred[light]["coords"].shape[0])
            if n_h <= 0 or n_l <= 0:
                n_fail += 1
                continue

            # H 链单独对齐
            coords_th = pdb_true[heavy]["coords"][:n_h]
            coords_ph = pdb_pred[heavy]["coords"][:n_h]
            rmsd_h = chain_rmsd(coords_th, coords_ph, np.zeros(n_h))

            # L 链单独对齐
            coords_tl = pdb_true[light]["coords"][:n_l]
            coords_pl = pdb_pred[light]["coords"][:n_l]
            rmsd_l = chain_rmsd(coords_tl, coords_pl, np.zeros(n_l))

            # CDRH3：H 链内 region == "cdrh3" 的残基
            cdrh3_mask = np.array([1.0 if r == "cdrh3" else 0.0 for r in reg_h[:n_h]])
            rmsd_cdrh3 = chain_rmsd(coords_th, coords_ph, cdrh3_mask)

            ref_h = np.nan
            ref_l = np.nan
            ref_c3 = np.nan
            results.append({
                "id": sid, "n_res": n_h + n_l,
                "rmsd_h": rmsd_h, "rmsd_l": rmsd_l, "rmsd_cdrh3": rmsd_cdrh3,
            })
        except Exception as e:
            warns += 1
            if warns <= 5:
                print(f"  WARN {sid}: {e}")
            continue

        if (i + 1) % 50 == 0:
            print(f"  processed {i+1}/{len(ids)}")

    # 汇总（仅输出三项 RMSD）
    print("=" * 72)
    print(f"samples_ok={len(results)} failed={n_fail} errors={warns}")
    if results:
        for name, key in [("rmsd_H", "rmsd_h"), ("rmsd_L", "rmsd_l"), ("rmsd_cdrh3", "rmsd_cdrh3")]:
            our = np.array([r[key] for r in results])
            print(f"{name}: mean={our.mean():.4f} p50={np.median(our):.4f} "
                  f"min={our.min():.4f} max={our.max():.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
