# ABodyBuilder3 SDAA 适配指南

将 Exscientia [ABodyBuilder3](https://github.com/Exscientia/ABodyBuilder3)（抗体 Fv 结构预测模型）适配到太初 **SDAA** 平台（龙芯 LoongArch64）的**完整操作指南**。

适配结果：单样本性能测试通过、数据集精度评测通过（对标官方基准，偏差 < 0.14 Å）。

---

## 1. 环境要求

| 项目         | 要求                                                                                                       |
| ---------- | -------------------------------------------------------------------------------------------------------- |
| 硬件         | 太初 SDAA 卡（本指南验证于 32 卡节点）                                                                                 |
| 操作系统       | Loongnix Server 23.1（loongarch64）                                                                        |
| 容器镜像       | `jfrog.tecorigin.net/tecotp-docker/release/loongnixserver23.1/loongarch64/pytorch:3.2.0-torch_sdaa3.2.0` |
| 容器内 Python | 3.11（`/usr/bin/python3.11`）                                                                              |
| 磁盘         | 数据约 200MB（test+valid 子集），openmm 编译需额外 5GB                                                                |

> ⚠️ 龙芯无 conda，全部依赖用 `dnf`（系统包）+ `pip`（Python 包）安装。

---

## 2. 环境搭建

### 2.1 启动容器

```bash
docker run -itd --name abb3-sdaa \
    --device=/dev/tcaicard0 \
    -v /data/application/xuqiang:/data/application/xuqiang \
    jfrog.tecorigin.net/tecotp-docker/release/loongnixserver23.1/loongarch64/pytorch:3.2.0-torch_sdaa3.2.0 \
    bash

docker exec -it abb3-sdaa bash
```

### 2.2 验证 SDAA 可用

```bash
export LD_LIBRARY_PATH=/opt/tecoai/lib64:$LD_LIBRARY_PATH
/usr/bin/python3.11 -c "import torch, torch.sdaa; print(torch.__version__, torch.sdaa.device_count())"
# 预期：2.7.1 32
```

> ⚠️ **必须**设置 `LD_LIBRARY_PATH=/opt/tecoai/lib64`，否则 `import torch` 报 `Failed to load the backend extension: torch_sdaa`。

### 2.3 安装 Python 依赖

```bash
# 系统工具（swig 用于 openmm 编译）
dnf install -y swig python3-devel doxygen

# Python 依赖
/usr/bin/python3.11 -m pip install cython setuptools
/usr/bin/python3.11 -m pip install lightning pandas einops loguru ml_collections dm-tree typer
```

### 2.4 编译安装 openmm（源码编译，龙芯无 conda 包）

> openmm **8.2.0 起官方支持 LoongArch**（PR #4467，2024-03 合并）。8.1.x 的 `vectorize.h` 是 SSE fallback，龙芯编译报 `smmintrin.h` 缺失。**用 8.5.2**。

```bash
cd /data/application/xuqiang
# 龙芯无法直连 GitHub 时，从 x86 机器中转源码包
git clone --depth 1 --branch 8.5.2 https://github.com/openmm/openmm.git openmm-src

cd openmm-src && mkdir -p build && cd build
cmake .. \
  -DCMAKE_INSTALL_PREFIX=/opt/openmm \
  -DPYTHON_EXECUTABLE=/usr/bin/python3.11 \
  -DOPENMM_BUILD_CUDA_LIBRARIES=OFF \
  -DOPENMM_BUILD_OPENCL_LIBRARIES=OFF \
  -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF \
  -DOPENMM_BUILD_PYTHON_WRAPPERS=ON

make -j$(nproc)      # 128 核约几分钟
make install
make PythonInstall

# 验证（官方手册验证命令）
/usr/bin/python3.11 -m openmm.testInstallation
# 预期：Reference + CPU 双平台，力计算一致
```

### 2.5 安装 pdbfixer

```bash
/usr/bin/python3.11 -m pip install pdbfixer
# 验证
/usr/bin/python3.11 -c "import openmm, pdbfixer; print(openmm.__version__)"
```

---

## 3. 代码与数据准备

### 3.1 拉取代码（adapt/sdaa 分支）

```bash
cd /data/application/xuqiang
git clone <ABodyBuilder3 仓库> abodybuilder3
cd abodybuilder3 && git checkout adapt/sdaa
```

### 3.2 模型权重

```bash
# 放到
#   output/plddt-loss/best_second_stage.ckpt   （约 83MB）
```

### 3.3 评测数据（可选：仅复现本文档评测结果时需要）

如需复现精度/性能数据，需要官方 **test+valid 250 样本**的特征文件，目录结构如下：

```
data/
├── split.csv
├── filters.csv
├── structures/
│   ├── structures/*.pt          # 250 个特征文件（.pt）
│   ├── success_df.csv
│   └── summary_df.csv
└── pdbs/                        # pdbs.json 等（dataloader 辅助）
```

> 不使用官方数据集、直接预测自己的抗体序列时，参考 `benchmark_single.py` 的输入构造方式（`string_to_input`）替换序列即可。

---

## 4. 适配修改（共 5 处，均带 `[sdaa-adapt]` 标记）

### 4.1 `src/abodybuilder3/stages/inference.py`

| # | 位置                    | 修改                                                   | 原因                                                         |
| - | --------------------- | ---------------------------------------------------- | ---------------------------------------------------------- |
| ① | 文件头 import 区          | `torch.serialization.add_safe_globals([ConfigDict])` | PyTorch 2.6+ `weights_only=True` 拦 ckpt 内 ConfigDict       |
| ② | 模型加载                  | `load_from_checkpoint(ckpt, map_location="cpu")`     | 无 CUDA 环境兼容                                                |
| ③ | 设备选择                  | 优先 `torch.sdaa.is_available()` → `sdaa:0`            | SDAA 接入                                                    |
| ④ | 设备日志                  | `device.startswith("sdaa")` 时打印设备名                   | 可观测性                                                       |
| ⑤ | `atom14_to_atom37` 传参 | numpy → **torch tensor**（算完转回 numpy）                 | **通用 bug 修复**：numpy ≥1.24 对 2D 索引数组报 `inhomogeneous shape` |

### 4.2 `sdaa/test/benchmark_single.py`（新增，SDAA 版）

- 设备探测优先 `torch.sdaa`
- `synchronize` / `max_memory_allocated` 按设备分发
- `nvidia-smi` 不可用自动降级
- ConfigDict 白名单 + `map_location="cpu"`

### 4.3 无需改动的部分

- `cleanup.py`（pdbfixer）：**恢复原版**（openmm 编译安装后 import 即可，不做 try/except 绕过）
- 其余原版代码零改动

---

## 5. 运行测试

所有运行脚本内置环境变量，直接执行：

```bash
# ① 单样本性能 + 峰值显存（规范第一步）
docker exec -it abb3-sdaa bash /data/application/xuqiang/abodybuilder3/sdaa/test/run_benchmark_single.sh
# 预期：avg≈776ms，peak≈232MiB，输出 PDB 3407 ATOM（pdbfixer 完整清理）

# ② 数据集推理（250 样本，约 18 分钟）
docker exec -it abb3-sdaa bash /data/application/xuqiang/abodybuilder3/sdaa/test/run_inference.sh
# 产出 output/plddt-loss/{true,pred,plddt,pred_unfixed}/

# ③ 精度评测（输出 rmsd_H/rmsd_L/rmsd_cdrh3）
docker exec -it abb3-sdaa bash /data/application/xuqiang/abodybuilder3/sdaa/test/run_eval_accuracy.sh
# 预期：samples_ok=250，rmsd_H≈1.21 / rmsd_L≈0.70 / rmsd_cdrh3≈2.69
```



---



---

## 6. 适配结果

### 6.1 性能（单样本，6yio 序列 229 残基，20 iter）

| 指标            | SDAA（龙芯）           | CUDA（A100, taichu04） |
| ------------- | ------------------ | -------------------- |
| 平均推理延迟        | **775.69 ms**      | ~93.5 ms             |
| p50 / p95     | 775.01 / 782.44 ms | —                    |
| 峰值显存（torch 侧） | **232.6 MiB**      | ~183 MiB             |

> SDAA 单卡 vs A100 约 8.3×，符合硬件代差预期。

### 6.2 精度（250 样本，分链对齐 RMSD，复用官方 aligned_rmsd）

| 指标         | SDAA 我们 | 官方基准   | 偏差 (mean) |
| ---------- | ------- | ------ | --------- |
| rmsd_H     | 1.2102  | 1.2074 | 0.044 Å   |
| rmsd_L     | 0.7045  | 0.7080 | 0.030 Å   |
| rmsd_cdrh3 | 2.6922  | 2.6982 | 0.136 Å   |

**结论**：适配精度无损。

---

## 7. 常见问题（FAQ）

| 现象                                         | 原因                               | 解决                                                          |
| ------------------------------------------ | -------------------------------- | ----------------------------------------------------------- |
| `import torch` 报 Failed to load torch_sdaa | 缺 `LD_LIBRARY_PATH`              | `export LD_LIBRARY_PATH=/opt/tecoai/lib64:$LD_LIBRARY_PATH` |
| `import lightning` 段错误                     | 预装 scipy 损坏（C 扩展段错误）             | `pip install --force-reinstall scipy`                       |
| ckpt 加载报 `Unsupported global: ConfigDict`  | torch 2.6+ `weights_only`        | 脚本已加 `add_safe_globals([ConfigDict])`                       |
| `atom14_to_atom37` 报 `inhomogeneous shape` | numpy ≥1.24 高级索引行为变更             | 用 torch tensor 索引（已修）                                       |
| openmm 编译报 `smmintrin.h` 缺失                | 8.1.x 无龙芯支持                      | 用 8.2.0+（推荐 8.5.2）                                          |
| openmm 在 CUDA 上 inference 慢（12s/样本）        | pdbfixer 默认用 CUDA 平台，小系统 GPU 开销大 | `export OPENMM_DEFAULT_PLATFORM=CPU`                        |
| 14（CUDA）import openmm 报 `GLIBCXX_3.4.26`   | libstdc++ 版本老                    | `conda install libstdcxx-ng` 或 `LD_PRELOAD` 指定新版            |

---

## 8. 目录结构

```
abodybuilder3/
├── src/...                        # 原版代码（仅 inference.py 有 5 处适配修改）
├── output/plddt-loss/             # 权重 + 推理产物 + 官方 evaluate.csv
├── data/structures/structures/    # 250 个评测样本
└── sdaa/                          # 适配隔离目录（规范要求）
    ├── SDAA_ADAPTATION.md         # 本文档
    ├── patches/                   # 补丁归档（可选）
    └── test/
        ├── benchmark_single.py    # 单样本性能（SDAA 版）
        ├── run_benchmark_single.sh
        ├── run_inference.sh       # 数据集推理入口
        ├── eval_accuracy.py       # 精度评测
        └── run_eval_accuracy.sh
```
