# SDAA 适配说明（ABodyBuilder3）

本文件记录 Exscientia [ABodyBuilder3](https://github.com/Exscientia/ABodyBuilder3)（抗体 Fv 结构预测模型）从 NVIDIA CUDA 迁移到 Teco SDAA 加速卡的适配过程：环境、改动、配置、结果。

---

## 1. 适配环境

| 项目         | 版本/位置                                                 |
| ---------- | ----------------------------------------------------- |
| 硬件         | 太初 SDAA 卡 × 32（`device_count()==32`，`/dev/tcaicard0`） |
| 操作系统       | Loongnix Server 23.1（loongarch64）                     |
| PyTorch    | 2.7.1                                                 |
| Torch-SDAA | 3.2.0                                                 |
| Python     | 3.11（`/usr/bin/python3.11`，龙芯无 conda）                 |
| openmm     | 8.5.2 源码编译（`/opt/openmm`，龙芯无 conda 包）                 |
| pdbfixer   | 1.12.0（pip）                                           |
| CUDA 基线    | 4×NVIDIA A100-PCIE-40GB                               |

> 关键事实：Teco 的 PyTorch 构建里 `torch.cuda` **存在但 `is_available()==False`**，真正的加速器由  
> `torch.sdaa` 暴露（`is_available()==True`）。因此原代码里所有 `torch.cuda.is_available()` 判断  
> 在 SDAA 上都会错误地落到 CPU——所有设备选择必须显式探测 `torch.sdaa`（见第 2 节）。

---

## 2. 适配策略

ABodyBuilder3 推理链路为标准 PyTorch 算子，适配只做了一件事：让设备选择支持 sdaa。

`inference.py` 及 `sdaa/test/` 各脚本中，设备判断按 **sdaa → cuda → cpu** 顺序探测：

- 优先 `torch.sdaa.is_available()` → `sdaa:0`（需先 `hasattr(torch, "sdaa")` 保护，普通 PyTorch 无此模块）
- 其次 `torch.cuda.is_available()` → `cuda`
- 兜底 `cpu`

该判断在 `inference.py` 和各个脚本中**各自实现**（代码重复，未抽公共模块）；计时同步、峰值显存统计同样在各脚本内按设备类型分支。

---

## 3. 改动清单

### 3.1 新增文件

| 文件                               | 用途                                                |
| -------------------------------- | ------------------------------------------------- |
| `sdaa/test/benchmark_single.py`  | 单样本推理性能 + 峰值显存测试                                  |
| `sdaa/test/benchmark_dataset.py` | 数据集推理性能统计（250 样本）                                 |
| `sdaa/test/eval_accuracy.py`     | 数据集精度评测（复用官方 `aligned_rmsd.py`，对标官方 evaluate.csv） |
| `sdaa/test/run_*.sh`             | 各脚本运行入口（内置环境变量）                                   |
| `sdaa/SDAA_ADAPTATION.md`        | 本文档                                               |

### 3.2 修改文件（官方推理脚本）

`src/abodybuilder3/stages/inference.py`，共 5 处修改，均带 `[sdaa-adapt]` 或 `[upstream]` 标记：

| # | 位置                    | 修改                                                   | 类型                                                                      |
| - | --------------------- | ---------------------------------------------------- | ----------------------------------------------------------------------- |
| ① | import 区              | `torch.serialization.add_safe_globals([ConfigDict])` | `[upstream]` 通用兼容（PyTorch 2.6+ `weights_only=True` 拦 ckpt 内 ConfigDict） |
| ② | 模型加载                  | `load_from_checkpoint(ckpt, map_location="cpu")`     | `[upstream]` 通用兼容（无 CUDA 环境）                                            |
| ③ | 设备选择                  | 优先 `torch.sdaa.is_available()` → `sdaa:0`            | `[sdaa-adapt]` 平台适配                                                     |
| ④ | 设备日志                  | `device.startswith("sdaa")` 时打印设备名                   | `[sdaa-adapt]` 可观测性                                                     |
| ⑤ | `atom14_to_atom37` 传参 | numpy → **torch tensor**（算完转回 numpy）                 | `[upstream]` 通用 bugfix（numpy≥1.24 对 2D 索引数组报 `inhomogeneous shape`）     |

> `[upstream]` 类修改为平台无关的通用修复，建议单独提交并可回馈上游；`[sdaa-adapt]` 为平台适配本体。

### 3.3 无需改动的部分

- `cleanup.py`（pdbfixer）：openmm 8.5.2 源码编译成功后保持**原版**（不做 try/except 绕过）
- 其余原仓代码零改动

---

## 数据与权重（不随仓库提交）

仓库仅含代码与适配文档，**不含数据集与模型权重**，clone 后需自行下载：

| 项                                          | 用途                           | 大小     | 来源                                                              |
| ------------------------------------------ | ---------------------------- | ------ | --------------------------------------------------------------- |
| `output/plddt-loss/best_second_stage.ckpt` | 推理权重（基础版 ABB3，plddt 损失训练）    | ~83MB  | Zenodo 记录 11354577 → `output.tar.gz`（440.8MB，推理只需此包）            |
| `data/structures/structures/*.pt`          | 评测数据（官方 test+valid 250 样本特征） | ~200MB | Zenodo 记录 11354577 → `data.tar.gz`（3.0GB 全量，评测仅用 test+valid 子集） |

> `data/split.csv`、`data/filters.csv` 随代码仓库提交，无需单独下载。  
> 官方 `data/pdbs/`（PDB code 列表）仅用于训练数据生成管线（`stages/data/generate_data.py`），推理与评测链路不依赖。

下载后放置：

```bash
# 权重
<repo>/output/plddt-loss/best_second_stage.ckpt
# 评测数据（仅复现精度/性能时需要）
<repo>/data/structures/structures/*.pt
```

> 仅做单条序列预测（见下）只需权重，不需要评测数据。

### 推理输入说明

官方 `inference.py` 的输入是**预计算的特征文件**（`data/structures/structures/*.pt`），每个 `.pt` 为一个  
抗体样本的特征字典：`aatype`（残基类型）、`is_heavy`（重/轻链标记）、`residue_index`（残基索引）、  
`atom14_gt_positions`（原子14 坐标）、`residx_atom37_to_atom14` 等。特征由官方数据管线从 PDB 生成，  
评测用的 test+valid 250 样本见上文来源。

**用自己的序列跑推理不需要特征文件**：官方 API `string_to_input(heavy, light)` 直接把 VH/VL 两条  
氨基酸单字母序列转成模型输入（`aatype` / `is_heavy` / `residue_index` / `single` / `pair`），  
流程与官方 example.ipynb 一致：`string_to_input` → `LitABB3.load_from_checkpoint` → `model()` → `output_to_pdb`。

---

## 4. 运行前必须修改的配置

以下为 SDAA 环境运行必需项，均已在 run\_*.sh 内置：

```bash
# ① 动态库路径（缺 tecoai 则 import torch 报 Failed to load the backend extension: torch_sdaa；
#    缺 openmm 则 pdbfixer 清理失败）
export LD_LIBRARY_PATH=/opt/openmm/lib:/opt/tecoai/lib64:$LD_LIBRARY_PATH

# ② 源码布局导入路径（src/ 布局，未 pip install -e 时必需）
export PYTHONPATH=<repo>/src:$PYTHONPATH
```

> ⚠️ **scipy 修复**：龙芯环境预装 scipy 1.14.0 的 C 扩展损坏（`_ccallback` 加载即段错误，  
> 连累 lightning→torchmetrics→scipy 导入链），需 `pip install --force-reinstall scipy`。  
> 修复后 `import lightning` 正常。

### openmm 安装（龙芯 loongarch64 需源码编译）

openmm 用于 pdbfixer 对预测 PDB 做清理（补缺失原子 + 加氢）。**龙芯无 conda 包，且 8.1.x 的
`vectorize.h` 为 SSE fallback 编译报 `smmintrin.h` 缺失**——8.2.0 起官方支持 LoongArch（PR #4467），
用 8.5.2 源码编译：

```bash
# 系统工具（swig 用于编译 openmm Python 包装）
dnf install -y swig python3-devel doxygen

# 源码（龙芯无法直连 GitHub 时从 x86 机器中转）
git clone --depth 1 --branch 8.5.2 https://github.com/openmm/openmm.git openmm-src
cd openmm-src && mkdir -p build && cd build

cmake .. \
  -DCMAKE_INSTALL_PREFIX=/opt/openmm \
  -DPYTHON_EXECUTABLE=/usr/bin/python3.11 \
  -DOPENMM_BUILD_CUDA_LIBRARIES=OFF \
  -DOPENMM_BUILD_OPENCL_LIBRARIES=OFF \
  -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF \
  -DOPENMM_BUILD_PYTHON_WRAPPERS=ON

make -j$(nproc)
make install
make PythonInstall

# 验证（Reference + CPU 双平台，力一致性约 6e-06）
/usr/bin/python3.11 -m openmm.testInstallation

# pdbfixer
/usr/bin/python3.11 -m pip install pdbfixer
```

> 不装 openmm/pdbfixer 也能跑通推理主体（`pred_unfixed/` 输出不受影响），仅 `pred/` 的
> pdbfixer 清理步骤会降级跳过。

---

## 5. 算子缺口与兼容性修复（实测发现）

ABodyBuilder3 推理全程为标准 torch 算子，**未发现 SDAA 算子 dtype 覆盖缺口**。实测遇到的唯一兼容性问题为通用 bugfix：

| 文件                    | 原代码                           | 问题                                                                             | 修复                                            |
| --------------------- | ----------------------------- | ------------------------------------------------------------------------------ | --------------------------------------------- |
| `stages/inference.py` | `atom14_to_atom37` 传 numpy 数组 | numpy≥1.24 对 2D 索引数组（`data[:, inds, :]`，inds 形状 (N,37)）报 `inhomogeneous shape` | 改用 torch tensor 索引，算完转回 numpy（CUDA/SDAA 语义等价） |

> **fp16/bf16 推理路径风险**：`openfold/model/primitives.py`（LayerNorm/softmax）与  
> `structure_module.py` 中存在 `torch.cuda.amp.autocast(enabled=False)`（bf16 输入时触发）。  
> 当前适配以 **fp32 推理验证**（未触发该路径）；若后续切 bf16/fp16 推理，需将设备串动态化  
> （`torch.autocast(device_type, enabled=False)`），列为已知限制（第 6 节）。

---

## 6. 已知限制与风险

1. **fp16/bf16 推理未验证**：`primitives.py` / `structure_module.py` 的 `torch.cuda.amp.autocast` 在  
   bf16 输入下会被触发，SDAA 上行为未实测（当前 fp32 验证通过）。切半精度前需动态化 autocast 设备串。
2. **train.py / finetune.py 尚未适配**：`pl.Trainer(accelerator="gpu")` 与 `torch.cuda.device_count()` 在 SDAA 上不可用。
3. **openmm 依赖龙芯源码编译**：8.1.x 的 `vectorize.h` 为 SSE fallback 编译报 `smmintrin.h` 缺失，  
   必须 8.2.0+（推荐 8.5.2，官方 PR #4467 支持 LoongArch）。
4. **性能差距**：SDAA 单卡推理约 8.3× 慢于 A100（见第 7 节）。
5. **`torch.cuda` 伪可用**：Teco PyTorch 构建中 `torch.cuda` 存在但不可用，任何新增代码若直接调  
   `torch.cuda.*` 会静默落 CPU——按第 2 节约定走统一分发模式。

---

## 7. 精度与性能

> 测试配置：6yio 序列（229 残基）；CUDA 基线为 4×A100-40GB。

### 7.1 精度（250 样本，分链对齐 RMSD）

> 官方 `inference.py` 只输出 PDB 与 pLDDT，不计算 RMSD。下表 RMSD 由 `sdaa/test/eval_accuracy.py`  
> 计算（复用官方 `loss/aligned_rmsd.py` 的 `aligned_fv_and_cdrh3_rmsd` 函数），对标官方 evaluate.csv。



| 指标         | SDAA 实测 | 官方基准   | 绝对偏差    |
| ---------- | ------- | ------ | ------- |
| rmsd_H     | 1.2102  | 1.2074 | 0.044 Å |
| rmsd_L     | 0.7045  | 0.7080 | 0.030 Å |
| rmsd_cdrh3 | 2.6922  | 2.6982 | 0.136 Å |

三项指标偏差均 <0.14 Å。

### 7.2 性能（单样本，20 iter）

| 指标            | SDAA（龙芯）           | CUDA（A100） | 比    |
| ------------- | ------------------ | ---------- | ---- |
| 平均推理延迟        | 775.69 ms          | ~93.5 ms   | 8.3× |
| p50 / p95     | 775.01 / 782.44 ms | —          | —    |
| 峰值显存（torch 侧） | 232.6 MiB          | ~183 MiB   | 1.3× |

---

## 附：验证记录

**环境验证（实测记录）**

- `torch.sdaa` 正确识别（32 卡，`get_device_name()=/dev/tcaicard0`）；
- openmm 8.5.2 `testInstallation` 通过（Reference + CPU 双平台，力一致性 6.28e-06）；
- pdbfixer 1.12.0 清理生效（PDB 输出 3407 ATOM 行 vs 绕过版 1717 ATOM，补齐原子+加氢证据）。

**适配命令**

```bash
# ① 官方推理脚本（<repo> 为仓库根目录）
export LD_LIBRARY_PATH=/opt/openmm/lib:/opt/tecoai/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=<repo>/src:$PYTHONPATH
cd <repo>
/usr/bin/python3.11 src/abodybuilder3/stages/inference.py --model plddt --output-dir output
# 产出 <repo>/output/plddt-loss/{true,pred,plddt,pred_unfixed}/，250 样本约 18 分钟

# ② 单样本性能 + 峰值显存
bash <repo>/sdaa/test/run_benchmark_single.sh
# 预期：avg≈775ms，peak≈232MiB

# ③ 精度评测（对标官方 evaluate.csv）
bash <repo>/sdaa/test/run_eval_accuracy.sh
# 预期：samples_ok=250，rmsd_H≈1.21 / rmsd_L≈0.70 / rmsd_cdrh3≈2.69
```
