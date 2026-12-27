# 基于条件扩散模型的古籍草书（Kuzushiji-MNIST）可控生成与残字修复 Demo

> **作者**：王正弘（学号：`23111520056`） ｜ **课程**：Fudan Diffusion AI4S（Diffusion Demo / Project #1）

本项目面向 **Fudan Diffusion AI4S** 课程的 **Diffusion Demo (Project #1)** 实作任务，基于日本江户古籍草书变体假名数据集 **Kuzushiji-MNIST (KMNIST, $28 \times 28$)**，从零实现了完整的条件高斯扩散模型训练、快速采样与多维控制推理框架。

## 项目核心亮点

- **自研轻量化条件 U-Net (`ConditionalUnet`)**：针对 $28 \times 28$ 古籍单字构建三尺度对称编码—解码网络（$28 \to 14 \to 7 \to 14 \to 28$），在 $7\times 7$ 瓶颈层引入 **4-Head 空间自注意力**增强全局笔画连贯性，并通过 **统一连续条件嵌入 + FiLM 仿射调变**同步支持单类别条件生成、无分类器引导（CFG）与双字形平滑语义插值；主模型仅 **1.92M 参数**（权重文件 `7.3 MB`）。
- **完备的扩散与采样算法**：支持跨步数自适应缩放的 **Linear / Cosine 噪声调度**、**EMA 影子权重平滑**、标准 **DDPM 随机采样** 与 **DDIM 非马尔可夫确定性加速采样**（在 10 步即可实现 **61.4× 推理加速**，同时维持 `99.10%` 条件准确率）。
- **双重可控策略（Control Strategy）**：
  1. **语境控制**：无分类器引导（CFG）强度调节与连续条件嵌入空间笔画拓扑插值；
  2. **空间掩码引导（免训练古籍残字修复）**：基于 **RePaint** 反向重采样投影策略，在无需重新训练模型的情况下，对右半残缺、下半漫漶与随机虫蛀三种古籍破损场景实现高保真字迹补全。
- **客观定量评测体系**：内置独立 KMNIST CNN 评估器（测试集准确率 `96.45%`），自动化评测 **条件准确率（Cond-Acc ↑）**、**特征空间弗雷歇距离（FKD ↓）** 与残字修复识别恢复率。

---

## 目录结构

```text
.
├── pyproject.toml                  # Astral uv 工程配置与依赖声明 (Python 3.12)
├── uv.lock                         # uv 精确锁文件
├── requirements.txt                # 兼容标准 pip / conda 环境的导出依赖清单
├── README.md                       # 项目说明与一键复现指南
├── src/
│   ├── utils.py                    # 设备自动探测 (cuda -> mps -> cpu)、同步计时与可视化工具
│   ├── dataset.py                  # KMNIST 加载（含高速镜像回退）、[-1, 1] 归一化与古籍残损掩码生成
│   ├── model.py                    # ConditionalUnet (28×28)、统一条件嵌入、自注意力与 EMA
│   ├── diffusion.py                # Linear/Cosine 调度、DDPM/DDIM 采样、CFG 与 RePaint 残字修复
│   └── evaluator.py                # 独立 KMNIST 评估 CNN（计算 Cond-Acc 与 FKD 指标）
├── train.py                        # 独立训练入口（自动保存自描述 EMA 权重 .pth）
├── sample.py                       # 独立推理入口（支持 grid / interpolate / inpaint 三模式）
├── run_experiments.py              # 一键复现技术报告全部 4 组实验与 6 张高清图表
├── weights/
│   └── kmnist_ddpm_best.pth        # 【提交物 2】本机自训主力模型权重 (7.3 MB)
├── outputs/
│   ├── figures/                    # 技术报告引用的全部高分辨率实验图表
│   └── metrics.json                # 各组消融、采样与修复实验的完整定量数据
└── report/
    ├── main.tex                    # LaTeX 源码（xelatex + ctex）
    ├── arch_tikz.tex               # ConditionalUnet 矢量架构图源码
    └── Demo_Technical_Report.pdf   # 【提交物 3】最终 PDF 技术报告
```

---

## 环境配置

代码自动兼容 **NVIDIA CUDA**、**Apple Silicon MPS** 与 **CPU** 设备。

### 方式一：使用 Astral `uv`（推荐）
```bash
uv sync
```

### 方式二：使用传统 `pip` / `conda`
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 快速开始（训练与推理）

### 1. 使用已训练权重一键推理验证
无需重新训练，直接加载 `weights/kmnist_ddpm_best.pth`（权重内嵌超参数元数据，脚本自动重建对应网络与调度器）：

```bash
# 模式 A：10 类古籍草书条件生成（DDIM 50步，CFG w=2.0）
uv run python sample.py --weights weights/kmnist_ddpm_best.pth \
  --mode grid --sampler ddim --steps 50 --cfg 2.0 --out outputs/demo_grid.png

# 模式 B：连续条件嵌入空间笔画语义插值（例如 0:お -> 6:ま）
uv run python sample.py --weights weights/kmnist_ddpm_best.pth \
  --mode interpolate --cls_a 0 --cls_b 6 --out outputs/demo_interp.png

# 模式 C：古籍随机虫蛀残字扩散修复（支持 right_half / bottom_half / wormhole / center_box）
uv run python sample.py --weights weights/kmnist_ddpm_best.pth \
  --mode inpaint --mask_type wormhole --resample_steps 3 --out outputs/demo_inpaint.png
```
*(若使用 `pip` 虚拟环境，将上述命令中的 `uv run python` 替换为 `python` 即可。)*

### 2. 从零训练主模型
首次运行将自动下载 KMNIST 数据集至 `./data/`（内置高速镜像与官方源自动回退）：
```bash
uv run python train.py \
  --epochs 25 --batch_size 128 --lr 3e-4 \
  --timesteps 500 --schedule cosine --n_feat 64 --p_uncond 0.1 \
  --save_path weights/kmnist_ddpm_best.pth
```

### 3. 一键复现技术报告全部实验与图表
```bash
uv run python run_experiments.py --main_epochs 25 --ablation_epochs 10 --lr 3e-4
```
若已存在 `weights/kmnist_ddpm_best.pth` 与快照缓存，可附加 `--skip_main_train --resume_ablations` 跳过重复训练。

---

## 核心实验结果速览（Apple M3 Max, MPS）

| 实验模块 | 核心配置 | 关键定量指标 |
| :--- | :--- | :--- |
| **主模型（Exp 1）** | Cosine, $T=500$, $C=64$ (1.92M), 25 Ep | 终轮 MSE Loss `0.06454`；DDIM-50 ($w=0.5$) 达 `FKD = 1.258`、`Cond-Acc = 97.90%`；($w=2.0$) 达 `Cond-Acc = 99.70%` |
| **超参数消融（Exp 2）** | Linear vs Cosine, $T \in \{200,500,1000\}$, $C \in \{32,64,128\}$ | 相同 10 轮预算下 `Cosine + T=500 + C=64` 取得全局最低 `FKD = 2.280`，显著优于 `Linear (2.574)` 与 `C=32 (3.085)` |
| **采样器对比（Exp 3）** | DDPM-500 vs DDIM-{100, 50, 20, 10, 5} | `DDIM-50` 较 `DDPM-500` 提速 **12.0×** 且 FKD 更优（`2.737` vs `3.054`）；`DDIM-10` 实现 **61.4×** 加速并保持 `99.10%` 准确率 |
| **CFG 控制（Exp 4A）** | $w \in \{0.0, 0.5, 1.0, 2.0, 4.0, 6.0\}$ | 清晰呈现保真度—多样性权衡：$w=0.0$ 时 `FKD = 0.947`、`Acc = 91.50%`；$w=1.0$ 兼顾 `Acc = 99.10%` 与 `FKD = 1.838` |
| **古籍残字修复（Exp 4C）** | RePaint ($U=3$)：右半残缺 / 下半漫漶 / 虫蛀 | 条件引导修复将受损字识别率分别从 `55% / 51% / 75%` 恢复至 **`97% / 95% / 96%`** |

### 视觉效果预览

**1. 主模型训练收敛动态与 10 类古籍草书演进（Exp 1）**

![主模型训练动态与古籍字形演进](outputs/figures/fig1_training_dynamics.png)

**2. 免训练 RePaint 古籍残损字迹修复效果对比（Exp 4C：右半残缺 / 下半漫漶 / 随机虫蛀）**

![RePaint 古籍残损字迹扩散修复](outputs/figures/fig6_inpainting_restoration.png)

详细数学推导、架构设计与完整实验分析请参阅技术报告 [`report/Demo_Technical_Report.pdf`](report/Demo_Technical_Report.pdf)。
