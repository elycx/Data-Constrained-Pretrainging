# 数据受限预训练 · 单轨迹 scaling law

## 40M 独立站点

本分支提供 [40M 运行手册和配置](configs/u40/README.md)。已克隆本分支时，运行 `bash run40.sh` 启动完整的 Slurm 搜索。只要首轮用 `bash run40.sh --first-wave`。只查看配置用 `bash run40.sh --plan`，只做环境和数据预检用 `bash run40.sh --check`。请先确认有独占的 40M 分工及 GPU 预算。首轮取 D14、D15、D16，A=0.30、0.40、0.50，估计约 360 H100 小时，自动扩搜会继续消耗计算资源。

[首轮 108 点](configs/u40/initial_points.csv) · [首批任务](configs/u40/first_wave.csv) · [各组预算和日程](configs/u40/cells.csv) · [一键脚本](run40.sh)

## 原站点的 20M 和 30M

这里维护 M=1、LS=10 的超参搜索和 20M 窗口替换实验。目标是在给定数据量和训练算力时，比较模型规模、训练长度和 Decay 频率对集成 NLL 的影响。

**交接状态**　原站点已认领 20M、30M 的全部 seed 0 搜索及其自适应扩展，也负责窗口实验。克隆仓库不会提交训练。新站点可先做预检和历史分析，分配新 seed 或正式移交整个深度后再训练。跨站点没有共享调度器。

| 入口 | 用途 |
|---|---|
| [新 agent 操作手册](RUNBOOK.md) | 安装、数据、分工、Slurm、续跑、结果汇总 |
| [研究计划](ROADMAP.md) | 选点规则、留出、预算、后续验证 |
| [首轮配置](configs/initial_points.csv) · [任务组](configs/first_wave.csv) · [设计依据](configs/README.md) | 216 个评分点、24 个任务组、168 条最长路径 |
| [统一配方](src/training_recipe.py) · [离线回归](src/check.py) | 调度、整批数据、算力、快照、搜索和去重 |
| [历史分析](analysis/README.md) · [备选设计](plans/README.md) | 旧测量、拟合、图表和后续候选范围 |
| [原主分支归档](https://github.com/elycx/Data-Constrained-Pretrainging/tree/archive/pre-ls10) | 清理前的完整脚本、日志、报告和复现记录 |

## 五分钟内可做的检查

```bash
git -c core.autocrlf=false clone -b experiments/u40 --recurse-submodules https://github.com/elycx/Data-Constrained-Pretrainging.git
cd Data-Constrained-Pretrainging
python -B src/check.py
python -B src/ls10.py plan --u 20
python -B src/ls10.py plan --u 30
```

离线检查只需 Python 3.11+ 标准库和固定的 [作者子模块](https://github.com/qlabs-eng/data-constrained-scaling/tree/43e3588795c96b161909f09e56b87316f1579770)。无需数据或 GPU。训练使用 Linux、Python 3.12、单卡 H100。不要用 Python 的优化模式禁用断言。

## 当前实验

| 名义 U | 非 embedding 参数量 N（百万） | 完整步数/轮 | 首轮共享后更新数 |
|---|---|---:|---:|
| 20M | 100.84、123.57、149.84 | 40 | 310,080 |
| 30M | 123.57、149.84、179.95 | 61 | 408,660 |

LS10 固定 q=1、M=1、初始 Stable 10 轮。LI 取 65、97、129，20M 的 A 取 0.30、0.40、0.50。30M 已暂停，保留 A=0.30、0.40、0.60 的原配置和断点。每个组合的学习率倍率和峰值 WD 从 2×2 网格开始，由 dev NLL 决定后续点。20M 窗口实验单独运行，保留其原定动量和实验设计。

- 每步 240 行 × 2,048 目标。每轮 S = floor(U / 491520)，截掉尾批，另取一个 token 作为最后一个标签。
- 预热 200 步，LR 和 WD 倍率均为 step/200。Stable 两个倍率都为 1。零 WD 参数组保持零。
- 每个 Decay 轮从 j=1 数到 S，f=j/S，LR 倍率 1−0.92f，WD 倍率 0.70+0.30f。中途截停保持分母 S。
- LS10 预热和初始 Stable 的 Muon 动量为 0.95，进入 interval 后为 0.97。预热后每个完整轮末保存校准集和验证集的 FP32 逐 token 预测，分别有 75、107、139 个候选快照。
- 单轨迹名义算力 C = 6NU × 更新数 / S，包含预热，不另加 attention。独立模型按轨迹相加，共享前缀在物理训练成本中只计一次。

历史标记 `paper-v1` 曾对应多个版本。当前配方的 SHA256 为 `e42566cdb94c50e4c92268943fe55699c011f4b559d56ef4648b5afa3655da4c`。不要把旧断点、测量、预算或模型前缀标为新实验。
