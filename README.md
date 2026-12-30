# 数据受限预训练 · LS10 scaling law

给定训练数据量 U 和算力 C，研究模型规模 N、训练长度 LI 和 Decay 频率 A 如何影响集成 NLL。各档主网格均有三个连续深度、三个长度。20M 额外保留 D13。每个组合独立搜索 LR 倍率与峰值 WD。

| 数据量 | 深度 | 非 embedding 参数量（M） | LI | 每轮步数 | 首轮共享更新 | 估计 H100 小时 |
|---|---|---|---|---:|---:|---:|
| [10M](configs/u10/README.md) | 7 / 8 / 9 | 39.40 / 50.92 / 64.81 | 65 / 97 / 129 | 20 | 120,720 | 23 |
| [20M](configs/u20/README.md) | 10 / 11 / 12 / 13 | 81.35 / 100.84 / 123.57 / 149.84 | 65 / 97 / 129 | 40 | 318,720 | 136 |
| [40M](configs/u40/README.md) | 14 / 15 / 16 | 179.95 / 214.18 / 252.84 | 49 / 65 / 97 | 81 | 334,824 | 267 |
| [80M](configs/u80/README.md) | 18 / 19 / 20 | 344.60 / 398.30 / 457.61 | 33 / 49 / 65 | 162 | 571,992 | 848 |

10M、20M、40M 的 A 取 0.40、0.50。相对 `a1c645a`，两档初始 LR 倍率均乘 √2，两档峰值 WD 均除以 √2。80M 保持原网格，A 取 0.30、0.40、0.50。

首轮按表中顺序分别有 12、16、12、12 个单卡任务和 72、96、72、108 个评分点，合计 348 点。上表只按训练 FLOPs 和历史吞吐估算，未计评估、编译、I/O、重算和扩搜。80M 的显存和吞吐尚未在 GPU 上实测。

## 当前训练环境

四档共用 **BF16 混合精度、FlashAttention-3 和静态编译**。每项独占一张 Hopper GPU。多项并发时，每张卡独立训练一个优化器组。模型主干使用 `torch.compile(dynamic=False)`，FA3 外部内核独立调用。每步 240 行，每行 2,048 个预测目标，微批随模型深度变化。

| 数据量 | 深度顺序 | 每卡微批行数 | 每步累积次数 |
|---|---|---|---|
| 10M | 7 / 8 / 9 | 30 / 30 / 30 | 8 / 8 / 8 |
| 20M | 10 / 11 / 12 / 13 | 30 / 30 / 30 / 24 | 8 / 8 / 8 / 10 |
| 40M | 14 / 15 / 16 | 24 / 24 / 24 | 10 / 10 / 10 |
| 80M | 18 / 19 / 20 | 20 / 20 / 12 | 12 / 12 / 20 |

先读[环境安装、预检与故障处理](RUNBOOK.md)。`--check` 只在 CPU 上检查，正式任务在第一步前执行 GPU 自检。10M、20M 首次自检显存不足时可按[预设顺序](RUNBOOK.md)降低微批。每个深度首次通过后锁定，其他错误停止该项。训练数据、预热、LR、WD、Decay 进度、快照与预算规则见[统一配方](configs/README.md)。20M 含评估和启动开销的耗时见[分轮估算](analysis/time20.md)。

## 克隆与分工

原站点负责 10M、20M 的 seed 0 和全部扩展。10M 旧首轮在 GPU 自检时显存不足。微批 30 的旧网格已通过 CPU 预检。新网格需重新预检，GPU 峰值显存待测。新站点按分工认领 40M 或 80M。先核对[站点分工](plans/README.md)，不要重复提交。切换到本版本时使用全新输出目录，禁止复用其他版本的断点、预测、优化器状态及分叉前缀。

```bash
git -c core.autocrlf=false clone --recurse-submodules https://github.com/elycx/Data-Constrained-Pretrainging.git scaling-ls10
cd scaling-ls10
git rev-parse HEAD
git -C upstream rev-parse HEAD
bash run40.sh --plan
bash run80.sh --plan
```

以上命令不提交训练。可用 `--check` 准备并校验数据、环境和模型。选择获分配的一档执行。

| 目标 | 40M | 80M |
|---|---|---|
| 只跑首轮 | `bash run40.sh --first-wave` | `bash run80.sh --first-wave` |
| 自动扩搜直至收敛 | `bash run40.sh` | `bash run80.sh` |
| 已分配的单卡串行首轮 | `bash run40.sh --local --first-wave` | `bash run80.sh --local --first-wave` |

默认使用 Slurm，每个任务一张 H100，最多并发 4 项。控制器前台等待，使用持久会话。完整搜索没有固定小时上限。每档输出写到 `runs/u<U>_s0/`，首轮读 `ensemble.csv`，收敛后读 `winners.csv` 和 `summary.md`。

[运行与恢复](RUNBOOK.md) · [统一配方与表格](configs/README.md) · [研究计划](ROADMAP.md) · [结果分析](analysis/README.md) · [站点交接](AGENTS.md)
