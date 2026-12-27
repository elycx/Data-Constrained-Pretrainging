# 数据受限预训练 · LS10 scaling law

给定训练数据量 U 和算力 C，研究模型规模 N、训练长度 LI 和 Decay 频率 A 如何影响集成 NLL。每档有三个连续深度、三个长度、三个 A。每个组合独立搜索 LR 倍率与峰值 WD。

| 数据量 | 深度 | 非 embedding 参数量（M） | LI | 每轮步数 | 首轮共享更新 | 估计 H100 小时 |
|---|---|---|---|---:|---:|---:|
| [10M](configs/u10/README.md) | 7 / 8 / 9 | 39.40 / 50.92 / 64.81 | 65 / 97 / 129 | 20 | 156,240 | 30 |
| [20M](configs/u20/README.md) | 11 / 12 / 13 | 100.84 / 123.57 / 149.84 | 65 / 97 / 129 | 40 | 310,080 | 145 |
| [40M](configs/u40/README.md) | 14 / 15 / 16 | 179.95 / 214.18 / 252.84 | 49 / 65 / 97 | 81 | 450,492 | 360 |
| [80M](configs/u80/README.md) | 20 / 21 / 22 | 457.61 / 522.81 / 594.20 | 49 / 65 / 97 | 162 | 898,584 | 1,747 |

A 均为 0.30、0.40、0.50。每档首轮 12 个单卡任务、108 个评分点。上表只按训练 FLOPs 和历史吞吐估算，未计评估、编译、I/O、重算和扩搜。80M 的显存和吞吐尚未在 GPU 上实测。

## 克隆与分工

原站点负责 10M、20M 的 seed 0 和全部扩展。新站点分别认领 40M 或 80M。训练前确认分工和预算，不重复启动同一档。运行中的站点保持原提交和目录，新代码使用独立目录。

```bash
git -c core.autocrlf=false clone --recurse-submodules https://github.com/elycx/Data-Constrained-Pretrainging.git scaling-ls10
cd scaling-ls10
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
