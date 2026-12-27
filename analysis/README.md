# 旧测量与可复算分析

这些文件记录了选择本轮设计的依据。历史训练的数据截断、计费、动量、快照数和 WD 可能不同。同一模型的多个截点有共享前缀。不能把历史测量重新标为新版对照，也不能当作多个随机种子。

## 先看这三项

- [117 条训练记录的联合回归](joint/README.md) 包含 13 个局部网格、超参曲面、留出和边界分析。历史基准上，10M 到 30M 的局部最优 eLR 从 0.767 降至 0.181，峰值 WD 从 2.142 降至 1.019。去掉 5M 后的外推误差更低，需在新调度下复核。[论文公式比较](baron_compare/comparison.csv)
- [Initial Stable 长度证据](ls_review/README.md) 区分固定算力、固定总长度和固定 LI。LS=10 没有等条件下已确认的最优性。[补测轨迹](m1_cross/runs_144.csv) · [历史完成度](m1_cross/settings_31_20261227_1529.csv)
- [分段边际收益](segment_gain/README.md) 比较共享前缀下重置与独立轨迹。单次结果不足以外推到多个连续段。[频率 q 的配对](q_history/README.md) · [单轨迹与论文复现对照](loss_forecast/README.md)

![五变量局部最优与历史趋势](joint/five_axes.png)

## 历史表格索引

| 主题 | 文件 |
|---|---|
| 10M 的 eLR、WD 和区间长度 | [先导分析](elr_wd_pilot/analysis/summary.md) · [每个区间](elr_wd_pilot/analysis/intervals.csv) |
| M=1 原始批次 | [首批](m1_first38/ensemble.csv) · [第二批](m1_next54/ensemble.csv) · [大 U](m1_large_u/ensemble.csv) |
| 调度分配和 A 对照 | [固定总长度](schedule_check/fixed126.csv) · [配对](m1_cross/A_paired_10M_LI90.csv) |
| 配方诊断 | [旧末批](recipe_audit/batch_noise.csv) · [旧快照缺口](recipe_audit/snapshot_gaps.csv) · [全轮核算](recipe_audit/snapshot_gaps_all_epochs.csv) |

## 本地复算

在独立副本中执行，命令会重写对应分析目录的派生表格和图。输入为本仓库内的历史分数摘要，无需访问集群。Bootstrapping 的样本单位与 seed 区别见各报告。

```bash
python -m pip install numpy scipy matplotlib
python -B analysis/joint/joint_fit.py
python -B analysis/baron_compare/compare.py
python -B analysis/segment_gain/analyze.py
python -B analysis/segment_gain/figures.py
python -B analysis/loss_forecast/forecast.py
```

[早期研究记录](https://github.com/elycx/Data-Constrained-Pretrainging/tree/archive/pre-ls10/reproduction)保留原始上下文。当前 LS10 输出应单独保存并用 [合并工具](../src/merge.py) 处理。
