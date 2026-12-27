# 候选设计与研究沿革

本目录保存早期方案对比、成本估算和候选表，保留各自生成时的假设。历史文字中提到的工作目录、生成脚本、提交状态和计费仅代表当时记录。表格间存在重叠，不应相加。唯一的当前任务表是 [configs/initial_points.csv](../configs/initial_points.csv)。

| 设计问题 | 参考 |
|---|---|
| 如何分层研究超参和损失 | [两层 scaling law](scaling_law_plan/README.md) |
| 如何选择 N、数据量与长度 | [M=1 设计](m1_scaling/README.md) · [五变量](m1_five_axes/README.md) |
| 如何增加独立预算对照 | [大模型计划](large_n_plan/README.md) · [LI 交叉](li_crossover/README.md) |
| 旧版 LS10 方案 | [网格](ls10_grid) · [自适应搜索](ls10_adaptive) |
| 10M 初期探索 | [原设计](horizon_free_u10) · [第一批](horizon_free_u10_round1) |

追加实验前，先在 [研究计划](../ROADMAP.md) 确认研究问题，按当前统一配方重新核算预算、快照和可共享范围。不要直接用这些 CSV 启动训练。
