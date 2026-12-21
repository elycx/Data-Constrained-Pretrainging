# 只比较 decay 轮末的快照

固定 U = 10M、C ≈ 10¹⁸ FLOPs、D9、LR 1.40×、WD 0.60×、seed 0。目标是 9,998,336 个验证 token 上的单快照平均 NLL。当前轮必须为 decay。a、b 分别统计此前完整的 decay 和 stable 轮数，包含 warmup 尾部的第 10 轮及更早轮次不计入。第 i 个快照满足 i = a + b + 11。若连当前轮一起数，使用 a_end = a + 1。FGE 的上升轮与 stable 不同，未合并。

[查看预测曲线](http://localhost:9876/starts/#snapshot-counts) · [全部 decay 记录](all_snapshots.csv) · [去重记录](unique.csv) · [相同计数的组内最大差值](collisions.csv) · [来源](sources.json)

## 预测

设 t = (a+b+11)/100、u = a/100。各模型均用普通最小二乘，按快照等权计算。拟合不使用集成系数。

- 轮次模型使用 1、1/t、t、t²。
- 简式使用 1、1/t、t、u。
- 累计模型在轮次模型基础上增加 u、u/t、u·t、u²。
- 近期模型在累计模型基础上增加前一轮为 decay 的指示变量和此前 5、20 轮的 decay 占比，历史不足时缺失轮按零计。

将 [predict.py](predict.py) 与 [model.json](model.json) 放在同一目录。调用 predict(a,b) 计算累计模型的估计，或传入由早到晚的 D/S 字符串 history 使用近期模型。系数来自 15 条历史轨迹，不能外推到其他训练设置。

[逐点预测](predictions.csv) · [误差](metrics.csv) · [预先保存的两个新起点的预测](forecast.csv)

按验证预测数组 SHA-256 去重共享前缀，原始记录保留所有轨迹归属。held_schedule 按完整的 D/S 调度分组留出，相同调度的重复训练一起留出。from55 仅评估编号至少 55 的点。y=0.3、0.4 均不进入拟合或交叉验证，new 为两者独立预测的汇总。相同 (a,b) 的对照按历史是否完全相同分组，每个组报告最大两两绝对差。所有误差按快照计算，相邻轮有关联。

## 只用 b 和只用 a+b 的对照

两者都用四项函数 1、1/z、z、z²，分别令 z = (b+11)/100 和 z = (a+b+11)/100。调用 predict_b(b) 或 predict_total(a,b)。只用 b 的系数及预测在 y=0.3 和 y=0.4 的首轮 decay 之前追加，initial 目录保存原先的预测，已核对原有预测完全一致。[各调度的平均绝对误差](schedule_mae.csv)
