# 四档统一训练配方

[10M](u10/README.md) · [20M](u20/README.md) · [40M](u40/README.md) · [80M](u80/README.md)

- 固定 M=1、q=1、seed=0。每步 240 行，每行 2,048 个预测目标。每轮 J=⌊U/491520⌋ 步，截掉尾批。训练输入额外读取一个 token 作为末位标签。
- 预热 200 步，步号 s 从 1 开始，LR 和 WD 同乘 s/200。随后 10 轮 Initial Stable，再训练 LI 轮。两种 Stable 的倍率均为 1。预热和初始 Stable 动量 0.95，段内 0.97，不重置优化器。
- Decay 的第 j 步使用 f=j/J，j 从 1 到 J。LR 倍率为 1−0.92f，WD 倍率为 0.70+0.30f。中途恢复仍用原轮内进度。每个预热后的完整轮末都存校准与验证真值 token 的 FP32 对数概率。
- 按名义 U 计算 C=6NU×更新数/J，包含预热，N 用 [作者实现](../upstream/train.py) 的非 embedding 计数，不另加 attention。每个评分点有独立训练预算。同一模型、seed 和优化器配置下只共享完全相同的逐步前缀，调度分歧后分叉。项目成本按实际共同前缀只算一次。
- 每个 (U,N,LI,A) 单独选择 LR 倍率与峰值 WD。10M、20M、40M 将拟合中心的 LR 倍率乘 √2、峰值 WD 除以 √2，A 取 0.40、0.50。80M 使用原中心，A 取 0.30、0.40、0.50。两轴各取调整后中心乘 2 的 ±1/4 次方。每轮沿 dev NLL 最优角点扩展、复用已有点。改善不超过 0.002 时结束。首轮四个点本身不足以判停。

[每档深度和微批](../src/grid.py) · [LR 与 WD 中心](../analysis/joint/README.md) · [统一实现](../src/training_recipe.py) · [搜索判据](../src/search.py)

## 如何复现

在没有运行作业的独立克隆中执行 `python -B src/design.py` 重建全部表，或加 `--u 80` 只重建一档。随后用 `python -B src/check.py` 检查。运行中的目录须保持提交版本和配置不变。

每档的 initial_points.csv、first_wave.csv、initial_paths.csv 分别记录评分点、任务和最长轨迹。10M 和 40M 各 72 点、12 组、72 条轨迹。20M 对应 96 点、16 组、96 条轨迹，其中 D10 补测 24 点。80M 对应 108 点、12 组、96 条轨迹。cells.csv 给出 Decay 轮号。paper_reference.csv 为选点参考。costs.csv 中 first4 是首轮，same7、same10、split7 为不同扩展情景，均为累计值。换算按每 10¹⁸ 训练 FLOPs 约 1.25 H100 小时，未包含评估和存储。
