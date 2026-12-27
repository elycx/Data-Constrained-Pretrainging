> 历史分析，测量沿用当时的配方和预算口径。

# 预热后额外 200 步 Initial Stable 的证据

2026-12-27。完整验证集 probability ensemble NLL，单位 nats/token，越低越好。所有新计划尚未执行。检索到的当前日程直接对照最短为 18 轮。旧实验改变 y、周期起点、动量、reset 或快照范围，只能作旁证。未找到当前日程额外 200 步的直接结果。

## 当前配方

- equal_C_10M.csv 按实际训练 FLOPs 截取相同上限，U=10M，N=64.81M，LI=108，A=0.32，取自 horizon_free_u10_round1/train/ensemble.csv。R04、R01、R05 分别为 18、36、54 轮。四个截点来自同一批轨迹，不能当作独立种子。
- fixed126_10M.csv 来自 m1_large_u/schedule_check/fixed126.csv。F037、P005、F038 固定总长度 126、A=0.32 和优化器。F048 把 A 改为 0.40，和 F037 的快照数同为 18。F037 比 F048 的 test NLL 低 0.000282，文本分块标准误 0.000296。两组日程有多项变化。
- matched_li90.csv 按同 U、N、A、eLR、WD 配对，固定 LI=90，M=1。gap 为该行减同一优化器的 36 轮结果。10M 来自 m1_large_u/joint/observed.csv 的 H01、H02 对 H00。补测 m1_cross/u20 和 u30 取已完成的 H13、H14、H21，与 H08 或 H12 匹配。18 轮相对 36 轮的 14 对中 13 对 NLL 较高，算术平均按每个 U 单算。优化器点之间不独立。不同 LS 的预算不同。
- first_interval.csv 从基准优化器的 M1/result.json 提取每个快照的 NLL 和校准权重。对应的 10M、20M 和 30M 基准分别为 P005、F072、L014。

## 历史旁证

historical_runs.csv 摘录 cluster 的 reproduction/outputs 下 15 份评分表，按作业编号去重。161 条是检索范围内的记录，包含不同类型的对照和短跑。不要当作 161 次独立的 LS 消融。u10_frequency/probes 和 u10_frequency 使用不同作业号，比较同模型和超参的两个预算层级。旧版 y=0 也先完成预热所在轮，频率从零开始。旧作业 173512 的四条动量试验处于用户挂起状态，没有实测成绩。串行第二段的修改不属于初始 Stable 实验。

old_cycle_20m.csv 取自 u20_cycle_grid_d12d14_c3e18_peak105 的 scores.csv 和 plan.json，训练 C=3e18，推理预算 14.4 GFLOPs/token。prefix_epochs 包含预热。随前缀变化的优化器和密集 cycle 设置限制了可比性。

## 新对照的计数约定

pilot_200_steps.csv 是基于 large_n_plan/runs.csv 的两组设计，保留原 36 轮对照，额外只推荐 candidate 两条，optional 18 轮为备选。预热和 Stable 分别计步。每个 epoch 用 E=ceil(U/2048) 行、S=ceil(E/240) 个 step，保留短批。预热 200 步占 W=floor(200/S)E+(200 mod S)×240 行。本表对额外 200 步继续同一计数规则，interval 从 2W 行处起，数据顺序连续，不丢弃剩余语料。第 401 步进入 interval，第 2 个 interval 内 epoch 末才得到首个快照，即全局第 400+2S 步。对 18 和 36 轮对照改用 W+LS×E 作为起点。保留逐段 β、reset 和每轮形状。换用步数需要训练器显式支持分段边界，不能把现有 LS 字段填入 200。

在各预算上限取最后一个不超预算的完整更新。每段 90 轮中，第 2、25、34、42、48、54、59、63、68、72、76、79、83、86、89 轮末收集快照。预期数量为 15 乘完整段数加最后部分段内已出现的快照数。按既有 1.25 H100 小时每 10¹⁸ FLOPs 估算，额外两条约 13.1 H100 小时，未扣除可共享的训练步，不含重算和排队。先比较同 U、N、预算下的 dev，再报告 test，保留末段未完成时的快照位置。
