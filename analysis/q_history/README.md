> 历史分析，测量沿用当时的配方和预算口径。

# 历史 decay 频率实验

- scores.csv 汇总 cluster 上 reproduction/outputs 中 u10_power、u10_power_next、u10_power_third、q08_tune 和 q12_tune 的非线性幂律结果，按作业号去重。另收录同预算 D9 下的 q1_joint 和 u10_frequency 参照。lr_multiplier 和 wd_multiplier 表示相对当时迁移公式的倍率。每条轨迹取前缀在内的全程算力，每轮留一个候选，按校准集 cal 拟合概率混合并选配置，报告完整验证集 val NLL。前 10 个完整轮次含 warmup，之后 x=(i−11)/215，频率为 A·max(0,(x−y)/(1−y))^q。所有实验都是旧版单轨迹日程。
- matched.csv 为同 A、y、LR、WD 的配对。delta 为候选减 q=1 的验证 NLL，负值支持候选。控制 A 不会保持 decay 总数不变。
- gpu.csv 列出这五批非线性搜索的训练计时，包括共享前缀作业，不含 q=1 参照。作业 161134 在两个批次的结果中只计一次。171309 的新 q=0.8 搜索在排队中取消，未训练，未计入。
- periodic.csv 收录 20M 的相关恒频与成块周期方案、10M 的串行第二段恒频实验。20M 的 35 轮前缀费用已计入。matched_linear 为每轮内部 LR 线性衰减，不能解读为频率 q=1。串行组同时改变了动量和频率，reset29 指 8+21 步。snapshots 是进入该比较的候选数。早期 10M 的单个 decay 轮加若干 stable 轮的周期实验摘自 u10_periodic_2h/leaderboard.csv，另列在 early_1D_periodic.csv，含多种子。周期实验不计入幂律扫参组数。
