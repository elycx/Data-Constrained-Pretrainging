# 搜索中心

[coefficients.csv](coefficients.csv) 只保留当前生成器使用的两行固定参数。以 n=N/64806912、u=U/10M 计算 eLR 和峰值 WD。10M、40M、80M 用表中 center × u 的 U_M 次方 × n 的 N 次方。20M 为匹配已提交配置，固定参考模型上的 eLR=0.31910171122855335、WD=1.4433418793265989，再乘相同的 N 幂次。

LR 倍率 η=eLR/WD，Muon 峰值 LR=0.08η。这些数值来自历史拟合，只用于初始化。大模型属于外推范围，须根据本轮 dev 分数检查是否触边。具体计算见 [design.py](../../src/design.py)。
