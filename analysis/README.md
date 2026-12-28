# 结果与汇总

每个运行目录内的 ensemble.csv 每行对应一个已完成评分点。search_status.json 记录本目录负责的搜索状态，results/ 存储逐项轨迹、快照元数据、权重和逐行分数。整档首轮通常有 27 个搜索、108 个分数。20M 共 36 个搜索、144 个分数，原站点分为 D11–D13 的 108 点和 D10 的 36 点。完整搜索全部停止后生成 winners.csv 和 summary.md。

混合权重仅在 calib 上拟合，权重非负且和为 1。按 dev ensemble NLL 选点，越低越好。test 和完整 val 单独报告。比较时保留 U、N、seed、实际训练预算和快照数，不把同一轨迹的不同截点当作独立重复。

将不同站点的 manifest.json 与 ensemble.csv 按目录配对。合并前核对版本、数据和分工。同一评分点只能出现一次。合并工具检查 BF16、静态编译、FA3 版本和接口及扩展哈希、深度对应的微批、训练配方、输入和预算，跳过未收敛的组合。跨站点应提前比对 manifest.json 的 runtime 字段，确保 FA3 二进制一致。

```bash
python -B src/merge.py runs/u40_s0 runs/u80_s0 > winners-combined.csv
```

导出前检查标准错误中的未完成提示和行数。40M 与 80M 的 seed 0 完整时为 54 行，20M 的两个分片合计 36 行，四档合计 117 行。合并时传入各分片目录或整档目录，避免重复包含 D10。不要提交原始训练输出。关于起始超参见 [搜索中心](joint/README.md)。
