# 结果与汇总

每个运行目录内的 ensemble.csv 每行对应一个已完成评分点。search_status.json 记录 27 个搜索的状态，results/ 存储逐项轨迹、快照元数据、权重和逐行分数。首轮完成后已有 108 个分数。完整搜索全部停止后生成 winners.csv 和 summary.md。

混合权重仅在 calib 上拟合，权重非负且和为 1。按 dev ensemble NLL 选点，越低越好。test 和完整 val 单独报告。比较时保留 U、N、seed、实际训练预算和快照数，不把同一轨迹的不同截点当作独立重复。

将不同站点的 manifest.json 与 ensemble.csv 按目录配对。合并前核对版本、数据和分工。同一评分点只能出现一次。合并工具校验训练配方、输入和预算，跳过未收敛的组合。

```bash
python -B src/merge.py runs/u40_s0 runs/u80_s0 > winners-combined.csv
```

导出前检查标准错误中的未完成提示和行数。两档 seed 0 完整时为 54 行，四档为 108 行。不要提交原始训练输出。关于起始超参见 [搜索中心](joint/README.md)。
