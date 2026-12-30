# 站点交接

1. 先读 [总览](README.md)、[运行说明](RUNBOOK.md) 和 [研究计划](ROADMAP.md)。记录仓库和 upstream 的提交号。只在获得训练授权及分工后提交或恢复作业。
2. 原站点负责 10M 和 20M。10M 微批 30 尚未提交，20M 暂停。新站点按整档认领 40M 或 80M，含 seed 0 和全部扩展。不能同时在两个站点重复执行同一档。
3. 在获分配的资源上运行。用对应的 `run40.sh` 或 `run80.sh` 加 `--plan` 查看预算、加 `--check` 做 CPU 预检。只测首轮时用 `--first-wave`，省略此选项会持续扩搜。
4. 权威表为各档 configs/u*/initial_points.csv，统一训练规则在 src/training_recipe.py。不要跳过数据、来源、预算、快照或断点验证。改变代码或配置时使用新目录。
5. 用 dev 选点，完整保留 test、val、预算、seed 和失败记录。只交换脱敏的 manifest.json 和 ensemble.csv。不要提交集群账号、密钥、绝对路径、训练数据、预测和模型断点。
6. 使用 BF16、Hopper FA3、静态编译和 src/grid.py 中按深度设置的微批。核对 manifest.json 的 runtime 和 models 字段。10M、20M 仅在深度首次定档前允许 CUDA 显存不足时按预设列表减小微批，在新进程中重做自检。首个通过的微批锁定到该深度，所有任务一致。其他失败保留日志并停止该项，禁止混入其他版本的轨迹。
