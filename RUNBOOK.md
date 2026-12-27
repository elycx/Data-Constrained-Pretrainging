# 在第二个站点运行

**40M 新站点请直接阅读 [40M 一键启动说明](configs/u40/README.md)**。以下为 20M/30M 及窗口实验的原有手工操作流程。

## 1. 分配范围

| 实验 | 已认领 | 新站点可以先做什么 |
|---|---|---|
| LS10，20M，D11/12/13 | 原站点 seed 0，含全部扩展 | 重建配置，核对 12 组任务 |
| LS10，30M，D12/13/14 | 原站点 seed 0，已暂停，保留断点 | 核对嵌套数据和 12 组任务 |
| 窗口，20M D13 R110 | 原站点 seed 0 | 合成评分测试，核对 4,400 步 |
| 新 seed 的独立重复 | 未启动 | 获分配后可独立运行，例如 20M D12 seed 1 |

同一站点的数组任务共用输出目录，跨站点按完整的 **(U, depth, seed)** 划分。这个粒度保留共享前缀，确保一个搜索的扩展只由一个站点执行。记录站点代号、U、depth、seed、提交号和状态。使用同一份分工记录，先协调再指定 `--assigned`。该参数只是操作者的确认，不能跨集群加锁。原站点没有释放 seed 0 前，禁止在另一站点重发。不同 seed 的结果分开报告。

## 2. 环境

在有网络的准备节点按 README 克隆。已有不含子模块的副本可执行 `git -c core.autocrlf=false submodule update --init --recursive`。使用干净的 Linux checkout 和 LF 换行，避免在已运行的目录中切换分支。

```bash
git rev-parse HEAD
git submodule status
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.14.0+cu130'
python -m pip install -r requirements.txt
python -m pip check
zstd -V
python -B src/check.py
```

原站点使用 Python 3.12.14、PyTorch 2.14.0+cu130、Triton 3.8.0、NumPy 2.5.3、SciPy 1.18.1、zstd CLI 1.5.7。版本清单锁定训练直接依赖，未打包驱动和 CUDA 运行环境。若公共索引缺少对应构建，使用站点已有的同版环境或可信 wheel 镜像。需要可用的 H100 和兼容驱动。训练入口与原站点一样使用 PyTorch SDPA，未单独调用 FlashAttention 包。检查通过只表示 CPU 端代码、数据、参数和调度通过，GPU 编译与显存仍须核验。

## 3. 一次性准备数据

`LS_DATA` 默认是仓库内的 data，`LS_RUNS` 默认为 runs。两者建议设置成作业节点可见的绝对路径。每次提交前导出相同变量并激活同一环境。下面的示例把数据和结果放在用户自己的目录。

```bash
export LS_DATA="$HOME/scaling-data"
export LS_RUNS="$HOME/scaling-runs/ls10-v1-js"
python -m pip install -r prepare-requirements.txt
python -B src/prepare.py
```

这条路径调用固定版本的 upstream/prepare_data.py，读取 FineWeb sample-10BT，使用 GPT-2 分词，生成 30M 后再截取 20M 前缀。需要数据源访问权限、缓存空间和网络。也可以在已备好数据的站点跳过准备依赖，执行 `python -B src/prepare.py --from-30m /path/to/verified-splits`。输入目录需包含 train.bin、val.bin、calib.bin。已有 20M 数据也可直接放在 `$LS_DATA/u20/`，只检查并运行 20M。30M 对应 u30。两个目录的训练文件分别为 40,000,000 和 60,000,000 字节。

[数据清单](configs/data.json) 固定 10M、16M、20M、30M 的训练前缀及 val、calib 的长度和校验值。校验失败应检查分词、文档边界、数据版本和字节序。不要重写校验值以绕过错误。保留原始 train.bin，整批截断在加载器中完成。

## 4. 预检与生成任务

以下用 **20M D12 seed 1** 演示独立分片。它是新增复核示例，尚未获分配或启动。两条命令不使用 GPU，不提交作业。

```bash
python -B src/ls10.py check --u 20 --depth 12 --seed 1
python -B src/ls10.py wave  --u 20 --depth 12 --seed 1
```

该分片的首轮应输出 4 个任务，每个覆盖 9 个评分点。分片结果在 `$LS_RUNS/d12/u20_s1`。省略 depth 会覆盖该 U 的所有深度并写入另一目录，不得与分片重叠。完整 seed 0 的 12 个任务键可同 [原站点首轮表](configs/first_wave.csv) 逐项核对。

预检锁定代码、数据、模型和环境。更改任一受检文件后换目录重新预检。任务文件记录 manifest 摘要，重复执行 wave 只列出未完成索引，上一轮全部结束后才生成新一轮。

## 5. 训练与恢复

仅在正式分配后执行。每个任务使用一张 H100，8 CPUs，96 GiB RAM。原站点每个 U 并发上限为 9。下例只提交一组深度的首轮 4 项，分区、账户、QoS、并发和时限按站点调整。先确认集群能继承激活的 Python 环境、存储路径、工作目录和文件锁。

```bash
sbatch --array=1-4%4 run.slurm 20 12 1 1 --assigned
```

四个数字依次为 U（百万）、深度、seed、轮次。已分配单卡的节点也可直接执行单项，不要同时使用两种方式。

```bash
python -B src/ls10.py run --u 20 --depth 12 --seed 1 --wave 1 --index 1 --assigned
```

- 20M 每组 641 个 epoch，30M 每组 555 个，各保存校准和验证预测。仅预测原始 FP32 分别约 31.0 和 26.9 GB/组，另有模型、优化器、分叉断点和集成文件。按任务组规划容量，监控配额。启动时的 50 GB 空间检查不为并发任务预留空间。
- 用 `squeue`、`sacct` 和日志检查状态。目录中的 progress、results、recovery 分别保留进度、评分和断点。STOP 文件请求在安全点停下，退出码 75 表示需要复核和续跑。恢复前确认 STOP 已按授权移除，原任务已退出，再执行同一个 wave 和 index。不要从未受信任的来源加载断点。
- 任务组内部有排他锁，结果按配置和文件摘要核验。断点保存模型、优化器、随机数、轨迹和快照索引。迁移时应保持目录路径和代码版本，优先在原站点完成同一组。不要把原集群旧目录直接接到这里。
- 每批结束运行 `python -B src/ls10.py report --u 20 --depth 12 --seed 1`，随后用相同参数执行 wave。检查输出的轮次与任务数后再提交。后续数组长度会变化。仓库版由负责人显式推进，避免外站自动创建作业。
- 原站点的既有任务仍使用已提交的启动包和原有自动推进方式，本次发布未改动队列。

## 6. 合并评分

各站点提供配套的 manifest.json 和 ensemble.csv，每个导出放入独立目录。交接前检查并移除本地日志及身份信息。保留提交号、数据版本和负责人记录。工具接受原站点 LS10 导出和本仓库导出。不要将中间分数作为最终结果。

```bash
python -B src/merge.py /path/site-a /path/site-b > winners.csv
```

合并器检查训练配方、数据、预算、seed 和拟合误差，拒绝重复键。重放 dev 选择规则，只输出已触发停止条件的组合，未完成组合写到标准错误。完全没有完成的搜索时退出非零。缺席的数据组仍要人工对照范围表。不得用 test 补选或跨 seed 混合选优。

## 7. 独立的窗口对照

`python -B src/experiment.py test` 做数据、调度、边界和两套评分器检查，合成预测仅用于验证。获整套实验授权后在分配的 GPU 上以 `python -B src/experiment.py prefix --assigned` 开始，再依次执行 base 和 10、20、30、40。四个比例在 base 成功后可以并行。最后执行 `python -B src/report_windows.py --final`。结果位于 windows_u20_s0。

U=20M、D13、R=110、seed=0，Muon 动量固定 0.95，4,400 步，前 200 步预热，第 55 轮末分叉。基线按校准权重在后 55 轮中选总权重最低的 6、11、17、22 轮窗口，替换为 Stable。所有组均保留预热后 105 个快照。此实验单独解释，不混入 LS10 超参搜索。
