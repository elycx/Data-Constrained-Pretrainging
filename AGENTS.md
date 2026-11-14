# GPU 训练与 Slurm 工作规范

本文件依据用户提供的集群使用指南编写。后续在本项目中执行 GPU 训练、GPU 验证和 GPU 性能测试，统一通过 Slurm 分配资源；不要在 head/login 节点直接启动 GPU 程序。长时间或大内存 CPU 任务也应通过 Slurm。

## 环境与准备

- head 上仅做编辑、轻量检查、准备脚本、提交作业和查询状态。
- head 上没有 GPU 或 PyTorch，不代表计算节点无法训练。先检查 Slurm 和共享环境，不得仅因 head 无 GPU 就认定训练无法执行。
- 在共享项目目录提交。默认工作目录是提交目录；日志为该目录的 `slurm-<JobID>.out`。不要将计算节点需要的文件放在 head 的临时本地目录。
- 使用 `/cfs/software/miniconda3/etc/profile.d/conda.sh` 初始化 conda。默认使用用户提供的 `llmenv`，若项目已有明确的个人环境则使用该环境。先检查依赖；不要擅自修改共享环境或在每次启动时安装依赖。
- 在项目中准备脚本并完成语法、路径、命令检查后提交。已有训练授权且资源需求合理时直接推进，无需重复确认。

## 默认提交方式：可在报错后保留资源的 session

在项目目录创建 `run.sh`，写环境与程序命令；其中不写 `srun` 或 `#SBATCH`：

```bash
#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
python train.py
```

在 head 的项目目录执行：

```bash
sbatch -p gpu --qos=normal -N1 -n1 -c8 --mem=32G \
  --gres=gpu:1 -t 02:00:00 \
  /cfs/software/slurm/session.sbatch bash run.sh
```

示例资源为单节点、单任务、1 张 GPU、8 个逻辑 CPU、32 GiB 内存、2 小时。按模型、数据和实际测量调整，不盲目增加卡数或时限。官方单 GPU 训练器保持单 GPU；多 GPU 申请必须配套实际可用的分布式启动和训练实现。

- 记录 `Submitted batch job <JobID>` 返回的真实编号、提交命令、代码版本、环境和日志路径。
- `squeue -u "$USER"` 查询排队/运行状态；提交成功不等于已开始训练。
- `tail -n 80 slurm-<JobID>.out` 查看日志。避免高频轮询。
- 程序成功时资源自动释放；报错后保留最多 600 秒，日志出现 `Waiting up to 600 seconds` 才进入等待重跑阶段。
- 等待期间在 head 修改代码或 `run.sh`，随后执行 `scancel --signal=USR1 --batch <JobID>`。新一轮会读取修改后的脚本，日志追加到同一个文件。
- 只在等待重跑时发送 USR1；它不会停止正在运行的程序。
- 重跑前检查不完整产物、覆盖保护和 checkpoint 支持，不能假设从断点继续。不得为绕过检查而删除已完成实验结果。

## 主动停止一次程序并保留 allocation

仅在确实需要更换正在运行的任务时：

1. 用 `squeue --steps --jobs=<JobID>` 查询真实的运行步骤编号。
2. `scancel --signal=USR2 --batch <JobID>` 声明停止后保留资源。
3. `scancel <JobID>.<StepID>` 只停止目标程序步骤。不要取消 `.batch`、`.extern` 或整个作业。
4. 等日志进入等待，修改脚本，再发送 USR1 重跑。

默认停止会终止程序；先保存 checkpoint。只有程序明确支持 TERM 保存并退出时，才使用 `scancel --signal=TERM <JobID>.<StepID>`。

## 结束、限制与故障排查

- 放弃作业时执行 `scancel <JobID>`，释放整个 allocation。成功已自动释放的作业无需再取消。
- 完成后用 `sacct -j <JobID> --format=JobID,State,Elapsed,AllocTRES` 核实结束状态，同时检查程序日志和预期产物；不能仅凭 sbatch 返回成功声称训练完成。
- 保留的 10 分钟仍占用并累计 GPU 用量。整个作业的时限、抢占保护期从首次分配起继续计时，重跑不会延长。
- 重跑不能增加原 allocation 的 GPU、CPU 或内存；资源不足要释放后重新申请。
- CUDA、BF16、GPU 型号与显存可用性在分配后的计算节点内检查；无 GPU 的 head 上只检查提交能力。
- 纯 CPU 作业去掉 `--gres=gpu:1` 并使用适当分区，不要占用闲置 GPU。

## 普通 sbatch 备选

无需错误后保留资源时，可使用项目 `train.sbatch`：

```bash
#!/bin/bash
#SBATCH --job-name=course-train
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
srun python train.py
```

用 `sbatch train.sbatch` 提交。普通作业失败后不会按 session 方式保留资源。

## 当前论文复现实验

当前程序入口是 `reproduction/run.py`，不是根目录 `train.py`。执行前阅读 `README.md`。四次训练由包装脚本按顺序执行，不需要申请四张 GPU。

在准备好依赖和正式数据后，训练用的 `run.sh` 应执行：

```bash
#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
python reproduction/run.py check
python reproduction/run.py train --device-batch-size 4
python reproduction/run.py score
```

数据准备 `python reproduction/run.py prepare` 需依赖和网络，作为独立准备步骤安排，避免在重复启动时反复下载。该训练器只存 NLL 和元信息，没有权重 checkpoint，不支持中断续训；包装脚本拒绝覆盖已有训练目录。若某次训练失败，先核对完成的 seed 和产物，再设计只补跑缺失实验的命令，保留完成结果。正式提交前估计并选择能覆盖训练、编译及评估的时限，不将示例 2 小时当作已验证的耗时。
