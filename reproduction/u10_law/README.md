# U10 共享主干实验环境

本目录记录 2026-12-15 的 1e18 FLOPs 实验。固定 10M 训练 token、seed 0、WD 倍率 1.0 和 I=∞。每个配置在 calibration 上拟合非负、和为 1 的集成权重并选择 K，随后报告独立 validation NLL。训练主干和侧枝的总预算按每个候选分别核算。

| Slurm 数组下标 | 深度 | LR 倍率 | K 范围 | 本次运行的数据来源 |
|---:|---:|---:|---:|---|
| 0 | D9 | 0.9 | 1–113 | 新训练 |
| 1 | D9 | 1.0 | 1–113 | 已归档 |
| 2 | D10 | 0.9 | 1–90 | 新训练 |
| 3 | D10 | 1.0 | 1–90 | 已归档 |
| 4 | D11 | 0.9 | 1–73 | 新训练 |
| 5 | D11 | 1.0 | 1–73 | 新训练 |

[六组配置](../outputs/u10_trunk_scaling_law/c10/focus.json)定义当前范围。父目录的历史计划保留用于校验原始文件和训练身份，其中的其他预算不参与复现。归档的 D9 和 D10 各有一份完整的 LR=1.0 评分记录。仓库不含训练数据、权重、逐 token 预测、运行中的 Slurm 状态或未完成实验的评分。

## 依赖

从仓库根目录操作。原集群使用 Linux、Python 3.12.14、PyTorch 2.14.0+cu130、Triton 3.8.0、H100、BF16、SDPA 和 zstd 命令。上游子模块固定在 43e3588795c96b161909f09e56b87316f1579770。训练程序会核对 PyTorch 版本和硬件。

- [environment.txt](environment.txt) 列出项目环境可见的 Python 包版本，含共享环境提供的 CUDA 相关包。部分包依赖集群提供的构建版本。
- [conda-base.txt](conda-base.txt) 记录共享 llmenv 的 Conda 包和构建号。
- [requirements-local.txt](requirements-local.txt) 记录项目虚拟环境单独安装的包。只在新克隆的项目中执行以下初始化，沿用集群已有的 llmenv。

```bash
git submodule update --init upstream
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-deps -r reproduction/u10_law/requirements-local.txt
```

## 准备和检查数据

可在新克隆中将已有的 train.bin、val.bin 和 calib.bin 放到 reproduction/outputs/data/。也可按以下步骤重新生成。先在可访问 Hugging Face 的节点运行下载脚本，再在 CPU 分区执行分词。请根据集群设置 CPU_PARTITION 和 CPU_QOS。

```bash
export TIKTOKEN_CACHE_DIR="$PWD/reproduction/outputs/cache/tiktoken"
mkdir -p "$TIKTOKEN_CACHE_DIR"
python reproduction/fetch_data.py
sbatch -p "${CPU_PARTITION:?}" --qos="${CPU_QOS:?}" -N1 -n1 -c8 --mem=32G -t 01:00:00 \
  --wrap='srun .venv/bin/python reproduction/prepare_local.py'
```

数据到位后运行轻量检查。脚本核对三份二进制数据的 SHA256、源码、两份历史结果及 552 个候选配置。数据哈希来自冻结的深度计划。若公开数据源变动导致哈希不匹配，请使用与原计划一致的数据。

```bash
bash reproduction/u10_law/replay.sh check
```

## 通过 Slurm 复现

在共享项目目录执行。以下命令复现本次需要新训练的四组，每个任务独占一张 H100。若需独立重跑全部六组，将数组范围换成 0-5。程序使用原版训练和评分函数。每个任务在独立目录保存检查点和评分，默认根目录为仓库下的 .u10-replay/，可通过 U10_REPLAY_DIR 指向其他有足够空间的共享存储。

```bash
sbatch -p gpu --qos=normal -N1 -n1 -c8 --mem=64G --gres=gpu:h100:1 \
  --no-requeue --array=0,2,4,5 -t 04:15:00 -J u10-replay -o slurm-%A_%a.out \
  /cfs/software/slurm/session.sbatch bash reproduction/u10_law/replay.sh
```

检查 slurm-数组号_下标.out 和 sacct 的作业状态。每 6 个主干 epoch 以及最后一个 epoch 保存一次检查点。确认旧作业已经退出后，可使用同一输出根目录和对应数组下标补交中断任务。每组评分保存在 d深度/lrXXX_wd100/results.json 中，best 为校准集选出的配置。

focus_run.sh、updated_run.sh 和 focus_watch.py 保存了原运行使用的入口与调度逻辑。它们依赖原集群存储位置或本地作业号。新克隆使用 replay.sh，无需启动原监控程序。
