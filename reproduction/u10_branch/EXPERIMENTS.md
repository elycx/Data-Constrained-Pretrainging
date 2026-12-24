# 近期实验设置与复现指南

**[单轨迹串行实验与置零位置搜索](SNAPSHOT_RESULTS.md)**　D9 在约 10¹⁸ FLOPs 下的验证 NLL 为 **[4.277558](../outputs/serial97/README.md)**。两段各自从 0.95 线性升到 0.97，连接处仅置零一步，去掉第二次预热并均分算力。下文的历史独立轨迹采用阶跃切换。[验证曲线](../outputs/zero_scan/curves/README.md) · [4.295268 的双轨迹配方](Q1_PAIR_10M_RECIPE.md)

2026-12-23 · FineWeb 10M / 20M · 单卡 H100

**[最新结果 · Muon 动量与独立轨迹数](MUON_RESULTS.md)**　10M、q = 1 下，从 y 之后把动量调到 0.97，单条长训验证 NLL 为 4.289087，两条独立轨迹联合拟合为 4.282701。单条长训在 z = 0.70 额外置零一次为 4.284753。

我们在固定语料和训练算力下比较三种用法。第一种从头训练一条长轨迹。第二种分别初始化两次，各用一半算力，最后联合拟合快照权重。第三种在第一段末尾保留模型权重，清空优化器状态，省掉第二次 warmup，再沿用半预算的训练配方。

## 10M 上的三组对照（Muon 动量固定 0.95）

三组都使用 D9，非 embedding 参数数为 64,806,912，q = 1。表中分数是**快照概率混合**的 NLL，单位为 nats/token，越低越好。半预算和全预算分别按历史校准 NLL 选择超参数。

| 方案 | 训练 FLOPs | LR × / WD × | A / y | 有效快照 / 候选 | 校准 NLL | 验证 NLL |
|---|---:|---:|---:|---:|---:|---:|
| [独立两条](../outputs/q1_pair/README.md) | 9.999988e17 | 1.15 / 0.82 | 0.90 / 0.35 | 48 / 226 | 4.331333 | 4.295268 |
| [单条长训](../outputs/q1_joint/u10_d9_l140_w61_a85_y40/result.json) | 9.999997e17 | 1.40 / 0.61 | 0.85 / 0.40 | 78 / 226 | 4.335934 | 4.298670 |
| [两段串行](#两段如何衔接) | 9.579339e17 | 1.15 / 0.82 | 0.90 / 0.35 | 57 / 216 | 4.332686 | 4.296329 |

**串行训练的验证 NLL 介于两个对照之间。** 与单条长训相比，串行少用 4.21% 训练算力，验证 NLL 低 0.002342。与两条独立轨迹相比，串行验证 NLL 高 0.001060。两项差值的 95% 配对区间分别为 [−0.002817, −0.001843] 和 [+0.000558, +0.001570]，均按串行减对照计算。[串联与分叉实验的区别](MUON_RESULTS.md#串联与分叉)

只使用第一段或第二段的快照分别拟合时，验证 NLL 为 4.329400 和 4.314786。联合拟合降至 4.296329，第一段贡献 43.98% 权重，第二段贡献 56.02%。如果只用最后一个模型，第一段末尾为 4.505027，第二段末尾为 4.520281。两段混合得到的收益没有体现在末尾单个模型上。

独立两条比单条长训低 0.003402。验证文本分块配对抽样得到的改善量 95% 区间为 [0.002984, 0.003809]。两套配方各自调过参，这个差值包含配置差异。

### 两段如何衔接

1. 第一段以 seed 0 从头训练 605 行加 113 个整轮，共 2,376 次优化器更新、499,999,394,557,329,408 FLOPs。取第 113 轮末尾权重，训练过程中不按验证分数选择断点。
2. 第二段新建 Muon/AdamW，仅加载第一段的模型参数并逐张量核对。优化器状态为空。数据仍是同一份 10M，采用独立对照中 seed 1 的洗牌顺序，跳过原日程的前 200 次更新，共 46,472 行。第一次更新直接使用峰值 LR。
3. 先跑完 warmup 所在轮剩余的 2,963 行，再跑 103 个整轮，保留原定的 31 个 decay 轮。第二段共 2,176 次更新、457,934,505,161,785,344 FLOPs。两段合计比两条独立训练少用约 4.21% 算力。
4. 第一段 113 个快照和第二段 103 个快照一起拟合。另对每段单独拟合，并保存两段末尾单个模型的验证 NLL。串行方案同时改变了初始化和预算，单凭这组对照无法分离重置优化器的因果效应。

[训练计划](../outputs/q1_reset/plan.json) · [训练入口](q1_reset.py) · [断点加载及训练循环](q1_pair_train.py) · [联合评分](q1_reset_score.py) · [提交记录](../outputs/q1_reset/jobs.txt)

## 数据、训练和计分

- **语料**使用 FineWeb sample-10BT，GPT-2 tokenizer。U 表示训练语料的 token 位置数，20M 包含 10M 前缀。两档共用独立的校准集和验证集。[10M 哈希](../outputs/data_manifest.json) 与 [20M 哈希](../outputs/u20_n100_b64/data_manifest.json) 可用于核对原始 token 文件。
- **计算量**按模型每个 2,048 位置序列的 FLOPs 向下取整，包含 attention。不同配置各自计入完整前缀成本。表中训练预算不含搜索、编译、验证、推理和被抢占后重算的开销。
- **批量**为每次更新至多 240 行，单卡每次前向 30 行，满批累积 8 次。10M 每轮 4,883 行，20M 每轮 9,766 行，保留尾行并屏蔽 padding。先处理不足一轮的部分，之后每个整轮末取一次快照。
- **调度**从头训练时前 200 次更新线性 warmup，同轮其余更新保持稳定。stable 轮使用峰值 LR 和 0.85 倍峰值 WD。decay 轮让 LR 从峰值线性降至 8%，WD 从峰值的 70% 升至 100%。常规轮次间保留优化器状态。
- **频率**在 warmup 所在轮结束后，设剩余整轮数为 M，轮次 j 从 0 到 M−1，令 x = j/(M−1)。每轮累加目标频率 `A × max(0, (x−y)/(1−y))^q`。若累计值超过此前实际 decay 次数，本轮执行 decay，否则执行 stable。A 控制末端频率，y 控制起点，q 控制曲线形状。
- **评分**对 2,097,152 个校准 token 联合拟合非负且总和为 1 的权重。先混合真实下一个 token 的概率，再取负对数。最优性间隙上限为 1e−7，有效数按权重大于 1e−10 统计。按校准 NLL 选配置，在 9,998,336 个验证 token 上报告 NLL。按连续 32 行分块配对抽样 10,000 次，区间仅反映验证文本波动，未覆盖训练种子和超参数搜索的不确定性。

LR 和 WD 倍率分别乘以该 U、N 和训练长度对应的迁移基准。同一倍率在不同预算下通常对应不同绝对峰值。[参数计算器](q1_recipe.py) 输出拟合建议 `fit` 和已有实测配方 `tested`。复现已有结果时以归档的 config.json 为准。

## 其他近期实验

| 实验 | 设置和观察 |
|---|---|
| [论文对照](../outputs/paper_u10_c1e18/README.md) 与 [共享主干](../outputs/u10_branch/README.md) | 比较 M=1、2、3 的独立训练，重建 D10 主干并测试 K=58 个分支。另有 [K 与 LR、WD 搜索](../outputs/u10_branch/tune30/README.md)。 |
| [周期训练](../outputs/u10_periodic_decay/README.md) 与 [起点](../outputs/u10_periodic_starts/README.md) | 固定 D9，改变连续 decay 和 stable 的轮数及开始位置。之后从[线性频率](../outputs/u10_frequency/README.md)扩展到[幂函数频率](../outputs/u10_power_third/README.md)。 |
| 10M、1e18 的 q 搜索 | 各自调参后，[q=0.8](../outputs/q08_tune/README.md)、[q=1](../outputs/q1_joint/README.md)、[q=1.2](../outputs/q12_tune/README.md) 单条轨迹验证 NLL 依次为 4.300988、4.298670、4.300168。 |
| q=0 的恒频参照 | 目前没有 q=0 与 q=1 分别调优后的对照。若 x ≤ y 时频率为 0、之后恒为 A，[早期 1+2 周期](../outputs/u10_periodic_2h/leaderboard.csv)中 D9、seed 0、LR 1.30×、WD 0.65×、前缀 113 轮的调度与 A=1/3、y=102/215 逐轮一致。共 38 轮 decay，验证 NLL 为 4.309751。调优后的 q=1 有 56 轮 decay，LR、WD 和起点也不同。 |
| [串行第二段的 q 对照](../outputs/serial97_alt50/README.md) | 同一第 2,476 步断点，连接处都只置零一步。第二段 q=1、A=0.90、y=0.35、动量线性升至 0.97 时，验证 NLL 为 4.277558。改为 q=0、A=0.50、从头交替 stable 和 decay、置零后动量固定 0.97 时为 4.280756。相差 0.003198，无法单独归因于 q。 |
| [20M、2e18 独立双轨迹对照](../outputs/q1_pair_u20/README.md) | D12，N=123,568,128。两条独立的 1e18 合并后为 3.916285，一条 2e18 为 3.922176。 |
| [20M、3e18 外推](../outputs/q1_3e18/README.md) | 比较 D12 公式、改 WD、沿用旧配方及 D13，公式组验证 NLL 为 3.904738。后续 q=1 调参的[首轮 8 组](../outputs/u20_q10_tune/first.json)和[第二轮 4 组](../outputs/u20_q10_tune/second.json)单独归档，暂不报告未完成的排名。 |
| 20M 早期探索 | [固定前缀的周期搜索](../outputs/u20_d13_fixed_prefix_cycle30_search/results.md)和 [DDSS](../outputs/u20_d13_ddss_3e18/results.md)保留了相应实验设计和汇总结果。 |

## 环境与复现

原集群使用 Linux、Python 3.12.14、PyTorch 2.14.0+cu130、Triton 3.8.0、NumPy 2.5.3、SciPy 1.18.1、zstd 1.5.7、H100 80 GB、BF16、SDPA 和 torch.compile。上游子模块固定在 `43e3588795c96b161909f09e56b87316f1579770`。

[Conda 构建版本](environment/conda-base.txt) · [全部可见 Python 包](environment/python-packages.txt) · [项目虚拟环境增量](environment/requirements-local.txt)

以下命令从新克隆的仓库根目录执行。原集群已提供 llmenv，其中包含 CUDA 相关构建。仅在初次配置项目虚拟环境时安装增量依赖。更换集群时需调整 [启动脚本](replay_q.sh) 的 conda 路径和 Slurm 参数。

```bash
git submodule update --init upstream
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-deps -r reproduction/u10_branch/environment/requirements-local.txt
bash reproduction/u10_branch/replay_q.sh check
bash reproduction/u10_branch/replay_q.sh list
python reproduction/u10_branch/q1_recipe.py 10000000 1e18 64806912
```

`check` 无需 GPU 或语料，检查 82 个单轨迹配置和历史对照。仓库不随附语料、模型权重、优化器断点、逐 token 预测或虚拟环境本体。归档的部分作业记录保留了原机路径与作业号。复现入口在新目录从头训练，无需原先的前缀缓存。

已有数据时将 train.bin、val.bin、calib.bin 放在 `reproduction/outputs/data/` 和需要的 `reproduction/outputs/u20_n100_b64/data/`。如需重新生成，在可联网的 CPU 作业中依次执行以下命令。只做 10M 时可省略最后一行。

```bash
export TIKTOKEN_CACHE_DIR="$PWD/reproduction/outputs/cache/tiktoken"
mkdir -p "$TIKTOKEN_CACHE_DIR"
python reproduction/fetch_data.py
python reproduction/prepare_local.py
python reproduction/prepare_u20.py
```

通过 `plan` 核对所选语料和算力，再提交单卡训练。下例为串行方案，按原集群时限举例。

```bash
case_id=reset10
bash reproduction/u10_branch/replay_q.sh plan "$case_id"
sbatch -p gpu --qos=normal -N1 -n1 -c8 --mem=64G --gres=gpu:h100:1 \
  -t 02:10:00 --no-requeue -J q-replay -o slurm-%j.out \
  /cfs/software/slurm/session.sbatch bash reproduction/u10_branch/replay_q.sh train "$case_id"
```

| case_id | 执行内容 |
|---|---|
| `reset10` | 重训两段并与归档的两组 10M 基线做配对比较 |
| `pair10`、`pair20` | 在一张卡上依次训练两个独立 seed，联合评分并与对应的历史长训比较 |
| `q1_joint/u10_d9_l140_w61_a85_y40` | 单条 10M、1e18 长训 |
| `q1_3e18/formula`、`u20_q10_tune/t07` | 20M、3e18 的指定方案，需相应延长时限 |

`list` 的第一列给出其他可选名称。结果默认写到 `.q-replay/<case_id>/<JobID>/`，可用 Q_REPLAY_ROOT 改根目录。单条轨迹查看 result.json，双轨迹和串行查看 comparison.json。相同 seed 不保证 GPU 训练逐位一致。复现时比较配置、更新次数和验证分数，并同时核对 Slurm 退出状态。
