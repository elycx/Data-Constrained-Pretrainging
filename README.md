# 2610.37842 小规模复现

**[单轨迹串行实验与置零位置搜索](reproduction/u10_branch/SNAPSHOT_RESULTS.md)**　D9 在约 10¹⁸ FLOPs 下的验证 NLL 为 **[4.277558](reproduction/outputs/serial97/README.md)**。两段各自从 0.95 线性升到 0.97，连接处仅置零一步，去掉第二次预热并均分算力。下文的历史独立轨迹采用阶跃切换。[验证曲线](reproduction/outputs/zero_scan/curves/README.md) · [4.295268 的双轨迹配方](reproduction/u10_branch/Q1_PAIR_10M_RECIPE.md)

[第二段固定 A=0.5 的对照](reproduction/outputs/serial97_alt50/README.md)从同一第 2,476 步断点出发。连接处只置零一步的验证 NLL 为 **4.280756**，首个 stable 轮连续置零 29 步为 **4.282071**，均高于原配方的 4.277558。

**2026-12-23 · 最新实验**　[10M 等算力下的 Muon 动量、单步置零与多条独立轨迹](reproduction/u10_branch/MUON_RESULTS.md)

**2026-12-21**　[10M / 20M 的 q 调度、独立双轨迹与优化器重置实验，含环境清单和复现命令](reproduction/u10_branch/EXPERIMENTS.md)

**2026-12-16 · U10，K=58**　[共享主干重建、分支改动与 M=2 对照](reproduction/outputs/u10_branch/README.md)

**2026-12-16 · U10，1e18 FLOPs**　[原论文 M=1、2、3 的训练预算、官方评分与最终快照](reproduction/outputs/paper_u10_c1e18/README.md)

**2026-12-15 · U10，1e18 FLOPs**　[当前六组实验的环境、配置与 Slurm 复现步骤](reproduction/u10_law/README.md)

状态：四次 GPU 训练和 ensemble 评估均已完成。Slurm 作业 `20413` 于北京时间 2026-11-07 22:34:34–22:52:18 在 llm-node02 的 1 张 H100 80GB 上运行，耗时 17分44秒，状态 COMPLETED、退出码 0:0。结果见 `reproduction/outputs/results.json`，完整日志见 `slurm-20413.out`。

论文：https://arxiv.org/pdf/2610.37842  
官方代码：https://github.com/qlabs-eng/data-constrained-scaling  
使用已有 `upstream/`，固定 commit `43e3588795c96b161909f09e56b87316f1579770`，不修改作者训练实现。

## 实验设计

10M unique tokens 指固定语料中的 token 位置数，不是词表大小，也不是对重复文本去重后的保证。数据沿用作者 FineWeb sample-10BT / GPT-2 tokenizer，train、validation、calibration 分离；validation 10M，calibration 约 2.1M，不计入训练语料预算。

论文的 30M 是 N=29,933,568 非 embedding 参数（包含输出投影），depth=6、width=384，实际总参数约 107M。若要求总参数只有 30M，需要另行改变架构，无法沿用该 scaling ladder。

| 训练 | 超参数方案 | seed | epochs | eLR | WD |
|---|---|---|---|---|---|
| 1 | 固定参考超参数 | 0 | 16 | 0.0806 | 0.05048 |
| 2 | 固定参考超参数 | 1 | 16 | 0.0806 | 0.05048 |
| 3 | 论文迁移公式 | 0 | 16 | 0.4868 | 0.5114 |
| 4 | 论文迁移公式 | 1 | 16 | 0.4868 | 0.5114 |

固定方案取作者公式在 U=50M、N=30M、R=4 的预测，然后保持不变。**这是本 pilot 自定义的对照，不是作者已调优的 prior recipe，也没有做超参数搜索。** 两组使用相同 seed 集合、数据、schedule 和模型。R=16 是此次小规模试验选择，不代表该预算下的最优值。

沿用 global batch=491,520 tokens、context=2048、Muon/AdamW、cyclic schedule。每轮 20 steps，实际使用语料前 9,830,400 个目标 token（额外一个 token 提供首个输入上下文）；其余尾部未参与训练。每次 320 steps，后半程 8 个 snapshot；四次共约 629.1M processed training tokens、1.13e17 FLOPs（6NUR 近似，不含 embedding、验证和编译开销）。`--device-batch-size` 仅改变梯度累积，默认 4，须为 240 的正因数；显存可容纳时可调大。

## 执行

在支持 BF16 的 NVIDIA CUDA GPU 环境中运行。作者依赖 torch 2.10，需匹配本机 CUDA 安装；当前环境尚未验证 GPU 训练路径或显存需求。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r upstream/requirements.txt
python reproduction/run.py plan
python reproduction/run.py check
python reproduction/run.py prepare
python reproduction/run.py train --device-batch-size 4
python reproduction/run.py score
```

`prepare` 会联网读取 FineWeb 起始段和最后一个 shard（为 calibration），不是下载完整 10BT 数据。token 文件约 44MB，但 parquet 网络读取量可能更大。脚本保存数据 SHA256；下载失败时不要用随机数据替代。

所有产物位于 `reproduction/outputs/`：`plan.json`、`data_manifest.json`、两组 `runs.csv` / `scores.csv`、逐 token NLL，以及最终 `results.json`。训练时保存 `executed_plan.json`。官方实现只保存 NLL 和元信息，**没有模型权重 checkpoint 或中断续训**；包装脚本拒绝覆盖已有训练产物。训练日志建议从终端重定向保存。

## 如何判断结果

`results.json` 提供每组两个最终快照的独立 loss、均值、等权概率 ensemble loss/PPL，以及官方 calibration 选择的 snapshot 组合分数。`transfer_gain_nats_*` 正值表示迁移方案更好；`ensemble_gain_nats` 正值表示 ensemble 好于其两个成员 loss 的均值。官方 M=1 分数使用 seed 0 并允许 snapshot ensemble，不等同于单个最终 checkpoint，因此分开报告。

比较两组单模型或两组双模型时训练预算相同；比较单模型和双模型时预算不同。本实验不能验证 ensemble 在等算力下优于更长训练，也不能用四次训练重新拟合 scaling laws。10M 低于论文拟合范围的最小 25M，迁移公式在这里属于外推；两个 seed 只能提供初步证据，不能声称复现论文 0.15 nats 的收益。

## 已执行检查

配置生成、Python 语法、两项 orchestration/数据完整性检查通过。正式 FineWeb 数据准备已通过 CPU Slurm 作业完成，token 数量和 SHA256 已记录；GPU CUDA/BF16 检查通过，首个 seed 已产生有限且下降的训练 loss。四次训练均完成 320 steps 和 8 个验证快照，最终评估已生成。

## 本次 Slurm 执行

使用 `run.sh` 和 `reproduction/slurm/prepare.sh`，均通过 `/cfs/software/slurm/session.sbatch` 启动。项目 `.venv` 继承 `llmenv`，仅在项目环境补齐依赖，没有修改共享环境。集群 PyTorch 为 `2.14.0+cu130`，与作者指定的 2.10 存在环境偏差；实际版本记录在 `reproduction/outputs/environment.txt`。

计算节点不能访问 Hugging Face，因此先在 head 使用 `reproduction/fetch_data.py` 的 HTTP range 读取保存首 shard 前 100,000 个文档和末 shard 最后 10,000 个文档（仅 text 列），再由 CPU Slurm 作业执行 `reproduction/prepare_local.py`。该脚本复用原始 `prepare_data.py`，只将两个远程文档迭代器替换为本地有序数据源；分词、数据切分和 calibration 选择保持原逻辑。文档不足时会由作者的 train token 数量断言阻止训练。

训练资源为 1 张 H100、8 CPU、64 GiB 内存、4 小时时限；四次训练顺序执行，micro-batch=10、梯度累积=24，global batch 不变。作业号及配置见 `reproduction/outputs/slurm_jobs.json`。

## 本次实测结果（validation NLL，nats）

| 方法 | 最终单模型 loss 均值（2 seeds） | 最终等权双模型 ensemble | calibration 选择的双 seed snapshot ensemble |
|---|---:|---:|---:|
| 固定参考超参数 | 6.521296 | 5.953413 | 5.113297 |
| 论文迁移公式 | 4.860897 | 4.755543 | 4.738853 |

固定参考超参数出现明显过拟合；迁移方案最终等权双模型比其单模型均值改善约 0.1054 nats。该对照为自定义未调优 baseline，10M 属于公式范围外推，不能将差值解释为论文原实验收益的定量复现。运行使用 PyTorch 2.14 和 SDPA fallback，环境与论文存在差异。

## 分析和图表

总览图：`reproduction/outputs/analysis/overview.png`（同名 PDF 可导出）。另外提供 `learning_curves`、`ensemble_comparison`、`ensemble_trajectory` 的 PNG/PDF。

`reproduction/analyze.py` 从原始日志解析训练曲线，并重新扫描 8 个 NLL 文件，校验 32 个快照在 validation/calibration 两个 split 上的大小、有限值与均值，共 64 项快照分割检查。逐 epoch 的训练 loss 仅为该轮最后一个 optimizer batch 的日志值；验证曲线只覆盖实际保存的第 9–16 轮。图中阴影为两个 seed 的取值范围，不是置信区间。原始曲线数据、汇总表和检查结果位于 `reproduction/outputs/analysis/*.csv`，机器可读分析为 `analysis.json`。

对官方 score.py 出现的浮点下溢警告，`reproduction/audit_scores.py` 使用 float64 calibration 重新评分，保留原始 scores.csv，审计结果写入每组 `audit_scores_float64.csv` 和 `analysis/score_audit.json`。四种选择策略和验证 NLL 与原始报告在 6 位小数精度上一致。该审计和制图通过 CPU Slurm 作业 20414、20415 完成，没有申请 GPU。

允许各 seed 根据 calibration 从已保存快照中选择单个最佳快照后，固定组选择第 9 轮、迁移组选择第 16 轮，平均 validation NLL 为 5.312946 vs 4.860897，差距约 0.452 nats；因此最终快照对比的 1.660 nats 差距包含固定方案后期过拟合的影响。没有第 1–8 轮的验证快照，不能声称第 9 轮是全训练过程的最优停止点。迁移方案最终等权双模型 ensemble 相对最终单模型平均 NLL 改善 0.105354 nats，PPL 降低约 10.0%；这不构成等训练算力比较。

重现审计与绘图（均为 CPU 计算；按 AGENTS.md 通过 Slurm 执行）：先运行 `reproduction/audit_scores.py`，成功后运行 `reproduction/analyze.py`。依赖使用现有项目 `.venv`。

## 20 epoch 共享前缀分叉实验（2026-11-10）

按用户提出的等训练算力设计：seed 0 使用完整 20 epoch recipe 训练前 8 epoch，保存模型和完整 Muon/AdamW optimizer 状态，然后分别使用 seed 0、1 的数据顺序继续第 9–20 epoch。没有 dropout；分支随机性来自每轮独立的数据重排。两分支继承相同权重和动量，继续原 schedule，不重置 warmup。20 epoch 的迁移公式为 eLR=0.5000、WD=0.5925、LR multiplier=0.8438818565；warmup=40 steps，前半程=200 steps，随后每 epoch 一个 cycle/snapshot。第 8 epoch checkpoint 位于 cycle 开始之前。

训练开销为 8+12+12=32 model-epochs，即 640 optimizer updates、314,572,800 training tokens，与旧 2×16 相同。该等算力结论指训练更新；新方案两个分支各评估 10 个快照，旧方案各 8 个，验证开销并不相同。使用相同数据、架构、micro-batch=10、PyTorch 2.14 和 SDPA fallback。

| 指标（validation NLL，越低越好） | 旧 2×16 + HP transfer | 共享 8，再各训 12 |
|---|---:|---:|
| 最终单模型均值 | 4.860897 | 4.763476 |
| 最终等权双模型 ensemble | 4.755543 | 4.681804 |
| 最终 ensemble PPL | 116.226797 | 107.964640 |
| ensemble 相对成员均值的收益 | 0.105354 | 0.081672 |
| calibration 选择的双分支 snapshot ensemble | 4.738853 | 4.649838 |

最终等权 ensemble 改善 0.073740 nats，PPL 下降约 7.11%。单模型均值改善 0.097421 nats，而 ensemble 的额外收益减少 0.023681 nats；结果与共享前缀降低分支互补性、较长 recipe 提升成员质量相符，但仅是一个共享 seed、两条分支的 pilot，不能据此确定统计稳定性或区分训练长度、HP 和共享初始化各自的因果作用。snapshot 结果额外受到候选快照数变化影响，主要结论以最终等权 ensemble 为准。

脚本为 `reproduction/fork_experiment.py`，保留固定上游实现并生成只加入分叉/checkpoint 支持的 trainer；产物、计划、生成的源码、float64 评分脚本、环境、Slurm 记录均在 `reproduction/outputs/fork20_shared8/`。`shared_epoch8.pt` 保留供检查。score 使用 float64 概率避免下溢，并检查全部 20 个快照在 val/calib 上的文件大小和有限值。完成阶段会跳过；已有但不完整的 run 拒绝覆盖。

Slurm 作业 **22002** 使用 1 张 H100 80GB、8 CPU、64 GiB 内存、1 小时时限，实耗 **10分19秒**，状态 COMPLETED，退出码 0:0。日志 `slurm-22002.out`。旧作业 17分44秒包含固定和迁移两组共四次训练，不能直接与本次耗时比较。

```bash
python reproduction/fork_experiment.py plan
sbatch -p gpu --qos=normal -N1 -n1 -c8 --mem=64G --gres=gpu:h100:1 -t 01:00:00 /cfs/software/slurm/session.sbatch bash reproduction/slurm/fork20.sh
```

## 32 model-epochs 等算力扫描（2026-11-10）

新增 seed 0 单模型 32 epoch，以及 k=16、20、24、28 的共享前缀二叉实验。各二叉组先以 seed 0 共同训练 k epoch，再从同一权重和完整 optimizer 状态分别以 seed 0、1 的数据顺序训练 (32-k)/2 epoch。每个成员使用 R=(32+k)/2 的完整 HP transfer 和 cyclic recipe，分叉不重启 schedule。各配置均为 640 optimizer updates / 314,572,800 training tokens；编译、checkpoint IO 和验证开销不属于此训练预算等式。

| 配置 | 共享+两分支 | 成员 recipe R | eLR | WD |
|---|---|---:|---:|---:|
| single32 | 单模型32 | 32 | 0.5290 | 0.8080 |
| k16 | 16 + 2×8 | 24 | 0.5110 | 0.6683 |
| k20 | 20 + 2×6 | 26 | 0.5160 | 0.7045 |
| k24 | 24 + 2×4 | 28 | 0.5206 | 0.7399 |
| k28 | 28 + 2×2 | 30 | 0.5249 | 0.7743 |

所有数据、架构、micro-batch=10、PyTorch 2.14 和 SDPA fallback 与此前一致。晚分叉组在分叉前已经产生 cyclic snapshots；前缀只评估一次，NLL 文件继承到两个成员，供官方 calibration 算法使用完整的后半程快照历史（共享快照在两个成员的候选历史中各出现一次）。score 使用 float64，选择过程仅看 calibration，validation 用于最终报告。最终等权 ensemble 仅使用两个最终快照。

| 配置 | 最终单模型均值 NLL | 最终等权 ensemble NLL | calibration 选择的 snapshot ensemble NLL | 最终 ensemble gain |
|---|---:|---:|---:|---:|
| 2x16 | 4.860897 | 4.755543 | 4.738853 | 0.105354 |
| k8 | 4.763476 | 4.681804 | 4.649838 | 0.081672 |
| single32 | 4.709733 | 4.709733 | 4.565218 | 0.000000 |
| k16 | 4.732909 | 4.656199 | 4.613088 | 0.076710 |
| k20 | 4.716594 | 4.639316 | 4.584768 | 0.077278 |
| k24 | 4.724000 | 4.652327 | 4.590057 | 0.071673 |
| k28 | 4.716824 | 4.652461 | 4.574869 | 0.064363 |

最终等权 ensemble 最优为 k=20，NLL=4.639316，相对 k=8 改善 0.042488 nats。calibration snapshot ensemble 最优为单模型 1×32，NLL=4.565218；最佳二叉为 k=28，NLL=4.574869，仍比单模型高 0.009651 nats。不能简单认为分叉越晚越好：最终等权指标在 k=20 最低，k=24/28 略回升。snapshot 指标还受候选数、共享快照及拟合权重影响，推理时使用的快照数也不同。各配置只测一个共同初始化，未估计跨 seed 方差；这次比较不能单独归因于分叉点，因为完整 recipe 长度、HP 和 schedule 同时随 k 改变。

脚本：`reproduction/budget32.py`、`reproduction/budget32_report.py`。所有产物在 `reproduction/outputs/budget32/`，包括每组计划、完整生成源码、环境、checkpoint、NLL、结果和 Slurm 记录；汇总为 `comparison.csv` / `comparison.json`，图为 `comparison.png` / `comparison.pdf`。完整性检查覆盖各快照的 step、文件大小和有限值，并核对两个成员继承的共享快照 NLL 与前缀完全一致。旧实验结果均保留。

五组各使用 1 张 H100，同时在 llm-node02 的不同 GPU 运行，总体训练/评分约 10分32秒；作业 22047–22051 均 COMPLETED、退出码 0:0。CPU 汇总作业 22053 在 dev 分区执行，无 GPU，COMPLETED，耗时 4 秒。每组训练资源为 8 CPU、64 GiB、1 小时时限。日志为 `slurm-<JobID>.out`。

复用已有产物做评分或汇总（通过 Slurm，勿在 head 执行 GPU train）：

```bash
python reproduction/budget32.py score --case k20
python reproduction/budget32.py summary
python reproduction/budget32_report.py
```

## 64 model-epochs 等算力扫描（2026-11-10）

共享前缀 k=32、40、48、56 时，先以 seed 0 共同训练 k epoch，再继承相同模型及完整 optimizer 状态，以 seed 0、1 的数据顺序分别训练 (64-k)/2 epoch；每个成员完整 recipe 长度 R=(64+k)/2。k=64 只训练 seed 0 的 64 epoch 轨迹。每组总计 1280 次 optimizer updates、629,145,600 training tokens，不含验证、编译和 IO 开销。数据、架构、micro-batch=10、PyTorch 2.14 / SDPA fallback 均保持与此前一致。各 R 使用论文 HP transfer 公式（不是独立搜索调优），从第一步使用该 R 的完整 warmup/cyclic schedule，分叉不重置 optimizer 或 schedule。

三种指标定义：

- single model：两条分支最终 NLL 的均值；k=64 为第 64 epoch 的单个模型。
- final equal ensemble：两条分支最终快照的等权概率 ensemble；**k=64 特别使用第 63、64 epoch 两个快照**，不是两个相同的第 64 epoch 模型。
- calibrated snapshots：沿用官方 calibration 候选策略与拟合权重，使用完整后半程 snapshots；共享前缀只评估一次，已保存的共享 NLL 继承到两个成员的候选历史。选择只看 calibration split，最后报告 validation NLL；评分用 float64。

| shared prefix k | 分支尾部 | 完整 recipe R | eLR | WD | single model NLL | final equal ensemble NLL | calibrated snapshots NLL |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 16 | 48 | 0.5553 | 1.0560 | 4.685233 | 4.591048 | 4.498061 |
| 40 | 12 | 52 | 0.5607 | 1.1130 | 4.680258 | 4.588613 | 4.490338 |
| 48 | 8 | 56 | 0.5657 | 1.1690 | 4.674791 | 4.587586 | 4.487267 |
| 56 | 4 | 60 | 0.5704 | 1.2240 | 4.664418 | 4.586199 | 4.479804 |
| 64 | 0 | 64 | 0.5748 | 1.2770 | 4.659363 | 4.594946 | 4.474826 |

这次 final equal ensemble 最优为 k=56（4.586199），calibrated snapshots 最优为 k=64（4.474826），相比最佳二叉 k=56 的 4.479804 改善约 0.004978 nats。成员最终 NLL 随 R=48→64 逐步下降，但这些是不同 HP/schedule 的完整 recipe 结果，并不是单条轨迹的 learning curve。各配置仍只有一个共享初始化，不能将小差异视为统计显著；calibration 结果的候选数量、共享快照和拟合权重也不同。

产物在 `reproduction/outputs/budget64/`，汇总为 `comparison.csv` / `comparison.json`，三指标图为 `comparison.png` / `comparison.pdf`。各组保存生成的 trainer、plan、环境、共享 checkpoint（仅二叉组）、全部逐 token NLL、scores/results 和 Slurm 记录。完整性检查核对 snapshot step、数量、文件大小、有限值，以及分支继承的共享 NLL 与前缀逐项完全一致。脚本为 `reproduction/budget64.py`、`reproduction/budget64_report.py`；此前 32 epoch 预算的实验均保留。

作业 22066–22070 使用 5 张 H100 并行，每组 1 GPU、8 CPU、64 GiB、1 小时时限，均 COMPLETED、退出码 0:0；耗时分别为 19:37、19:25、19:09、19:06、17:02。计算节点 llm-node04/05。CPU 汇总作业 22071 在 dev 分区运行，无 GPU。首次汇总已生成图表，但计算节点无法连接 sacct 数据库；已将状态查询移到 head，并在 session 保留期间重跑汇总，无需重跑训练或评分。日志为 `slurm-<JobID>.out`。

## 固定大小 snapshot 集合选择比较（2026-11-11）

用已有逐 token NLL 评估三种方法，无新模型训练。覆盖 32 model-epoch 预算的 shared prefix 0、8、16、20、24、28、32（prefix 0 为原 HP transfer 2×16；32 为单轨迹），以及 64 model-epoch 预算的 prefix 32、40、48、56、64。这里 K=2、3、4 是 snapshot 集合大小，不是 shared prefix；共 12×3×3=108 个选定 ensemble。

候选是每次训练保存的完整后半程快照。两个分支继承的共享前缀快照去重，仅计一个实际模型；去重前检查 calibration/validation NLL 完全相同。每种选择只看完整 calibration split（2,097,152 tokens）；validation 仅在选择完成后计算 ensemble NLL。评估混合概率而不是平均 NLL。

权重拟合按 q0《Primitives for Hyper-Epoch Pretraining》https://arxiv.org/pdf/2606.03938 的 Eq.2 与附录 B：softmax logits 参数化，AdamW LR=0.5、WD=0、gradient norm clip=1，300 full-batch steps，初始化 logits 为 seed 0 的 1e-4 标准差 Gaussian；未指定的 AdamW 参数采用 PyTorch 默认 betas=(0.9,0.999)、eps=1e-8。为数值稳定使用 float64 和逐 token 的共同 NLL shift，validation 用 logaddexp streaming。每个不同集合从相同确定性初始化独立拟合；批量计算独立集合以加速，梯度裁剪也逐集合独立执行。

方法定义：

1. Forward greedy：从 calibration NLL 最低的单快照开始，每轮枚举每个未选候选加入后的集合，对每个集合重新拟合权重，选 calibration NLL 最低者，直到 K=4；保留 K=2、3、4 的结果。
2. Full-fit top-k + refit：对全部去重候选完整拟合一次，按其权重排序取 top-K，再对截取的集合重新拟合。**最后这次 refit 是用户要求的公平集合评估；论文原本的 top-K 只归一化保留权重，并不 refit，二者应区分。**
3. Refit and prune：从全部候选开始，每次拟合当前集合，删除最小权重的一个，然后重新拟合剩余集合；重复直到 K=2，保留 K=4、3、2 的结果。每一步都重拟合，不是按最初全量权重固定排序。

主图 `reproduction/outputs/snapshot_selection/method_comparison.png` / `.pdf`：两列是 32/64 epoch 预算，三行是 K=2/3/4。三条彩色线对应三种方法；灰色虚线为这次相同 AdamW 配置下的全候选拟合参考，不限制推理模型数，不是先前 30-step EM 的评分。

整体上 greedy 与 iterative prune 更接近，没有一种方法始终胜出；full-fit top-k 在一些配置上明显较弱。以下为每个预算、集合大小在已测配置中的最低 validation NLL，仅作结果描述，并未用 validation 驱动集合选择：

| 训练预算 | K | shared prefix | 方法 | validation NLL |
|---:|---:|---:|---|---:|
| 32 | 2 | 32 | iterative_prune | 4.616099 |
| 32 | 3 | 32 | iterative_prune | 4.595085 |
| 32 | 4 | 32 | greedy | 4.585032 |
| 64 | 2 | 64 | greedy | 4.535699 |
| 64 | 3 | 64 | greedy | 4.514695 |
| 64 | 4 | 64 | greedy | 4.502494 |

完整 108 行结果见 `reproduction/outputs/snapshot_selection/comparison.csv` / `results.md`；各集合 snapshot 身份和拟合权重见 `selected_snapshot_weights.csv`。每个 case 另存候选 manifest、输入路径/大小/args SHA256、全候选权重、全部拟合缓存、选择/删除过程、环境和 Slurm 记录。源程序为 `reproduction/snapshot_selection.py`，汇总和独立审计为 `reproduction/snapshot_selection_report.py`。旧 NLL、训练结果和图表均保留。

自测验证已知二成员最优权重、批量与逐个拟合一致、概率混合目标和逐 token shift 不改变结果；CPU 独立使用原始 calibration NLL 以 log-space 重算全部 108 个结果，差异均小于 1e-9。所有拟合使用完整 calibration，无抽样近似。每个集合严格包含 K 个不同 snapshot，权重非负且归一化。

GPU 评分作业 22203（最大候选组探测）和 array 22204_0–22204_10（最多四张 H100 同时运行），各 1 GPU、8 CPU、32 GiB、1 小时时限，全部 COMPLETED、退出码 0:0。CPU 审计/绘图作业 22213 使用 dev 分区，2 CPU、8 GiB、无 GPU，耗时 33 秒，COMPLETED、退出码 0:0。实际逐作业时间与资源见各 case 的 `slurm_job.json`。

## 两种低成本 snapshot 筛选方法（2026-11-11）

在与上一节相同的 12 个配置、K=2/3/4 上新增 72 个 ensemble，拟合器、完整 calibration split、去重候选和优化初始化均保持一致。保存到 `reproduction/outputs/snapshot_selection_fast/`，旧结果不变。

- `gain_screen4`：从 calibration NLL 最低的单快照开始，每轮用当前完整拟合权重形成逐 token 概率 q，扫描所有未选候选，按 mean(p_i/q) 排序保留 top-4；只对这四个增广集合完整拟合，然后按 calibration NLL 选最优。每次加入后重新计算分数。有限差分自测验证导数为 1-mean(p_i/q)，共同 token 缩放不改变分数。
- `full_top4k_greedy`：全候选完整拟合一次，为每个目标 K 单独保留权重最大的 min(n,4K) 个候选，再在该池内运行原始 forward greedy（每个候选增广集合完整拟合）。当候选池覆盖全部 n 时，自动核对最终集合与原始 greedy 完全一致。

两种方法选择均不使用 validation。旧缓存中完全相同集合的拟合可以直接复用，避免重复 GPU 计算；因此本次增量运行时间不是公平的算法速度测试。记录的 cold-work proxy 忽略缓存复用，按每次 300-step 拟合约 4*S*m*T 的主要矩阵计算量，并加入 gain 扫描和当前 q 构造开销；不包含 IO、validation、launch 或单成员分数计算，属于计算量估计而非 wall-clock benchmark。

结果：top-4K 后贪心在 30/36 个结果中选中了与原始 greedy 相同的集合；gain-screen 在 15/36 个结果中相同。top-4K 质量更接近原始 greedy，gain-screen 明显节省拟合，但在某些点有可见性能损失，最差约 0.020745 nats。以每个预算、K 汇总的主要矩阵计算量计，gain-screen 为 greedy 的约 12%–25%，top-4K 后贪心约 51%–100%。本批候选数仅 16–40，4K 已接近全池，一些配置在 K=4 时筛选池就是全池，因此 top-4K 的省算力效果有限。

| 预算 | K | gain-screen 平均 NLL 差值 | gain-screen 计算量比例 | top-4K greedy 平均 NLL 差值 | top-4K greedy 计算量比例 |
|---:|---:|---:|---:|---:|---:|
| 32 | 2 | +0.003426 | 0.236 | +0.000895 | 0.941 |
| 32 | 3 | +0.000604 | 0.245 | +0.000037 | 0.854 |
| 32 | 4 | +0.001599 | 0.254 | +0.000000 | 1.000 |
| 64 | 2 | +0.000927 | 0.115 | -0.000132 | 0.714 |
| 64 | 3 | +0.000687 | 0.117 | +0.000000 | 0.512 |
| 64 | 4 | +0.000950 | 0.119 | +0.000051 | 0.526 |

差值为新方法减原始 greedy，正值更差。配置间平均仅作描述，没有多 seed 稳定性估计。

合并五种方法的新图为 `five_method_comparison.png` / `.pdf`，计算量图为 `work_comparison.png` / `.pdf`。数据见 `comparison.csv`、`summary.json`、`work_proxy.csv`；集合和权重见 `selected_snapshot_weights.csv`，逐轮筛选分数/候选池和结果见每个 case 的 `results.json`。源程序为 `reproduction/snapshot_selection_fast.py`，汇总程序为 `reproduction/snapshot_selection_fast_report.py`。后者独立以原始 calibration NLL 重算全部 180 个 ensemble（含旧 108、新 72），差异均小于 1e-9。

评分作业 array 23301_0–23301_11 最多四张 H100 并行，每组 1 GPU、8 CPU、32 GiB、30 分钟时限；全部 COMPLETED、退出码 0:0。CPU 审计/绘图作业 23310 使用 dev 分区、2 CPU、8 GiB、无 GPU，47 秒完成，COMPLETED、退出码 0:0。

## U=20M、N≈100M、64 model-epochs 的三方法比较（2026-11-11）

新训练设置使用 FineWeb/GPT-2 tokenizer，U=20,000,000；论文非 embedding 参数 N=100,835,328，depth=11、width=704，实际总参数 348,735,574。沿用 pinned upstream commit，不修改上游文件；PyTorch 2.14、SDPA fallback 与之前环境一致。候选为各 recipe 后半程逐 epoch 快照，共同前缀的重复快照去重。

64 表示总训练预算：prefix p=32、40、48、56 时成员完整 recipe R=(64+p)/2，两个尾部分别长 (64-p)/2；prefix=64 是单轨迹 64 epoch。各组共同 seed=0，分支 seed=0/1，继承完整权重与 optimizer 状态，不重启 schedule。global batch=491,520 tokens，每 epoch 40 updates，实际使用前 19,660,800 个目标 tokens；每组共 2560 updates、1,258,291,200 training tokens，不含独立 batch 探测及验证/编译开销。

数据由已有按顺序 staged 的 FineWeb prefix/tail parquet 经作者原始切分逻辑准备，无新下载或替代随机数据。20M train 的前 10M 与旧 train 逐字节一致，validation 和 calibration 的 SHA256 与旧数据一致。数据及 hashes 位于 `reproduction/outputs/u20_n100_b64/data/` 和 `data_manifest.json`。

| Prefix | 成员 R | 每分支尾部 | eLR | WD | 去重候选 n | K=2 池大小 | K=3 池大小 | K=4 池大小 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 48 | 16 | 0.3833 | 0.9365 | 40 | 10 | 4 | 4 |
| 40 | 52 | 12 | 0.3870 | 0.9873 | 38 | 9 | 4 | 4 |
| 48 | 56 | 8 | 0.3904 | 1.0370 | 36 | 9 | 4 | 4 |
| 56 | 60 | 4 | 0.3937 | 1.0850 | 34 | 8 | 3 | 4 |
| 64 | 64 | 0 | 0.3967 | 1.1320 | 32 | 8 | 3 | 4 |

全部使用对应 U、N、完整 R 的论文 HP transfer 公式；不是额外做超参数搜索。batch=20 和 40 均先通过独立 Slurm 三步探测，峰值显存分别约 30.5/57.1 GB；正式使用 device batch=40、梯度累积=6，从头训练，不复用探测权重。

对 K=2、3、4 比较：Forward greedy、Full-fit top-K + refit、Full-fit top-floor(n/K²) + greedy。最后一种若 floor(n/K²)<K 则不能选足 K 个，因此按开始时说明使用 min(n,max(K,floor(n/K²)))。各集合使用与此前相同的 q0 softmax/AdamW 拟合：完整约 2.1M calibration tokens、300 full-batch steps、LR=0.5、WD=0、clip=1、float64 和固定初始化。集合选择及权重拟合仅看 calibration；validation 只在选择完成后报告。

主图 `reproduction/outputs/u20_n100_b64/selection/method_comparison.png` / `.pdf` 的三面板分别对应 K=2/3/4，横轴为 shared prefix，顶部为成员完整 recipe R；灰色线是不限制推理快照数的全候选拟合参考。

这轮所有配置下，第三种方法最后选中的集合及权重恰好与第二种方法相同，红线与橙线完全重合。K=4 时池大小被夹到 4，这种重合由定义决定；K=2 及前几个 K=3 点则是实际贪心筛选的结果。K=2 三种方法也全部一致。K=4 Forward greedy 在全部五个前缀上更低；K=3 的差异很小，prefix=40/48 时 top-based 两方法略好，prefix=56/64 时 greedy 更好。

单轨迹 prefix=64 的 NLL：

| K | Forward greedy | Full-fit top-K + refit | Full-fit top-n/K² + greedy |
|---:|---:|---:|---:|
| 2 | 4.046555 | 4.046555 | 4.046555 |
| 3 | 4.023277 | 4.029663 | 4.029663 |
| 4 | 4.011348 | 4.016668 | 4.016668 |

完整 45 个结果见 `selection/comparison.csv` / `results.md`，集合身份和权重见 `selected_snapshot_weights.csv`。每组保存训练源码、计划、环境、共享 checkpoint（二叉组）、逐 token NLL，选择阶段保存全部拟合缓存、全量权重、逐轮选择过程和输入 manifest。训练检查覆盖 U、N、架构、HP、完成步数、snapshot cadence、文件大小、有限值和共享快照一致性；CPU 独立以原始 calibration NLL 重算全部 45 个 ensemble，误差均小于 1e-9。仅使用一次共享初始化，曲线小差异未做多 seed 显著性检验。

代码为 `reproduction/prepare_u20.py`、`reproduction/u20_n100.py`、`reproduction/u20_n100_selection.py`、`reproduction/u20_n100_report.py`。轻量状态查看为 `python3 reproduction/monitor_u20.py`。旧模型和实验产物保持原路径。

Slurm：数据准备 23361（CPU dev，50 秒）；batch 探测 23362/23363（各 1 H100）；正式训练与选择 array 23364_0–23364_4（五张 H100 并行，均在 llm-node03，每组 8 CPU、64 GiB、3 小时时限），耗时依次为 1:06:20、1:05:42、1:04:27、1:04:00、1:03:09；CPU 审计/绘图 23369（dev、2 CPU、8 GiB、无 GPU、15 秒）。全部 COMPLETED、退出码 0:0。各组真实命令、代码 SHA256、资源和日志路径见 `slurm_job.json`，日志为 `slurm-<JobID>.out`。

## U=10M、N≈50M、128 model-epochs：仅 Forward greedy（2026-11-11）

沿用总训练预算的口径：shared prefix=80、96、112 时分别接两个 24、16、8 epoch 尾部，成员完整 recipe 分别为 104、112、120 epoch；prefix=128 为 seed 0 的单轨迹 128 epoch。共享初始化 seed=0，分支数据顺序 seed=0/1，分叉继承完整模型及 optimizer 状态，schedule 不重启。N=50,921,472（论文非 embedding 口径），depth=8、width=512，实际总参数 179,700,752。每组共 2560 optimizer updates、1,258,291,200 training tokens，不含验证/编译；global batch=491,520 tokens，device batch=40、梯度累积=6，每 epoch 20 steps。

复用已校验的原 U=10M FineWeb token 文件，数据及 validation/calibration 不变；每组在计算节点核对文件大小和 SHA256。使用同一 pinned upstream commit、项目 .venv / PyTorch 2.14、SDPA fallback。每个成员从第一步使用相应 U、N、完整 recipe R 的 HP transfer 公式，不做额外超参数搜索。正式训练未重新下载数据，旧产物保持原路径。

| Prefix | 完整 R | 分支尾部 | eLR | WD | 去重候选 snapshots |
|---:|---:|---:|---:|---:|---:|
| 80 | 104 | 24 | 0.7045 | 2.1730 | 76 |
| 96 | 112 | 16 | 0.7108 | 2.2820 | 72 |
| 112 | 120 | 8 | 0.7167 | 2.3880 | 68 |
| 128 | 128 | 0 | 0.7223 | 2.4920 | 64 |

只测 Forward greedy，K=2、3、4：从 calibration NLL 最低的单个快照开始，每轮枚举所有未选候选加入后的集合，逐集合完整拟合权重，再按 calibration NLL 选最优。权重拟合保持与此前一致：完整 calibration tokens、softmax logits、AdamW LR=0.5、WD=0、clip=1、300 full-batch steps、float64 和固定 Gaussian 初始化。共同前缀快照先核对相同再去重，每个 K 占用 K 个不同 snapshot。没有额外拟合完整候选池，也没有评估其他选择方法。validation 仅用于最终报告。

| Shared prefix | K=2 NLL | K=3 NLL | K=4 NLL |
|---:|---:|---:|---:|
| 80 | 4.453783 | 4.427657 | 4.414658 |
| 96 | 4.450408 | 4.425965 | 4.412193 |
| 112 | 4.448443 | 4.424391 | 4.411895 |
| 128 | 4.445005 | 4.420554 | 4.406802 |

三个 K 下均是完整单轨迹 prefix=128 最好，相比 prefix=80 改善约 0.007–0.009 nats。各配置仍只测了一次共同初始化，不能将小差异解释为统计显著。图中三条曲线分别对应集合大小 K=2、3、4，全部是 Forward greedy；顶部横轴标注成员完整 recipe 长度，避免与单条训练轨迹的 learning curve 混淆。

产物在 `reproduction/outputs/u10_n50_b128/`，图为 `selection/forward_greedy.png` / `.pdf`，汇总为 `selection/comparison.csv` / `results.md`，成员身份和权重为 `selected_snapshot_weights.csv`。每组保留计划、生成 trainer、环境、共同 checkpoint（二叉组）、完整逐 token NLL、拟合缓存、候选 manifest 和贪心选择路径。检查覆盖训练 U/N/架构/HP/完成步数、快照数量和 cadence、NLL 文件大小与有限值、共享快照相等、K=2/3/4 集合严格嵌套以及权重归一化；CPU 独立以原始 calibration NLL 重算全部 12 个 ensemble，差异均小于 1e-9。

代码：`reproduction/u10_n50_b128.py`、`reproduction/u10_n50_b128_selection.py`、`reproduction/u10_n50_b128_report.py`；轻量日志状态查看为 `python3 reproduction/monitor_u10_n50_b128.py`。正式资源为 4 张 H100 并行，每组 1 GPU、8 CPU、64 GiB、2 小时时限。Slurm array 23379_0–23379_3 在 llm-node05 执行，耗时依次为 42:41、42:07、41:28、40:40，全部 COMPLETED、退出码 0:0；CPU 审计/绘图 23383 使用 dev 分区、2 CPU、8 GiB、无 GPU，9 秒完成。真实提交命令、代码 SHA256、资源和日志路径见每组 `slurm_job.json`；日志为 `slurm-<JobID>.out`。

### 四个完整 recipe 的实际训练曲线（2026-11-12）

`reproduction/plot_u10_n50_b128_training.py` 解析上述四个作业的原始日志和 args.json，将 R=104、112、120、128 的真实轨迹叠图：`reproduction/outputs/u10_n50_b128/training_curves.png` / `.pdf`，原始数据为 `training_curves.csv`，已测 calibration 最低点汇总为 `training_curves_summary.json`。上排为全程训练 NLL 和后段放大，下排为 validation/calibration NLL；颜色区分 recipe，实线为共同前缀/seed 0，虚线为分叉后的 seed 1，圆点与淡色竖线标出分叉点。共享部分仅画一次，解析并检查共 512 个实际训练 model-epochs。

训练 NLL 为每轮最后一个 optimizer batch 的日志值，不是全训练集均值；held-out 仅覆盖每个 recipe 的后半程（分别从第 53、57、61、65 epoch 开始），前半程没有补造或插值。约第 53/57/61/65 epoch 的训练 loss 下降对应切入 cyclic schedule，不是第 80/96/112 epoch 分叉所致。图显示后段训练 loss 继续降低，而已测 held-out NLL 后期回升。CPU 绘图作业 23385，无 GPU，COMPLETED、退出码 0:0，耗时 6 秒。

## 原论文 2610.37842 selection 核对与最新组重评分（2026-11-16）

核对论文附录 B.5 与 pinned upstream `score.py`：原 selection 扫描 recency-based（每条 run 最后若干快照，配多种权重）和 quality-based（全候选按单体 calibration NLL 排序，配等权）策略，仅在最有希望的 subset sizes 上进一步用 calibration 最大似然拟合权重，最终按 calibration loss 选策略并报告 validation。它不要求最终只保留 K=2/3/4。后期实验按用户要求改用了另一篇 q0 论文的 softmax/AdamW 目标与固定 K 的 greedy/top-k 策略，不能把那些结果称作原论文 selection 的复现。

已有原官方流程结果：U=10M、N≈30M、每条 R=16 时，M=1 为 4.789692（last7-age-decay2），M=2 为 4.738853（last4-fitted），增加独立轨迹有收益但训练预算翻倍。相同总预算 32 model-epochs 下，1×32 为 4.565218（last16-fitted），仍优于独立 2×16 的 4.738853。对应文件是 `reproduction/outputs/transfer/audit_scores_float64.csv` 和 `reproduction/outputs/budget32/single32/scores.csv`。

本次不重训模型，对最新 U=10M、N≈50M、128 model-epochs 的四组缓存 NLL 补跑同一个 pinned 官方 scorer，仅把 np.float32 改成 np.float64 以避免下溢；recency/quality 候选、全部启发式权重、EM shortlist 和 30-step EM 保持原实现。共享前缀快照按原每条 run 历史保留（与早期官方 branch scores 的口径一致），其重复权重可合并成同一个模型，表中额外列出实际不同 snapshot 数。不同大小集合之间不满足相同推理预算，因此不能用官方分数和固定 K 分数的差值单独衡量 selection 算法质量。

| Shared prefix | 官方策略 | 实际不同 snapshots | 官方 validation NLL | 原 Forward greedy K=4 |
|---:|---|---:|---:|---:|
| 80 | last51-fitted | 75 | 4.378675 | 4.414658 |
| 96 | last55-fitted | 71 | 4.378748 | 4.412193 |
| 112 | last59-fitted | 67 | 4.377231 | 4.411895 |
| 128 | last63-fitted | 63 | 4.371283 | 4.406802 |

换回原 scorer 后，prefix=128 单轨迹仍最好，未观察到共享二叉组胜出。这里仅 selection 对齐，训练设计仍不是论文的独立 deep ensembles：论文各 trajectory 具有不同随机初始化和数据顺序，而后三组共享很长的权重与动量历史。我们还没有在 U=10M/N≈50M/总预算128 下训练独立 2×64 对照。论文的拟合 grid 从 U=25M 起，我们的 U=10M/20M 也属于公式外推，因此不能把未看到等算力优势单独归因为 selection。

评分代码 `reproduction/rescore_original_selection.py`，产物在 `reproduction/outputs/u10_n50_b128/official_selection/`，汇总 `comparison.csv` / `.json`。各 case 保存精度修正后的 scorer、上游与执行源码 SHA256、命令、manifest 和 scores.csv。CPU array 31072_0–31072_3 使用 dev 分区、每组4 CPU/32 GiB、最多2组并行、无 GPU；全部 COMPLETED、退出码 0:0，耗时分别 2:37、2:51、2:16、1:23。论文来源：https://arxiv.org/pdf/2610.37842 ，附录 B.5、C.1、D.1。

## U=20M：独立 M=2 在相同训练预算下胜出（2026-11-16）

本次按原论文的 independent deep ensemble 定义执行：两条轨迹各自使用不同随机初始化和数据顺序，没有共享前缀。固定 U=20,000,000、N=100,835,328（论文非 embedding 口径，d=11、width=704；实际总参数348,735,574），比较单轨迹1×128与独立轨迹2×64。预算、seeds、架构、HP transfer和官方 selection 在新训练启动前写入 `reproduction/outputs/independent_u20/plan.json`，没有按 validation 改 seed 或 selection。

选择128 model-epochs的动机是论文 §6.2 的经验阈值 C₂≈1.4×10⁴U^1.9：U=20M 时约1.04×10¹⁸ FLOPs，本配置名义训练预算约1.55×10¹⁸。该阈值针对联合分配的经验规律，不保证固定 N 的单次比较胜出。U=20M略低于原拟合网格的最小U=25M，属于小规模外推实验。原公式对此固定 N 对照预测约0.01078 nats收益，预测不作为实验结果。

两边均使用原HP transfer：R=64时eLR=0.3967、WD=1.132；R=128时eLR=0.4311、WD=1.789。global batch=491,520、device batch=40、accumulation=6，每epoch40 updates，两边合计均为5,120 updates、2,516,582,400 training tokens，实际按整步计算的6NT约1.52256×10¹⁸ FLOPs，不含评估和编译。复用先前已完成的U20M/d11/R64/seed0完整独立轨迹，只新训R64/seed1和R128/seed0；复用轨迹的stage=single、start_step=0及源码检查记录见 `reuse_audit.json`。

两边候选均为64个snapshots（R128后半程64个，或两条R64各32个），使用同一pinned upstream `score.py`，保留原recency/quality扫描、权重策略、shortlist和30-step EM。仅将np.float32改成np.float64防止下溢，并被动记录最终集合和权重。calibration选集合与权重，validation只报告成绩；不限制K=2/3/4。

| 配置 | 总model-epochs | 官方策略 | 最终snapshots | Validation NLL |
|---|---:|---|---:|---:|
| 1×64，seed0（低预算参考） | 64 | last32-fitted | 32 | 3.978411028 |
| 1×64，seed1（低预算参考） | 64 | last32-fitted | 32 | 3.975389052 |
| **独立2×64，seeds0/1** | **128** | **last30-fitted** | **60** | **3.928518015** |
| 1×128，seed0 | 128 | last63-fitted | 63 | 3.947783646 |

相同训练预算下，M=2改善0.019265631 nats，对应perplexity下降1.9081%。calibration NLL也由3.989248380降至3.970934502。M=2选各轨迹第35–64 epoch，seed0/1总权重分别0.494252635/0.505747365；M=1选第66–128 epoch。CPU独立从原始逐token NLL用logaddexp重算四组混合概率，calibration与validation均与官方记录相差小于1e-9。参数、cadence、文件大小、有限值及权重归一化均通过检查。

这提供了U=20M、固定N≈101M时M>1在相同训练预算下更好的实例；只有一条128-epoch baseline seed，不代表已测seed方差，也不是对全模型尺寸联合最优性的证明。此前shared-prefix结果和本次设计不同，且同时改变了预算和selection，不能仅把胜出归因于selection。

产物：`reproduction/outputs/independent_u20/results.json`、`comparison.csv`、`comparison.png` / `.pdf`、`selected_snapshot_weights.csv`；各评分目录保存输入CSV、上游/执行源码哈希、实际seeds和最终selection。代码：`reproduction/independent_u20.py`、`independent_u20_score.py`、`monitor_independent_u20.py`，Slurm脚本位于 `reproduction/slurm/independent_u20*.sh`。新训练保持作者trainer，仅添加禁止覆盖已有目录的保护；未修改共享环境。

Slurm GPU array 31091_0/31091_1各用1张H100、8CPU、64GiB，在llm-node02并行，耗时分别1:03:15和2:02:26。CPU评分31093/31094及审计绘图31095使用dev分区、4CPU、32GiB、无GPU，耗时分别3:26、1:49、0:39。五个作业均COMPLETED、退出码0:0；详见 `slurm_accounting.txt`、各case的 `slurm_job.json`、`scoring_jobs.json` 和 `slurm-<JobID>.out`。旧实验产物保持原路径。


## U=20M：N*(C,I,M) 初始扫描（2026-11-17，已完成）

本轮按 `reproduction/plans/u20_cim_20261117/PLAN.md` 执行。固定完整20,000,000个训练目标位置，N=29,933,568/50,921,472/100,835,328/214,179,840（论文口径），C=5e16/1e17/2e17，M=1/2/4，I=.6/1.2/2.4 GFLOPs/token。attention和输出层均计入固定架构FLOPs口径，2048窗口、KV-cache稳态解码；dense-mask硬件执行上界另列，不把有效边FLOPs冒充实测硬件指令。数据、架构、完整 recipe、HP law、seeds及selection均预先固定。

36个(C,M,N)组中32个满足每轨迹至少完整读取20M一遍；相同(N,C/M,seed)复用，实际只新训48条独立初始化/数据顺序轨迹（原需70条），无共享训练前缀。训练使用全量尾段mask、真实短batch和非整数终点，后半程完整1epoch cycles加最后缩短cycle，全部达到各自LR floor。沿用pinned作者模型、Muon/AdamW及HP transfer，使用原环境SDPA。保存202张model snapshots及其FP32正确token logp，合计约9.10GiB的held-out缓存；没有复用旧trimmed-U训练作为新网格点。

对matched/native两个候选池都评估weighted greedy、Paper-converged、Paper-30，共576个结果。weighted greedy每次尝试添加候选均完整联合拟合整个集合的非负和为1权重，不是等权选集后refit。拟合使用完整2,097,152 calibration tokens、FP64、等权初始化、SLSQP（2000步，上限重试10000步），必要时最多20步active-simplex Newton精修；2143个提交的simplex fits全部通过KKT gap<=1e-7，最大gap=9.9947e-8。Paper为施加相同推理约束、相同候选池后的原论文策略适配；保留30步EM版本，另给共同收敛求解器版本。所有I、方法、池共用同一批模型前向缓存。

主结果（weighted greedy、matched池；三个I下的最佳格点相同）：

| C (FLOPs) | M=1 的 N* | M=2 的 N* | M=4 的 N* |
|---:|---:|---:|---:|
| 5e16 | 29.9M* | 29.9M* | 29.9M* |
| 1e17 | 29.9M* | 29.9M* | 29.9M* |
| 2e17 | 50.9M | 29.9M* | 29.9M* |

*表示最小测试规模边界，不代表已找到连续N上的真正最优。27组(C,I,M)中24组为边界最优；三个I下选中的格点没有变化，但ensemble大小和NLL可变化。最低C只有1种有效推理容量状态、中间C有2种、最高C有3种，因候选池上限而退化，不能把这些重复点当独立I效应证据。

例如C=2e17、I=2.4G时，各M自行选择N后的结果：

| M | N* | 每轨迹R | 实际k | Validation NLL |
|---:|---:|---:|---:|---:|
| 1 | 50.9M | 28.862003 | 15 | 4.115401 |
| 2 | 29.9M | 24.603341 | 25 | 4.136419 |
| 4 | 29.9M | 12.301670 | 15 | 4.197295 |

固定N=29.9M时，该点M=2优于M=1（4.136419 vs 4.145472），但允许选N后M=1的50.9M更好，体现固定N比较不能替代联合模型规模选择。主池中Paper-converged、Paper-30相对weighted greedy均为0/27个最佳N改变；天然池相对matched池也为0/27改变。单点validation差异并非全同：Paper-converged减greedy范围约[-0.0000622,0.026734] nats，26/96点greedy更低、2点略高、68点在1e-6内相同；算法改变loss不等于改变网格最优规模。

按calibration选择N与validation曲线的argmin一致；只评价每块末256位置也未改变这27组的最优格点。1000次paired block bootstrap的格点argmin频率均为1.0，但仅条件于本次已训练模型和权重，不包含seed方差、calibration重拟合方差，也不是“真实最优N概率100%”。本轮只有一套嵌套seed bundle，无新增独立test或外推验证。U20M及若干短recipe是原HP law的外推，N*只是在此recipe/架构/候选规则下的格点最优，因此没有拟合或宣称scaling law。

所有选中概率混合从原始logp独立重算calibration/validation NLL，误差<=1e-9；全部404份cache校验和通过。完整模型cached decode在FP32（禁TF32）下最大/平均NLL误差3.81e-6/1.50e-6；BF16因kernel形状数值差异为0.03576/0.005517，主指标沿用论文packed teacher-forcing NLL，I为稳态窗口2048的成本。尾批梯度归一化FP32相对误差<6.4e-7。optimizer eager恢复测试逐位一致；101M pilot从第28步磁盘恢复，编译轨迹重叠batch loss差异<1e-3，不宣称整条BF16轨迹逐位一致。

产物在 `reproduction/outputs/u20_cim/report/`：`selection_comparison.png/.pdf`、`N_star.png/.pdf`、`loss_vs_I.png/.pdf`、`training_curves.png/.pdf`；各方法与池独立的loss–N图；`comparison.csv`、`optima.csv/.json`、`members.csv`、`method_comparison.json`、`summary.json`。每点包含R、实际k、实际I、训练FLOPs、权重、trajectory及snapshot epochs来源；完整路径、全部fit证书、cache audits与model/checkpoint保留在上级目录。`jobs.json`、`execution_receipt.json`、`source_versions.json`、`implementation_notes.json`及`frozen_plan/`给出命令、环境、版本、口径与恢复说明。

87个作业记录最终均COMPLETED、退出码0:0。实际总分配5.5667 GPU-hours、8.4978 CPU-only core-hours；首次allocation到最后结束为01:02:06–02:40:06（Asia/Shanghai），1小时38分。主训练最多4张H100并行；GPU gate 31172、pilots 31174–31177、44任务训练array 31181、CPU benchmark 31178、集成检查31182、32任务selection array31187、KV审计31189/31262、报告31188/31263。第二次报告只清理log轴minor labels，没有重训或重新拟合权重。计数的唯一canonical训练量2.7999878e18 FLOPs；恢复重放、验证、编译与IO开销另体现在实际Slurm资源中。旧实验产物保留原路径。

## U=20M：16–51M 五规模细扫（2026-11-17，已完成）

在初扫的29,933,568与50,921,472之间及下方加入N=16,023,552/22,241,280/39,395,328（depth4/5/7，width=64d，head_dim64），五个规模仍属于同一架构族。muP base width固定384，新增readout倍率依次1.5/1.2/0.857142857；没有将小模型重新定义为base。U20M和depth4/5属于原HP law网格外推，未按validation重新调参。冻结表在 `reproduction/plans/u20_cim_fine/`。

C/M/I、完整20M训练目标位置、非整数训练终点、cycle schedule、HP transfer及FLOPs口径沿用初扫。45个(C,M,N)组全部可行；相同(N,C/M,seed)复用，共75条独立trajectory，其中30条及18组selection直接复用旧30M/51M结果，新训45条。总557张snapshots，新增395张；每张对完整calibration/validation缓存FP32正确token logp，全部方法与推理预算共享。新训练名义unique compute为2.25e18 FLOPs，合并后3.75e18；实际按整行终点的值见report/summary.json。

主结果为matched池、逐候选联合拟合的weighted greedy。下表每格按I=.6/1.2/2.4 GFLOPs/token依次列出最佳N（M参数）：

| C (FLOPs) | M=1 | M=2 | M=4 |
|---:|---:|---:|---:|
| 5e16 | 29.9 / 29.9 / 29.9 | 16.0 / 16.0 / 16.0 | 16.0 / 16.0 / 16.0 |
| 1e17 | 29.9 / 29.9 / 29.9 | 29.9 / 22.2 / 22.2 | 16.0 / 16.0 / 16.0 |
| 2e17 | 50.9 / 50.9 / 50.9 | 29.9 / 29.9 / 29.9 | 29.9 / 22.2 / 22.2 |

相对初扫，13/27组最优N下移。最明显的是低预算多trajectory：C5e16的M2/M4和C1e17的M4，由29.9M改为16M，validation NLL分别改善0.260365/0.357965/0.242601 nats。单trajectory仍随C选29.9M→29.9M→50.9M。固定C提高M通常对应更小的最佳单模型；但在本次离散网格上，允许各M自行选N后，九组(C,I)比较的最低loss仍都来自M=1，不能据此宣称M>1在联合最优配置上胜出。

I也出现格点影响：C1e17/M2和C2e17/M4从I=.6的29.9M变为I≥1.2的22.2M。不过前者22.2M比29.9M仅好0.000462465 nats（I2.4），paired block bootstrap的差值95%区间包含0，22.2M的条件argmin频率0.94；后者I2.4改善0.000771876、条件频率0.998。这些bootstrap只条件于同一套训练结果与已拟合权重，不包含seed、calibration重拟合或独立test不确定性。按calibration选择N与主validation格点argmin全部一致；仅看每块末256位置时有3/27点的最优N不同。

selection确实能影响最佳N：C2e17/I.6/M1下，weighted greedy选50.9M（NLL4.141532586，39.4M为4.144279205），Paper-converged和Paper-30均选39.4M（4.165223137，50.9M为4.168266539）；其余26/27点不变。这里是相同训练、候选池、推理预算上的策略比较。matched→native池另有3/27点改变N，集中在22.2M与29.9M的微小差异，故不把它们解读成稳健的连续最优规模规律。

9/27点落在16M下边界，仍可能需要更小N；另3/27点位于本次细扫51M上界，但初扫的101M/214M结果已有更高loss。五点曲线仅连接实测格点，不等于连续最优或外推验证；目前不拟合scaling law。

权重求解仍为完整2,097,152 calibration tokens、FP64、uniform初始化、SLSQP及同一KKT gap<=1e-7认证。为加速矩阵运算，先以Slurm31327在真实全量calibration上验证k2/8/24的CPU/GPU解：loss差异<1e-9、最大权重差<3.5e-15、30步EM loss差异<1e-10。此后待启动selection使用GPU，原运行中的CPU任务3/15/33保持；精度、目标、求解器和停止门槛未变。ordered候选列表完全一致的matched/native池复用同一份审计结果。训练代码与common模块哈希自启动保持不变，初始和最终源码分别归档source/、source_final/；旧实验目录未改动。

产物在 `reproduction/outputs/u20_cim_fine/report/`：`selection_comparison.png/.pdf`（两种策略、三个M与全部C/I）、六张独立方法/候选池loss–N图、`N_star.png/.pdf`、`loss_vs_I.png/.pdf`、`training_curves.png/.pdf`、`refinement_comparison.csv/.json`、`comparison.csv`、`optima.csv/.json`、`members.csv`。每点均含R、实际k/I、权重及snapshot/seed来源；报告独立复核混合概率、cache校验和和权重约束。资源、实际命令和完成状态见上级目录jobs.json、slurm_accounting.txt、execution_receipt.json。

最终76个新增Slurm作业记录全部COMPLETED、退出码0:0；gate31284、pilots31285–31287、cache/gradient audit31288、42任务训练array31289、27任务selection array31290、GPU拟合一致性31327、报告31291。新增分配6.973889 GPU-hours、5.323333 CPU-only core-hours，2026-11-17 13:38:42–15:24:54（Asia/Shanghai），墙钟1小时46分12秒。GPU时间包括训练、gate/审计与加速selection，不重复计入已复用旧训练用量。1114份snapshot缓存校验和全部通过，9935份simplex fits（包含2009份旧证书复用）均满足gap<=1e-7，最大gap9.99757e-8。完整新旧合并canonical unique训练量3.749982979e18 FLOPs。

## U20M 高预算扩展：C=4e17/8e17，depth7/9/11（2026-11-17，已完成）

按用户最终选择运行N=39,395,328/64,806,912/100,835,328，M=1/2，I=.6/1.2/2.4 GFLOPs/token。先前讨论的其他depth组合均在GPU训练提交前撤回。U20M完整数据、架构族、muP base384、HP transfer、非整数终点、half-flat/half-epoch-cycle recipe和三种selection方法沿用上轮，不新增调参。计划与完整配置位于reproduction/plans/u20_cim_high/。

12组配置均可行，原需18条轨迹，经复用化为15条；复用先前d7/d11的B2e17/seed0，其余13条新训，新增名义compute5.6e18 FLOPs，全部15条合计6e18。381张snapshots，其中27张复用；216条评估记录覆盖matched/native池、weighted greedy/Paper-converged/Paper30。训练和selection数组均无并发节流，按实际可用资源调度，每项1GPU，未改变为分布式训练器。

主结果（weighted greedy、matched池；每行均允许各M自行从这三个N中选最优）：

| C | I (G/token) | M1最佳N | M1 NLL | M2最佳N | M2 NLL |
|---:|---:|---:|---:|---:|---:|
|4e17|.6|64.8M|4.088529|39.4M|4.089218|
|4e17|1.2|64.8M|4.058253|39.4M|4.074489|
|4e17|2.4|64.8M|4.045630|64.8M|4.065708|
|8e17|.6|64.8M|4.055190|64.8M|4.048045|
|8e17|1.2|64.8M|4.022705|64.8M|4.008391|
|8e17|2.4|64.8M|4.008570|64.8M|3.993404|

在C8e17时，M2相对M1改善0.007144/0.014314/0.015166 nats，三个I下两边最优N都为64.8M，是本次已测试网格内独立M2的等训练预算优势；每轨迹R从M1的90.4992降为M2的45.2495488，实际k同为3/7/15。它不同于此前仅固定N的优势比较，但依然只有一套seed bundle，不能宣称全架构/连续N或独立seed验证后的全局优势。C4e17/I.6的M1、M2差距只有0.000689 nats；低I的M2最优39.4M在本轮下边界，需保留边界说明。U20M和部分长R组合为原HP law外推，无新独立test或外推验证。

主图selection_comparison.png/.pdf已逐点标实际k，实线weighted greedy、虚线论文式启发候选/shortlist加收敛拟合；后者并非每个候选集合均refit。报告还给出每个方法/候选池单独的loss–N图、optima.csv/.json、comparison.csv、members.csv、seed0单snapshot validation曲线。路径reproduction/outputs/u20_cim_high/report/。

762份snapshot缓存校验和、独立概率混合loss审计和6422份simplex拟合证书均通过，最大KKT gap9.999476e-8。完整模型FP32 cached-decode和不等长microbatch梯度审计通过。28个新增Slurm作业记录均COMPLETED、退出码0:0：gate31390、13任务训练array31391、全架构审计31392、12任务selection array31393、报告31405。新增分配11.009167 GPU-hours、0.568889 CPU-only core-hours，16:13:08–18:37:12（Asia/Shanghai），墙钟2小时24分4秒。详见jobs.json、protocol.json、source/、frozen_plan/、slurm_accounting_final.txt和execution_receipt.json；旧结果保持原路径。

## 已有五档 C 的推理预算补测（2026-11-17）

复用 U20M 五规模细扫与高预算扩展的训练模型、逐token logp、候选规则和权重目标：C=5e16/1e17/2e17 新增 I=.15/.3 GFLOPs/token；C=4e17/8e17 新增 I=.3/4.8。无新训练、无新调参，matched/native 池及 weighted greedy/Paper-converged/Paper30 三方法均保留。新增114个(C,I,M,N)组、684条方法/池评估，与既有结果合并共1710条。新增结果分别在 `u20_cim_fine/selection_i015`、`selection_i030` 和 `u20_cim_high/selection_extra_i`，旧selection与report未覆盖。

主结果按calibration选择N，表格单元为最佳N（百万参数）/实际k：

| C | I (G/token) | M1 | M2 | M4 |
|---:|---:|---:|---:|---:|
|5e16|.15|29.9 / 2|16.0 / 4|16.0 / 4|
|5e16|.3|29.9 / 4|16.0 / 8|16.0 / 4|
|1e17|.15|29.9 / 2|29.9 / 2|16.0 / 4|
|1e17|.3|29.9 / 4|29.9 / 4|16.0 / 8|
|2e17|.15|29.9 / 2|29.9 / 2|16.0 / 4|
|2e17|.3|39.4 / 3|29.9 / 4|29.9 / 4|
|4e17|.3|39.4 / 3|39.4 / 3|未测|
|4e17|4.8|64.8 / 23|64.8 / 23|未测|
|8e17|.3|39.4 / 3|39.4 / 3|未测|
|8e17|4.8|100.8 / 19|64.8 / 30|未测|

C2e17/M1随I=.15→.3→.6G，最优N从29.9→39.4→50.9M，说明原I≥.6时的弱I效应不能直接外推到更紧推理约束。C4e17/I.3G下M2比M1改善0.010344751 nats（4.122532136 vs 4.132876888）；C8e17/I4.8G下M2改善0.014753950（3.986692591 vs 4.001446541），M1此时选本轮上边界100.8M。C8e17/I.3G下M1仅比M2低0.000656039。仍是单套seed、离散格点和固定候选规则的条件结果，不代表连续最优或独立seed验证；I是预算上限，不要求用满。

产物在 `reproduction/outputs/extra_inference/`：matched/native两张5×5合并图（PNG/PDF，逐点标k）、comparison.csv、optima.csv、delta_vs_I06.csv、summary.json、source/及submission.json。检查覆盖全部19753份拟合证书，最大gap=9.999476e-8，以及混合概率审计记录、权重归一化和实际推理预算约束。GPU数组31541（45项）、31546（45项）、31547（12项）全部COMPLETED/0:0，合计1.910278 GPU-hours；31547后段并发上限由4调为8。最终CPU报告31654，COMPLETED/0:0。初次误提交31536已取消；串行小文件读取较慢的CPU报告31560取消后改为并行读取重跑31654，未重算训练或selection。31656仅调整图例排版。详见slurm_accounting.txt及execution_receipt.json。

### I 对最优 N 的影响：补测后的条件分析（2026-11-17）

`reproduction/analysis/analyze_inference_n.py` 使用上述1710条评估，主分析以matched/weighted greedy按calibration选择N，固定C/M研究I效应，共13个C/M条件、65个最优格点。52次相邻I增大中，N上移8次、下移2次、不变42次。固定C/M去均值后的log-log平均弹性0.06826，分条件范围[-0.12856,0.27118]，不支持统一单调关系。26/65点位于各轮N网格边界，20/65点已足以容纳所有N的整个matched候选池；重复I点并非独立训练样本。

主回归（N以百万参数计，c=C/1e17，i=I/1.2G，m=M）：N*=34.675*c^0.35946*m^-0.42358*i^0.07316。log空间R²=.87266；按整档C留出CV log-RMSE=.20382，不含I模型为.20963。允许交互的描述式为N*=34.299*c^0.37860*m^-0.45912*i^[0.07451+0.06672*ln(c/m)]，R²=.89730、CV=.17985；仅5个留出档位，不把拟合提升当作独立外推验证。裁剪I至全池阈值的模型CV=.19744，说明饱和解释一部分、不能解释全部异质性。不同selection/pool的固定条件平均弹性为.05845–.08145。

机制：I只改变可执行集合上限k<=floor(I/f_decode(N))，N本身和各快照训练结果不变；最佳N取决于不同N的ensemble随k改善的速度。小I时大N可能只能执行一个成员，小N已能混合多个；I增加时大N可能追上，N上移。也可能是小N获得更大ensemble收益而N下移，例如C2e17/M4的16.0→29.9→29.9→22.2→22.2M（I=.15/.3/.6/1.2/2.4G）。C1e17/M2在I.6→1.2G由29.9变22.2M，validation差值仅.000462465，固定已拟合模型的paired validation-block bootstrap 95%区间约[-.000102,.001085]；不含训练seed、calibration重拟合或重复选择不确定性。

matched池的充分饱和阈值S=max_N[n_pool(N)*f_decode(N)]分别为C5e16:.50826G、C1e17:.98384G、C2e17:1.84469G、C4e17:3.63614G、C8e17:7.27227G。I>=S后，本轮所有N的候选搜索空间均不再随I改变；模型/策略可能更早饱和。当前每epoch保存一次后半程快照的recipe下，粗略有n_pool≈MR/2、C≈MRU*f_train(N)，从而S≈C*f_decode/(2U*f_train)，近似随总C增长；这依赖保存密度与训练recipe，不是通用硬件定律。

产物 `reproduction/outputs/inference_n_analysis/`：N_vs_I.png/.pdf、loss_vs_I_by_N.png/.pdf、optima.csv、adjacent_changes.csv及analysis.json（全部模型、C档位留出、各方法/池敏感性、条件bootstrap、来源哈希）。CPU Slurm31659完成分析；31661仅改进轴标签排版后重跑，均COMPLETED/0:0，无GPU、无重训。未覆盖先前optimal_n_fit目录。

### Loss 关于 C、M、k、N 的拟合（2026-11-17）

`reproduction/analysis/fit_loss_cmkn.py` 以validation NLL为回归目标，固定matched候选池与weighted greedy策略，去掉不同I重复选到的同一混合分布，285条主记录去重为227个点、57个(C,M,N)配置。训练范围C=5e16–8e17、M=1/2/4、N=16.0–100.8M、实际k=1–50；U固定20M。不同配置的可行k不同，不能将各坐标范围当成全笛卡尔积。

令c=C/1e17，m=M，t=k/4，n=N/30M。简洁正项幂律为 L=3.787105+0.254377*n^-0.586173+0.118145*(n*m/c)^0.987766+0.047395*t^-0.942925。样本内RMSE=.055584、R²=.963943，整档C留出RMSE=.175855，主要在最低C外推失败。该简式在固定其余变量时总是惩罚M，不能充分描述独立轨迹的ensemble收益；允许多样性项的拟合参数存在较强退化，故不把幂指数或offset当成物理常数。

绝对loss的留出误差最低的是完整二次log交互模型（15个参数）：x=(ln c,ln m,ln t,ln n)，L=b0+b^T*x+x^T*Q*x，b0=4.1886679476408055，b=(-.1557101081,.1169890807,-.0416708429,-.0141359364)。Q对角线为(.1193546523,.1210895300,.0272313268,.2372778340)，上三角非对角线为Q12=-.1364299550、Q13=-.0103275371、Q14=-.1400337820、Q23=-.0010266057、Q24=.1568553205、Q34=.0088828895；Q对称。样本内RMSE=.054336、R²=.965544，整档C留出RMSE=.096186，整档N留出=.064328，按完整(C,M,N)配置分5折=.081122。分折不代表独立seed验证，多个配置可复用trajectory。

六种形式全部保存在 `reproduction/outputs/loss_cmkn_fit/fit_results.json`，另有deduplicated_primary.csv、cv_predictions.csv、same_inputs_loss_spread.csv、model_comparison.png/.pdf及argmin_diagnostic.json。不同策略/池在相同(C,M,k,N)处最大相差.064847 NLL，成员身份与权重是四个输入未包含的信息。因此主函数限定策略，不能视作所有ensemble的确定性函数。k也是选择产生而非独立随机实验变量，系数不构成因果效应。

直接将留出C的预测用于已有N格点排序：二次模型复现40/65个validation最佳N，平均选择regret=.009294、最大=.098499；简洁幂律为43/65、平均=.005807、最大=.056176。模型间绝对loss误差与格点排序表现不同，不宜依据回归自动替代实测选择，也不宜用其确认.01量级的细微优劣。

评估工具：`python3 reproduction/analysis/predict_loss_cmkn.py --C 1e17 --M 1 --k 4 --N 3e7`；重算格点排序检查用`check_loss_argmin.py`。CPU Slurm31665完成初始5模型，31666新增广义幂律后完成6模型比较，均COMPLETED/0:0。拟合现有validation结果属于探索性分析，不是新独立test；无GPU、无重训。

### 基于原论文骨架、显式加入 k 的拟合（2026-11-17）

`reproduction/analysis/fit_paper_snapshot_law.py` 保留固定U后的论文结构，拟合 L=E+A*n^-alpha+B*r^-beta+P*q^delta*n^kappa-F*n^-nu*r^-rho*h(M,k)^mu+D*k^-zeta，其中n=N/30M、r=R/16、q=(R-1)/15，U=20M的系数已吸收进幅度；实际R直接读取冻结训练recipe，不能识别U指数。比较12个形式/目标组合：无k骨架、有限k加性项、min(M,k)限制、(1-1/k)渐进释放、固定论文指数、按论文固定过拟合形状，以及简化版。直接NLL最小二乘与按C加权的log-loss Huber均测试；后者Huber阈值=.001，权重在Huber之外，与官方目标一致。使用解析Jacobian、有界多起点最优化，全量20个起点、每个留出折5个；记录全部起点代价、边界、条件数和参数范围。

推荐的局部描述版本为`paper_k_gated_huber_reduced`（11个自由参数）：

L = 3.88314857 + .19753710*n^(-.91592638) + .17903438*r^(-1.05706063) + .14501970*k^(-1.01556782) - .19114569*n^(-.13560529)*r^(-.29245402)*(1-1/M)^(1.33249408)*(1-1/k).

完整候选保留P过拟合项，但自由拟合出现常数/过拟合项退化或kappa碰上界。固定delta=.0791/kappa=.162的诊断中，P在全量与整档C留出拟合均降至零；因此最终简化版固定P=0并删除无效指数自由度。这不证明真实过拟合不存在，只说明当前U、recipe、候选选择和数据不足以稳定估计该项。k=1或M=1时独立平均的收益项为0；M=1/k>1仍通过有限快照损失项得到改善。固定C/M/N时L(k)=L_infinity+D*k^-zeta+G/k，模型中两项均随k增加递减。k=1仍可能存在best-of-M选择收益，此式未单独表示。

去重后仍为227个主点、57个(C,M,N)配置。最终模型样本内RMSE=.057143、R²=.961892；整档C留出RMSE=.063878、整档N留出=.068092、完整配置5折=.071853。旧二次log经验式对应.054336/.096186/.064328/.081122，故新式跨C和配置留出改善，但跨N略差。按相同log-Huber目标拟合、不含k的论文骨架跨C RMSE=.160659；加性k但不限制独立收益的形式为.111336；min(M,k)约束且保留宽边界过拟合项为.068005。仅固定已发表全部指数的7参数版本跨C=.095567。以上不是论文原数据上的性能比较，也未做嵌套CV，模型选择仍属探索。

整档C留出预测在实际已测k下复现47/65个validation格点最佳N（旧二次40/65）；平均选型regret=.00225285、最大=.0260242（旧二次.00929406/.0984988）。不把最优N命中率当成独立seed验证。新式在最低C档位的留出RMSE仍达.123219，高预算4e17/8e17为.009275/.015567，不能仅凭平均误差认为所有区域均准确。形状检查覆盖所有已测训练配置、k=1–50，固定训练配置下L不随k上升，M=1/k=1时独立平均收益为0，预测正值；解析Jacobian通过中心有限差分检查。

`predict_paper_snapshot_law.py`提供标准库评估函数。给定C/M/N，按本架构冻结的训练FLOPs/token推导R≈C/(M*20M*f_train(N))；已测N使用精确架构成本，未测中间N仅log插值。对全部输入，近似R的最大相对误差5.72e-5、NLL变化<=.000109；传入实际R可消除此近似。示例：`python3 reproduction/analysis/predict_paper_snapshot_law.py --C 8e17 --M 2 --k 30 --N 64806912`。227点评估函数与保存的分项结果最大差8.88e-16。

产物在 `reproduction/outputs/paper_snapshot_law/`：summary.json（所有模型/目标/CV折/敏感性/源哈希）、model_comparison.csv、N_ranking.csv、components.csv、data.csv、cv_predictions.csv、model_comparison.png/.pdf、loss_vs_k.png/.pdf、各模型独立run文件和source/。另检查了按配置等总权重、calibration目标、native池和论文式selection的敏感性。换到论文式selection后k指数约.620（主策略1.016），故不能当成与选择方法无关的普适律；某些留出折mu达到下边界，M指数仍不稳定。单U/单seed bundle、成员/权重相关性缺失以及k的非随机选择限制仍在。不把kmax代入当成未测ensemble的验证结果。

CPU数组31669（6项）、31675（4项）、31679（2项）与报告31681/31682均COMPLETED/0:0；31682修正了报告统计大整数C求和可能溢出的问题，仅重做报告，拟合及RMSE未变。初次pilot31668因结果保存的NumPy整型序列化失败，已修复后重跑，失败资源已释放。详细资源、日志和代码版本见slurm_accounting.txt、execution_receipt.json和source/。无GPU、无新训练、无修改共享环境，旧拟合保留原目录。

### 拟合失败原因诊断与替代形式（2026-11-17）

本轮没有新训练或GPU评分。`diagnose_loss_law.py`从已有snapshot单体NLL表和greedy路径提取57个按calibration选出的最佳单快照validation基线，将227个混合结果拆为L=L1-G。全部单体信息来自原缓存；测试折的真实L1不作为预测输入。主诊断发现：旧模型跨C的L1误差RMSE=.070676、G误差=.047484；两者相关，部分误差互相抵消。固定N50.9M/M4/k4时，R=1.80384/3.607744/7.2154496的实际G分别.073797/.104647/.155522；旧R^-rho形式预言G随R下降，方向相反。短R条件下的学习曲率与ensemble收益形成过程，是比继续堆log交互项更明确的问题。

权重集中不是主要的统一解释：1/sum(w²)与k比值的中位数为.98407；用真实权重有效计数替换M/k的oracle仅使有界形式跨C误差从.053534变为.0521左右，按B留出反而略差。该权重指标不衡量成员输出相关性，不能据此排除snapshot相关性；成员身份和年龄仍是四个输入未包含的信息。

`fit_law_alternatives.py`比较普通幂律、移位epochs、softplus、容量/训练项有界化、N×R交互及收益训练门控，分别检查NLL与按C加权log-Huber，并做活动边界敏感性检查。`fit_two_stage_law.py`另比较先拟合L1、再拟合G的策略。合计24个诊断候选，其中2个依赖真实权重的oracle明确不作为分配模型。所有候选固定同一主策略与227个去重点；两阶段额外用训练折配置的57份单体基线标签，故改进不能全归因于函数形式。

有界学习项为Lb=E+(L0-E)*h/(1+h)，h=A*n^-alpha+B*r^-beta，L0=ln50304、n=N/30M、r=R/16。它避免将单个负幂在短R区间无限放大。有界联合拟合（bounded_huber）和结构化两阶段候选（two_stage_bounded_gate_basehuber）是两种工作模型，尚未得到新的独立验证。

| 模型 | C留出RMSE | N留出RMSE | B=C/M留出RMSE | 配置5折RMSE |
|---|---:|---:|---:|---:|
| 旧幂律骨架 | .063878 | .068092 | .0815 | .071853 |
| 有界学习项、联合拟合 | .053534 | .054178 | .061523 | .054621 |
| 有界学习项、两阶段并训练后释放收益 | .055560 | .045861 | .057601 | .052055 |
| 移位epochs、放宽beta边界、NLL | .125497 | .032313 | .093137 | .058216 |

最后一行说明样本内或某一验证轴改善，不等于整体更稳健。两阶段候选将跨C的G预测RMSE降至.016054，L1误差仍为.052394，是目前较大的剩余分量。它在跨C预测中复现48/65个最佳N，平均regret=.001989、最大=.026024；旧骨架为47/65、.002253、.026024，实际选型进步有限。

两阶段工作模型为 L=Lb-r/(r+s)*[D*(1-k^-zeta)+F*n^-nu*r^-rho*(1-1/M)^mu*(1-1/k)]。参数：E=4.0503688125、A=.0290369421、alpha=.9337902189、B=.0225882531、beta=1.1666155112、D=.1427265355、zeta=1.2635244097、F=.1894065040、nu=-.0312571898、rho=.1020510180、mu=1.1284116142、s=.2422243087（约3.88 epochs）。G先用训练配置真实L1-L混合拟合，按配置等总权重；Lb再对训练混合loss加回预测G的标签，用按C加权log-Huber拟合。所有折均重新训练两部分，不使用测试基线。`predict_diagnostic_law.py`可评估该模型和有界联合模型；这两个候选仍仅限本架构/U20M/固定selection的研究用途。

更严格的B留出把同一每轨迹预算的配置一起留出，避免不同C/M之间复用相同训练recipe。`nested_law_validation.py`进一步在每个外层B折内用内层B验证选择曲线形式。四候选的嵌套结果RMSE=.091934，较固定工作形式更差，显示模型选择和短R外推仍不稳定。候选族本身由本次数据启发，嵌套过程也不是全新独立test；不能只挑最佳CV分数宣布找到了普适law。覆盖图显示极短R几乎集中于M4，小N缺少高C、较大N缺少低R；参数区间与轨迹数存在混杂，当前只有一套seed。

完整产物在 `reproduction/outputs/law_diagnostics/`：
- `short_training_failure.png/.pdf`：固定N/M/k的反例与学习曲线偏差（全量拟合示意，非外推成绩）；
- `single_curves_comparison.png/.pdf`：全部7个N的单快照曲线；
- `gain_curves_all_CM.png/.pdf`：全部13个已测C/M组合，含未测M4高C空白；
- `coverage_and_residuals.png/.pdf`：训练覆盖与按B留出的残差；
- `error_decomposition.png/.pdf`、`effective_members.png/.pdf`、`component_errors.png`；
- `model_comparison.csv`、`single_baselines.csv`、`enriched_points.csv`、逐模型`fit_*.json`/`cv_*.csv`、`nested_validation.json`及完整`summary.json`。

CPU Slurm31686、数组31687/31700/31704/31708、嵌套31710/31712、两阶段31711、报告31713/31714均COMPLETED/0:0（29个作业记录，含报告排版重跑）。解析梯度经有限差分检查，标准库预测器与保存训练误差核对。环境未变，旧law与旧实验结果均保留；资源、代码哈希和日志见本轮execution_receipt.json、slurm_accounting.txt及source/。

### 单轨迹 recipe 与单快照基线的术语更正及同目标对照（2026-11-18）

原论文M=1的L(U,N,R)沿用Eq2形式，但本论文的评分recipe已经允许同一轨迹多个snapshot组合；不能称为固定k=1的loss。我们诊断中的L1才是候选池内按calibration选出的一个snapshot，其validation NLL为目标。M>1时这个池跨多个seed，L1含best-of-M选择效应，当前近似成L1(N,R)仍忽略了这项小差异。因此不能把原论文recipe基线直接拿来，再额外减一次同轨迹snapshot收益。两边R都指完整训练recipe长度，不是固定recipe中的任意中间checkpoint epoch。

`compare_single_baselines.py`在完全相同单快照目标上重新拟合两种函数形状：固定U后原Eq2（8个参数，U指数吸收进幅度）与有界式（5个参数）。同时检查全部57配置和仅M=1的21配置，NLL/按C加权log-Huber都保留，所有折均收敛。下表使用相同的按C加权log-Huber目标，评估为NLL RMSE：

| 数据 | 形式 | C留出 | N留出 | B留出 |
|---|---|---:|---:|---:|
| M1共21点 | 原Eq2 | .017307 | .023292 | .017307 |
| M1共21点 | 有界式 | .017286 | .023521 | .017286 |
| 全57点 | 原Eq2 | .050408 | .050228 | .062656 |
| 全57点 | 有界式 | .066608 | .046731 | .056147 |

M1-only下基本持平，不能声称有界基线优于论文形式；全57点各验证轴各有胜负。原式可显式表示长R过拟合回升，有界式基线单调下降，限制更强；原式条件数也较高，参数解释需谨慎。此前最终ensemble loss的误差不能替代此处基线对照。该实验改变了原论文的评分目标，只比较函数形状，不是原论文完整复现或原论文公布系数的评估。

有界式更接近原论文附录D.4比较过的Bryant–Liu家族（固定U并略去其惩罚项），不是主模型Eq2的原样复现。来源：论文Eq2、§5.2、附录B.5/D.4，及本地upstream/score.py/fit_scaling_law.py。产物`reproduction/outputs/single_baseline_comparison/comparison.json`、predictions.csv。CPU Slurm31726，COMPLETED/0:0，35秒、2CPU、4G，无GPU、无新训练。

### 严格k=M=1基线与单独的k/M收益项（2026-11-18）

按用户要求固定论文Eq2骨架作为L0(N,R)，ensemble阶段不再修改基线参数。`prepare_separate_ensemble.py`从已有单体NLL缓存提取33种(N,每轨迹B)的seed0、按calibration选出的一个最佳snapshot；其中12种recipe原先只作为M>1组的成员存在，现在独立计为M=1单快照参考，无新训练。所有数据均为U20M。M>1池中最优单快照与seed0参考的差额单独归入择优项，不混入L0。

`fit_strict_single_base.py`只用上述单轨迹/单快照标签拟合论文形式（n=N/30M，r=R/16，q=(R-1)/15）：
L0=E+A*n^-alpha+B*r^-beta+P*q^delta*n^kappa。
参数E=3.8843286223、A=.3293227038、alpha=.5007493193、B=.1906576952、beta=.9536470628、P=.0004408337712、delta=.2690673752、kappa=3。kappa位于上界，参数解释和外推仍需谨慎；没有因ensemble误差而调整这些值。单体33点训练RMSE=.047111，按B留出=.055432、按N留出=.060134。

先观察固定N/R/M的k曲线：原始57条greedy路径提供1100个calibration点，均不随requested_k增大而恶化。它们是calibration拟合后的曲线，不是独立test。幂律饱和A*(1-k^-zeta)逐曲线训练RMSE=.001648；以前60%的k拟合、预测后40%（46条足够长的曲线，曲线等权）误差=.003441；有理饱和=.004092、指数饱和=.006481、固定1-1/k=.007902、log k=.049016。短候选池不能识别真正无穷k平台。

在至少可到k8的曲线中，相对本曲线已测最大收益，k2/k4的中位完成比例：M1为.537/.788，M2为.593/.829，M4为.602/.921。这些M组的N/R分布不同，不能据此认定zeta只随M单调增长。控制相同N/B/R后也未看到稳定的单调指数关系。36个可检查的多轨迹路径中，35个在requested_k=M时已经覆盖全部seed，支持比较k~M的两阶段近似，但强制折点并未优于平滑模型。

`fit_separate_ensemble_terms.py`比较8种收益结构，最终选择较简洁的shared_gate作为工作形式：

L(N,R,M,k)=L0(N,R)-S(M)-g(r)*[As(n,r)*(1-k^-zeta)+Ad(n,r)*(1-1/M)^mu*(1-1/k)]。
S=.0141399308*(1-1/M)，g(r)=r/(r+.9241250502)，As=.2304122653*n^.0905796865*r^-.2470313949，Ad=.2887795626*n^-.0952891521*r^-.4319798756，zeta=1.1915914225，mu=1.0903436517。

S是跨轨迹择优，不是平均收益；M>1/k=1可以只有择优收益，某些validation配置实际为负（calibration噪声、候选池thinning等）。快照项在k1为0；独立组合额外项在M1或k1为0。k是所有轨迹合计执行的正权重快照数，不是每条轨迹的快照数。函数在M=k=1时严格返回冻结L0。基线33点、择优57配置、平均收益227个validation混合点分别训练；每折重新拟合所有阶段，仅用训练折可用的recipes，不使用测试配置真实单体loss来预测测试loss。

| 收益形式 | C留出最终loss RMSE | N留出 | B留出 | 配置5折 |
|---|---:|---:|---:|---:|
| 固定snapshot幅度 | .0526 | .0545 | .0604 | .0619 |
| 可变snapshot幅度 | .0506 | .0535 | .0589 | .0605 |
| shared_gate（选用） | .044421 | .050578 | .053544 | .059898 |
| M相关k指数+gate | .0445 | .0506 | .0536 | .0600 |
| k~M折点+gate | .0466 | .0525 | .0557 | .0605 |

shared_gate对应平均收益本身的C/N/B/config留出误差约.0147/.0130/.0152/.0124，所有完整与折内拟合均收敛、解析梯度通过有限差分。择优项仅小幅改善最终误差（如C由.044705降到.044421），保留它主要为定义清楚。原始I格点的N排序C留出命中50/65，B留出52/65；平均regret约.00231/.00253，最大约.03366/.03713，不能认为最优N已精确解决。

`check_separate_ensemble_extrapolation.py`另做两项验证：每配置最大已测k留出时，平均收益RMSE=.015019；全部M4平均收益留出时，因M1/M2无法分别识别F与mu，明确固定论文mu=1.12后，M4收益预测RMSE=.014783（并非自由M指数的独立验证）。目前只有M=1/2/4、k<=50，形式可计算其他正整数，但没有M>4的实测支持，k也不能超过当前recipe实际候选池。参数多次比较后的CV仍是探索性结果，无独立seed/外部test。

产物：`reproduction/outputs/separate_ensemble_law/`。`fixed_M_k_observed.png/.pdf`和`fixed_M_k_fitted.png/.pdf`覆盖全部13个C/M组合；`controlled_M_k_curves.png/.pdf`固定每轨迹B=5e16（同N/R，M增加时总C增加）以分离M效应；`k_shape_comparison.png/.pdf`比较曲线形状。另有33基线表、57配置表、1100calibration路径点、227validation点、所有参数/CV/分项/来源manifest、model_comparison.csv、summary.json及额外外推诊断。

评估函数`reproduction/analysis/predict_separate_ensemble.py`：例如`python3 reproduction/analysis/predict_separate_ensemble.py --N 29933568 --R 12.3016704 --M 4 --k 8`。它将给出冻结基线、择优、快照和独立轨迹各项。标准库评估器在227点与保存分项最大差8.88e-16，M=k=1边界逐点检查通过。

全部计算为CPU Slurm：准备31736、形状31737、基线31738、8任务数组31739、额外诊断31747、报告31748，13条作业记录均COMPLETED/0:0，无GPU、无新训练、无依赖安装，旧模型/实验保持原路径。详细命令、源码版本、日志和资源见本轮execution_receipt.json、slurm_accounting.txt及source/。

### U30M/40M 与 M=3 的预算内新实验（2026-11-18，已完成）

当前结果：

- [U20M/30M/40M 实测、拟合与联合选型报告](reproduction/outputs/u3040_law/report/data_constrained_scaling_law_report_zh.pdf)
- [当前 law 的拟合、留出误差与选型诊断](reproduction/outputs/u3040_law/report/current_law_diagnostics.pdf)
- [拟合系数与留出指标](reproduction/outputs/u3040_law/report/law_summary.json) · [实测验证点](reproduction/outputs/u3040_law/report/validation_points.csv) · [实测选型](reproduction/outputs/u3040_law/report/optima.csv)
- [最优 M 随推理预算变化](reproduction/outputs/u3040_law/report/optimal_M_vs_I.pdf) · [曲线数据](reproduction/outputs/u3040_law/report/optimal_M_vs_I.csv) · [联合预算扫描](reproduction/outputs/u3040_law/report/joint_regime_sweep.csv)

此版本收录关键代码、计划和小型汇总结果。历史日志、输入语料、权重和逐 token 缓存保存在实验工作区。

用户授权：U=30M/40M，C=2e17/4e17/8e17/1.6e18，每个U/C测5–7个(N,M)，仅M=1/2/3；估算不超过50 GPU-hours时直接启动。实际采用每组5对，共40组、去重60条完整独立轨迹。计划在`reproduction/plans/u3040_law/`，实现及只读状态工具在`reproduction/u3040/`。

| C | (N百万参数, M)，两个U使用相同格点 |
|---:|---|
|2e17|(39.4,1), (64.8,1), (39.4,2), (50.9,2), (39.4,3)|
|4e17|(50.9,1), (64.8,1), (39.4,2), (64.8,2), (50.9,3)|
|8e17|(64.8,1), (100.8,1), (50.9,2), (64.8,2), (64.8,3)|
|1.6e18|(64.8,1), (100.8,1), (64.8,2), (100.8,2), (50.9,3)|

最后一组M3的N由准备阶段64.8M改成50.9M，以保证I=.15G也有可执行候选。旧law仅有U20M，不能识别U指数；选点结合其形状、以前的实测和相邻N/M对照，未声称旧law可直接预测新U。新增unique名义compute=2.44e19 FLOPs。根据历史H100完整训练elapsed/B按架构中位数估计40.67 GPU-hours，按历史最大值估计46.15；评分放GPU，held-out概率混合审计移到CPU，预计总量43–49 GPU-hours。任务限额总计49.4883 GPU-hours（包含GPU预检及启动余量）；超过单任务限额会TERM保存恢复状态后停止，不自动无限重跑。该估算及实际记账必须区分，预留时限也不代表实际消费。

数据准备31754已COMPLETED/0:0：本地FineWeb语料只tokenize一次40M，再生成30M前缀，核对旧20M前缀与held-out一致；GPU预检31759已COMPLETED/0:0，两个U、四种架构、tail coverage和BF16反向均通过。正式训练31760，60任务、最多4张H100并行，每任务1GPU/8CPU/64G；已观察到正式任务启动。依赖链：GPU matched weighted-greedy评分31766（40任务）→CPU概率混合审计/实测选型31767→CPU新law拟合与分组验证31769。训练保存逐token calibration/validation logp与最终权重，运行期间支持完整optimizer/RNG恢复；成功提交final_model与complete后清理本轮临时restart文件，不保留所有中间权重，以避免超过共享存储容量。旧实验均保留。

I=.15/.3/.6/1.2/2.4/4.8 GFLOPs/token，以真实decode成本约束。每个U/C/I通过calibration选择已测(N,M)，报告其validation loss；validation oracle仅作明确标注的诊断。另保存k1/2/3/4/8/16/32中可行点，按实际混合去重再拟合。合并旧U20数据，严格用seed0单快照拟合并冻结论文式L0(U,N,R)，独立拟合择优、同轨迹snapshot与跨轨迹收益；对比ensemble幅度是否需要额外U指数。所有U/C/N/U_B/recipe5留出折重新拟合各阶段，报告loss误差和联合选型regret。只有三个嵌套U、单套seed bundle和稀疏N/M网格，参数与最优解的解释仍有限制。

CPU smoke31768已COMPLETED/0:0：新U扩展在U20与冻结旧模型逐点误差<=8.88e-16，收益重拟合收敛。准备过程的失败/取消记录、真实作业号、环境、源码哈希与冻结源码见`reproduction/outputs/u3040_law/submission.json`及`source/`；初次数据任务遗漏现有tokenizer cache变量已修复，评分脚本命名与stdlib冲突已更名，未重训任何完成结果。查看进度：`python3 reproduction/u3040/status.py`。

最终校验：训练产物 60/60 通过 31828 校验。首次评分后缺少 26 组，补跑阵列 31876 的 26 个任务全部 COMPLETED，CPU 审计 31877 和拟合 31878 均 COMPLETED/0:0。总 GPU allocation 为 40.4094 小时。审计覆盖 40 组、320 个去重混合配置，输出 48 个各预算下由校准集选出的实测配置。结果见 [实测选型](reproduction/outputs/u3040_law/report/optima.csv) 和 [拟合与留出验证](reproduction/outputs/u3040_law/report/analysis.txt)。
