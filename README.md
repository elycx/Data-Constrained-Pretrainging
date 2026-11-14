# 2610.37842 小规模复现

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
