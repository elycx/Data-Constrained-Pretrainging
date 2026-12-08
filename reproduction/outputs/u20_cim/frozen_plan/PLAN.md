# U=20M 下 N*(C,I,M) 初始实验方案（2026-11-17，仅规划）

状态：未提交任何新 Slurm 作业，未启动训练、GPU benchmark 或大规模 selection。本目录只含轻量解析与预算计算。原结果不变。`build_tables.py` 可重建所有 CSV/JSON。

研究量定义为固定架构族、recipe、snapshot 候选规则和 selection 算法 a 后的离散最优规模 N*_{grid,a}(C,I,M)。C 是一组 M 条轨迹的总训练预算，M 是独立初始化和独立数据顺序的已训练轨迹数，不强制最终 ensemble 使用每条轨迹。最终报告实际贡献轨迹数 M_used、模型数 k 和各轨迹总权重。不同 N 是替代配置，不混合不同大小模型。

## 1. 统计口径与模型族

沿用本项目 upstream commit `43e3588795c96b161909f09e56b87316f1579770`。论文及代码：<https://arxiv.org/pdf/2610.37842>，<https://github.com/qlabs-eng/data-constrained-scaling>。架构族 depth=d、width=64d、heads=d、head_dim=64，使用相同 GPT-2 tokenizer 和 padding vocabulary=50,304（实际 token vocabulary=50,257）。

| d | width | N（论文口径） | 实际可训练总参数 | 训练 FLOPs/计算token | 解码主要 FLOPs/token |
|---:|---:|---:|---:|---:|---:|
| 6 | 384 | 29,933,568 | 107,201,100 | 203,216,256 | 72,457,344 |
| 8 | 512 | 50,921,472 | 179,700,752 | 346,463,232 | 122,828,800 |
| 11 | 704 | 100,835,328 | 348,735,574 | 682,944,768 | 242,067,584 |
| 15 | 960 | 214,179,840 | 648,810,270 | 1,429,727,040 | 503,120,640 |

N=49152d³+3219456d 计入 transformer dense matrices 和 untied output head，不计 input/value embedding。实际 total 额外计入这些 embedding、value gates 和 residual scalars。计算成本使用 N_dense=N+32d ceil(d/2)，单独计入小 gate；不把巨大的 lookup tables 当成每个 token 都做 dense matmul。

统一一次 multiply-add=2 FLOPs，L=2048。窗口忠实于源码：short 允许1024个前置位置加当前位置，故最多1025 keys；long 为最多2048 keys（含当前 token，即2047个已缓存 token）。每四层一层 long，末层强制 long。若把“2048上下文”定义为2048个已缓存 token再加当前 token，long key数应改为2049；本方案冻结前述总窗口2048定义，避免 off-by-one 漂移。

对第 l 层，记 K_l 为该层稳态 key 数，P_l=K_l L-K_l(K_l-1)/2 为一个2048序列的有效 causal query-key pairs。主要矩阵乘口径：

- 训练每个计算 token：f_train(N)=6 N_dense + (12 width/L) sum_l P_l。
- KV-cache 稳态单 token 解码：c_matmul(N)=2 N_dense +4 width sum_l K_l。
- 预算使用 c_infer=c_matmul+3V，给每个成员的全词表概率混合预留3V操作；k*c_infer<=I 同时满足用户给定的主要成本上限。V=50,257。

上述训练计入输出 head 的 forward/backward 与 QK/AV attention；推理计入新 token 的 QKV/MLP/output head 及对 cached K/V 的 QK/AV，不按 prefill 的 L² 重算所有历史。每张 snapshot 有自己的权重和 KV cache，跨 snapshot 不共享其 KV，也不因来自同一 trajectory 而折减推理成本。prefill、加载权重、sampling、通信、token/value lookup、norm、RoPE、激活、softmax/tanh、optimizer 和编译的开销另记；C/I 的主轴明确为主要矩阵乘 FLOPs 加上述混合预留，而非所有硬件指令的实测计数。

训练主预算是上述有效 attention 边的标准架构 FLOPs，不宣称是 kernel 真实执行指令数。现环境 SDPA 任意 mask 可能仍计算完整 L²；`models.csv` 同时给出该 dense-mask 上界 6N_dense+12d width L，及6N近似。后续必须记录 attention backend，资源规划按实测吞吐。若研究目标改为硬件执行 FLOPs，须先在 Slurm 中 profiler 并重新冻结网格，不能只更换标签而保留当前 R。

## 2. 完整20M数据、非整数终点与 recipe

复用 `reproduction/outputs/u20_n100_b64/data/train.bin` 中固定的完整20,000,000 token位置；20M不是不同词表token数，也不保证原文本去重。train SHA256 为 `1bae829f73af92ec1bf69804dad3093b1121c0e8240720c4c32385ae2a5f68be`。val/calib保持原分离文件，SHA见同目录 `data_manifest.json`。

旧 trainer 的 U_eff=40*491520=19,660,800，不能直接用于本研究。新 loader 应把20M位置全部作为一次 epoch 的 targets。用固定 EOT/BOS 作第一个输入上下文，随后以流中前一个 token 作输入，训练 targets 为原始20M位置本身；EOT不计入unique training data。每个2048目标段的输入带一个前置 token，跨段按原论文重置 attention。最后一段1280 targets，padding768位置并mask loss；不丢弃尾段，也不重复尾部来补目标数。最后一段固定在 epoch 末，其余9765满段每epoch用该trajectory的seed独立洗牌。这样每轮全部20M恰好覆盖一次，数据顺序、shuffle状态及尾段规则可审计。

每个完整 epoch 为 E=9766 个计算行、20,000,768 个计算 token槽位。padding也计C，不能把无效槽位算作训练数据。q=floor(C/(M L f_train)) 是每条轨迹的整行计算预算；当 q<E 时不训练。有效目标数量 D=U floor(q/E)+L(q mod E)，R_eff=D/U；相同(N,C/M)各seed有相同R_eff。C_actual=M q L f_train<=C，记录不足一行的预算余数。此量化误差远小于固定491520整batch取整。

训练终点由q固定，不能early-stop后仍声称花完C。允许非整数R，不把R改成偶数。更不能把短recipe追加训练或将长recipe截断：HP、warmup和cycle从第一步就依赖最终预算。

参考论文 B.3/B.4 的 Muon/AdamW、muP、BF16、base LR、betas及条件weight decay。HP transfer 用 U=20M、N_paper 和上述 R_eff，使用原 power law，计算后保留足够精度并保存数值：

eLR=3.953e4 U^-1.0141 N^0.2735 R_eff^0.1199；WD=107.5 U^-0.8702 N^0.3978 R_eff^0.6600；实际LR multiplier=eLR/WD。

global batch上限240行/491520槽位。按半程与cycle终点切短跨界batch，最后一个update也允许不足240行；microbatch允许真实短batch，不能复制样本填充后隐去额外FLOPs。所有梯度按该update有效目标token总数归一化，不能对不等长microbatch loss简单平均。数据loader可在一个update内跨epoch，仍须先覆盖完整一遍再重排。

令q0=floor(q/2)，先warmup W=max(1,min(200,floor(T_updates/10)))个updates，随后常数至q0；后半程按E行一个cycle，最后剩余不足E行时作为一个缩短cycle。每cycle内f从0到1，LR multiplier=1-0.92f，WD multiplier=0.7+0.3f，周期结束必达floor并保存snapshot。短cycle按自身长度归一化；q0、cycle边界和q均为明确optimizer边界。T_updates和W由预定batch划分计算，见CSV。这是针对非整数R的预先固定扩展，非论文原实现；尤其R<2只有一个短cycle，必须标记。

所有短batch、非整数recipe、精确数据覆盖、KV成本和checkpoint支持均待实现并验证，本计划没有声称现有trainer已支持。先验证整数R时schedule一致（除完整U所必需的差异）、逐位置coverage、梯度归一化、原子checkpoint/resume，再在Slurm中做最小GPU验证。

## 3. 可行配置表

以下为实际目标token R_eff（四舍五入至三位），横向是每条trajectory的N。×表示即使C/M全部投入也读不完完整20M；不缩小U。完整36行、实际FLOPs、q、updates、HP和候选数见 `feasibility.csv`。

| C (FLOPs) | M | N≈30M | N≈51M | N≈101M | N≈214M |
|---:|---:|---:|---:|---:|---:|
| 5e16 | 1 | 12.302 | 7.215 | 3.660 | 1.749 |
| 5e16 | 2 | 6.151 | 3.608 | 1.830 | × |
| 5e16 | 4 | 3.075 | 1.804 | × | × |
| 1e17 | 1 | 24.603 | 14.431 | 7.321 | 3.497 |
| 1e17 | 2 | 12.302 | 7.215 | 3.660 | 1.749 |
| 1e17 | 4 | 6.151 | 3.608 | 1.830 | × |
| 2e17 | 1 | 49.207 | 28.862 | 14.642 | 6.994 |
| 2e17 | 2 | 24.603 | 14.431 | 7.321 | 3.497 |
| 2e17 | 4 | 12.302 | 7.215 | 3.660 | 1.749 |

36组有32组可行，原始70条trajectory；96个可行(C,I,M,N)评估点/selection方法。不可行组合在loss–N图上留空并标coverage constraint，不当作劣质loss点。

| N | c_infer（含混合预留，GFLOPs/token） | I=.6的k上限 | I=1.2 | I=2.4 |
|---:|---:|---:|---:|---:|
| 29.9M | 0.072608115 | 8 | 16 | 33 |
| 50.9M | 0.122979571 | 4 | 9 | 19 |
| 100.8M | 0.242218355 | 2 | 4 | 9 |
| 214.2M | 0.503271411 | 1 | 2 | 4 |

实际K_max=min(上述上限,n_pool)，允许最终更少；无可行snapshot时明确标inference-infeasible，不临时放宽I。I限制最终snapshot模型数，而不是独立trajectory数。k可大于M，也可小于M。

## 4. 训练复用与候选数量控制

同一(N,B=C/M,seed,完整recipe)只训练一次。可用seeds为0..M-1，嵌套复用；这是复用已完成的独立初始化，不是分叉。不同B不复用训练过程。

| B=C/M | 被哪些(C,M)使用 | 每个可行N需训练的seeds | 可行N |
|---:|---|---|---|
| 1.25e16 | (5e16,4) | 0,1,2,3 | 30M,51M |
| 2.5e16 | (5e16,2),(1e17,4) | 0,1,2,3 | 30M,51M,101M |
| 5e16 | (5e16,1),(1e17,2),(2e17,4) | 0,1,2,3 | 四档 |
| 1e17 | (1e17,1),(2e17,2) | 0,1 | 四档 |
| 2e17 | (2e17,1) | 0 | 四档 |

这样共48条新trajectory，训练名义总量由3.95e18降至2.80e18 FLOPs（各条件逻辑C并不减少）。48条清单及复用目标见 `trajectory_reuse.csv`。每个N独立轨迹数为15/15/11/7。

可直接复用旧data文件、tokenizer、环境及源码pin。旧U20M/R64、R128 NLL可作selection实现与数值检查，但这些旧run均使用trimmed U及不同R/schedule，且没有可恢复模型权重；不能作为本网格训练点。旧U10M及共享前缀模型也不能进入新网格。

每条trajectory在每个完整/最后短cycle结束收集snapshot，天然池 n_native=M ceil(R_slots/2)，因非整数最后短cycle，固定(C,N)时不同M的天然总数可能相差最多约M-1，必须记录原始数量和缩短cycle长度。

主比较使用候选数匹配池：同一(C,N)的可行M取 n_common=min_M n_native。向M条轨迹分配floor(n_common/M)或ceil(n_common/M)个配额，差至多1；额外配额依预先固定seed轮转顺序分配，不看loss。每轨迹在cycle完成时间上确定性均匀抽取，配额1时取最终snapshot；配额>=2保留最早和最终snapshot并均匀选中间位置。全部轨迹都保留至少一个候选。本初始网格所有条件均能做到；若扩网后n_common<M，保留天然池并标未匹配，不能悄悄丢轨迹来假装M相同。

另把全部天然候选池作为敏感性结果，核对thinning是否改变N*。两种selection方法在每个池内用完全相同候选；不为某方法单独挑候选。配额多1的轨迹可以再按预定轮转做无新增训练的敏感性分析，但计入selection资源上限。

## 5. 缓存、weighted greedy及原论文对照

每张snapshot缓存固定calib=2,097,152、val=9,998,336有效token的正确next-token log-probability，用FP32存储、FP64拟合和累加；不使用FP16缓存作本研究主结果。teacher-forcing上下文沿用论文的2048 packed序列，序列内前缀长度从1到2048；I是稳态窗口2048的解码预算，不声称这些loss的每个位置都有2048历史。可从相同缓存额外报告每块末256位置的NLL，检查长前缀敏感性，不需重做forward。

缓存不能用于任意新prompt生成或完整词表sampling；它足以准确计算当前held-out数据上的概率混合NLL。实际模型weights也保存，以便复核/部署。所有I、selection方法、matched/native池共用这些缓存，不重新跑模型。manifest记录模型/run/seed/step/R、data和target顺序哈希、权重文件、缓存dtype/尺寸/校验和、实际FLOPs、代码/环境、phase和cycle长度。

weighted greedy的每一步：对当前S的每个未选candidate j，独立联合求解整个S∪{j}的 simplex 权重，选择拟合后calibration NLL最低者。第一步即最佳单snapshot。不是等权greedy后refit，也不是只优化新增成员的一个系数。对最大I只构造一条路径，再对每个较小I使用对应可行前缀，不重复同一集合拟合。

统一拟合目标 F_S(w)=-mean_t log(sum_j w_j exp(logp_jt))，w>=0且sum(w)=1。这是固定集合上的凸优化问题，采用FP64 simplex SLSQP和解析梯度，允许权重精确为0，不加L2或entropy正则。每个集合从确定性均匀权重开始；若数值上不如旧集合，则加入旧w扩展零权重作为fallback起点，旧集合始终保留为可行候选。

数值处理：逐token log-sum-exp或等价共同logp shift，分块累计objective/gradient；不使用会截断真实目标的1e-30概率floor。校验有限值、sum(w)、非负及重新算出的目标。求解器ftol=1e-10，迭代上限2000；除solver成功外要求simplex可行误差<=1e-10，且Frank–Wolfe/KKT gap=max_j mean_t(p_jt/q_t)-1<=1e-7。该gap可上界固定集合的优化误差。达上限不算收敛；按预定规则上调至10000重试并保存诊断，仍未收敛则该选择点标失败，不作为有效N*结论。优化最优不等于全局最优子集，greedy本身是启发式。

每个I在全部可行greedy前缀中先找最低calibration NLL，再选距其<=1e-6 nats的最小k；不能依据validation挑k，也不因某一步增益小而提前跳过尚可探索的后续步骤。零权重成员可删后重新refit，只有重算loss变化<=1e-8且预算仍满足时才记为更小的实际集合。近零但仍参与计算的成员照计成本。

原论文对照做两个明确标记的版本：

1. Paper-30：保留原recency/quality策略、启发式权重、shortlist=前4条策略的subset sizes、30-step EM及tol=1e-6；先排除超I集合，再形成shortlist。recency为每条轨迹最后若干候选，质量排序为整个相同池内的单体calibration NLL；K<M时recency可能不可行，但quality singleton仍可行。不先做不限I的全量拟合再截断。
2. Paper-converged：集合family/启发式及shortlist相同，仅fitted权重使用上述共同收敛求解器。与weighted greedy的主比较采用此版本，Paper-30作为忠实有限迭代实现的辅助结果，帮助区分subset策略与未收敛的影响。

以上Paper版本均明确称作“加推理约束、同候选池的原论文策略适配”，不冒充原论文不限制I时的原始报告。30-step EM的初始等权、最多30步、max|delta w|<1e-6早停均按上游实现记录。主数值实现用log-space实现等价EM更新，历史floor版本用于数值兼容检查，不把下溢造成的差异当方法收益。

集合ID和优化配置作为fit cache key，所有方法/I共享相同的收敛fit；同一集合不重复优化。独立CPU logsumexp重算选中ensemble的calib/val loss，检验误差<=1e-9及推理预算。完整保存逐轮candidate试验、runner-up差距、迭代数、KKT gap、w、成员来源、M_used和trajectory权重总和。

## 6. 评估与预期图表

初始主图不拟合scaling law：输出27组(C,I,M)下loss–N曲线，每个点仅来自可行网格；可按C×I作3×3面板，颜色区分M、线型区分weighted greedy/Paper-converged。Paper-30及天然池另图，避免主图过密。每点附R、k、I_actual、n_pool及成员来源的机器可读表。

最优N先报告离散网格argmin与相邻loss差；同时报告按calibration选N的选择与其validation成绩，区分“validation曲线的描述性最优点”和预先选择后评估的模型。现有validation已经多次用于历史研究，不能改称完全未见test。若需要确认最终处方，应冻结选择后在新增disjoint test和额外独立seed bundles上验证，作为后续单列预算，不把本次探索性最小值当无偏最优loss估计。

图表包括：loss–N；N*(C,I)热图（按M和selection分面）；R*、k*、实际使用I及候选上限；loss–I/Pareto曲线；最优点snapshot epoch/权重与trajectory质量组成；native/matched池导致的N*变化；训练/held-out曲线和主要FLOPs/用时核对。

固定calibration拟合结果，按连续16个2048-token块组成32768-token块，对validation作paired block bootstrap（1000次），报告loss差的条件区间和网格argmin频率。它不包含训练seed方差、calibration重拟合方差，也不证明总体显著性。只有一套seed bundle时不画代表训练重复的误差条。

若最大/最小N为最优，标“边界最优”，不给内部峰值或无限域N*；若多个点差距在不确定性内，报告近最优集合。扩网优先边界方向及相邻N，预算另列。观察数据后再考虑log-space平滑/局部二次/幂律等形式；当前3个C、3个I、3个M、4个N不足以可靠拟合复杂多变量law。比较模型时留整档C或额外C做外推验证，不能只用同网格随机点切分；未做外推验证则明确标经验插值。

注意U=20M低于论文拟合网格最小25M，非整数R及N101/N214若干短recipe也低于其对应R范围。这里的最优N是该HP transfer和候选规则下的条件最优，不能声称经过逐点HP调优的无条件最优。当前C也显著低于我们之前观察独立M=2胜出的约1.5e18训练预算，不应预设M>1一定更好。

## 7. 实测依据、计算量与排程估计

本轮不新增benchmark。现有H100记录：d6/batch10稳定约0.6秒/update（slurm-20413日志量化较粗）；d8/batch40约0.6–0.9秒/update（slurm-23379_3）；d11/batch40前半程约1.2–1.35秒/update，含后半程评估约1.5–1.8秒/update（slurm-31091_*）。实际d11 R64/R128含编译、评估用时1:03:15/2:02:26，sacct均COMPLETED。d15无本项目实测吞吐，2.4–4秒/update仅为保守外推，须先测再更新。

`estimates.json`按48条轨迹预定update数、202个snapshots、每轨迹45–120秒编译/初始化、不同N的forward评估开销逐项估计：

| N | 新trajectory数 | 预定updates合计 | snapshots | GPU-hours初估 |
|---:|---:|---:|---:|---:|
| 30M | 15 | 7555 | 103 | 1.29–2.32 |
| 51M | 15 | 4428 | 59 | 0.97–1.84 |
| 101M | 11 | 2101 | 28 | 0.88–1.38 |
| 214M | 7 | 863 | 12 | 0.70–1.26（外推） |
| 合计 | 48 | 14947 | 202 | 3.84–6.80 |

以上不含队列等待。给尾批、checkpoint IO、实际吞吐漂移和首次验证留约35%余量，计划5–9 GPU-hours，硬预算10 GPU-hours，不能把2.8e18除以H100峰值当耗时。202份val+calib FP32 logp约9.10GiB；native dtype snapshot weights约100GB，另有48个run各最后两个可恢复checkpoint及optimizer状态。保守按每个可训练参数16bytes/可恢复checkpoint估上界，总新增磁盘预留550GiB（当前可用约972GiB；历史目录不删），实测后收紧估计。不能把checkpoint IO算进名义训练FLOPs，但计入用时。

selection比训练更需实测：matched/native贪心最多1738/1940次多成员拟合，单snapshot只需loss reduction，且跨池/方法cache可减少重复。matched每个优化迭代共约2.74e10 token-member访问单位，native约3.22e10；若平均J次迭代，objective/gradient的主工作随J线性增大，不能按原30EM估成同样耗时。历史参考：64候选的GPU批量300-step AdamW greedy到K4，250 fits实测10.5秒；原CPU官方scorer n64用1:49。两者均不是新FP64收敛SLSQP的实测，不能直接套用。

CPU selection初留2–6小时墙钟（4作业并行，每作业4CPU/32GiB），包括两个池、Paper对照、bootstrap和审计；这是待基准更新的资源预留，不是已验证耗时。正式执行前，先用旧缓存经Slurm对小/大集合及一条完整greedy路径做CPU-only benchmark，测每fit时间/迭代数、峰值内存；据此重估总量，超出上限则停止并报告，不偷偷缩calibration、降低精度或用未收敛结果。

训练用Slurm array独立单GPU任务，最多4张H100并行、每任务8CPU/64GiB；按预计长任务优先排队并记录实测再排。首批覆盖四档N的最低可行B，作为48条正式轨迹的一部分测吞吐/显存/短recipe，不额外重复该轨迹。4GPU情况下训练加缓存初估约1.5–3小时，1GPU约5–9小时；selection可以随已完整组流水并行，整体预留约3–9小时（不含排队），新CPU求解器未测故不能保证此区间。当前sinfo显示有空闲H100，但未来排队/配额不可保证。

## 8. 硬停止与恢复要求

现有作者trainer不能中断续训，不能直接投产48个任务。执行前加入并验证原子checkpoint：模型、完整optimizer状态、Python/NumPy/torch/CUDA RNG、loader permutation/epoch/position/下一批索引、有效/计算token数、q、schedule、batch划分、已提交snapshot/cache offset和配置/数据/代码哈希。只在完整optimizer update后保存；周期性约2分钟及soft deadline前保存，保留上一份完整checkpoint。resume必须匹配哈希和预定终点，不重新warmup或改变HP。

snapshot weights和每个split的logp先写独立临时文件，校验后原子rename，再提交manifest；未提交缓存不能当完整snapshot。重启只重算缺失缓存/缺失步骤，不覆盖完成run，严格隔离checkpoint和结果的完成状态。CPU每个fit也原子缓存，断点可继续候选扫描。

GPU session每任务先给90分钟，内部soft stop设在75分钟，预留15分钟保存和调度；预计单轨迹通常远低于此上限。全训练累计allocation GPU-hours达10时停止提交，运行任务在安全update边界保存退出。CPU每作业2小时，1:45 soft stop保存fit状态；selection阶段8小时墙钟或128 allocated CPU-hours任一达到即停止。排队等待单列，不无期限占用保留allocation。

所有GPU/长CPU工作都走Slurm，head只编辑、轻量检查、提交与查状态。采用项目规定session wrapper；只有日志明确进入Waiting up to 600 seconds才发USR1重跑。主动TERM保存只有新trainer已验证支持时可用，不假定旧trainer支持。内部deadline与wrapper的USR1职责不混用。错误保留期间超过一次检查仍无法安全重跑则取消释放资源，后续由checkpoint续作。

启动前必须具备：逐位置coverage检查、小预算q/预算断言、整数/非整数schedule和尾批归一化检查、强制中断后恢复与不中断结果的容差核验、cache原子性、KV decode对照full-forward的数值验证、权重求解收敛审计。用已有环境初始化conda llmenv后激活项目.venv，不改共享依赖。完成每作业都核对sacct/log/产物，提交成功不算完成。

本文件为可审核方案；训练器、收敛求解器、checkpoint机制与benchmark需在后续实施阶段完成。本轮到此只交付方案、配置表、复用表和估计，不启动训练。
