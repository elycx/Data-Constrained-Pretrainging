# 从新集群启动

## 资源与依赖

使用 Linux x86_64、Git、Python 3.12、zstd 命令行、CUDA 13 兼容驱动和编译工具。提交端与计算节点共享解释器、子模块、数据、仓库和支持文件锁与原子改名的输出目录。默认每项申请一张 H100 80GB、8 CPU、96 GiB 主存、23 小时 50 分钟。正式入口检查 Hopper 架构、BF16、单卡可见性及至少 75 GiB 显存。

### 解释器和 FA3

1. 使用完整克隆，在仓库根目录执行命令。固定的 upstream 提交为 `43e3588795c96b161909f09e56b87316f1579770`。训练通过 `src/runtime.py` 加载其模型与优化器定义。请勿直接运行上游训练脚本。
2. 在相同的 Python 环境准备 [基础依赖](requirements.txt)和 **Hopper 版 FA3**。原站点 CPU 预检使用 torch 2.14.0+cu130、Triton 3.8.0、NumPy 2.5.3、SciPy 1.18.1、flash-attn 3.0.0b1+cu130.torch2.14.sm90a。FA3 二进制包由站点提供，需匹配 Python、PyTorch、CUDA、sm90a 和系统 ABI。仓库不分发该二进制包，基础依赖也不包含它。仅安装普通 flash-attn 2 或 kernels 无法启动。
3. 设置 `PYTHON` 指向已准备好的解释器。若基础依赖不匹配，启动脚本会切换到仓库私有 venv，已安装的 FA3 可能不可见。建议先把基础版本配齐。若从头生成 FineWeb，还要在同一解释器预装 [数据依赖](prepare-requirements.txt)，并准备网络与缓存空间。已有完整数据时优先指定数据目录。

```bash
export PYTHON="$(command -v python)"
command -v zstd
"$PYTHON" -B src/check.py
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src" "$PYTHON" -B -c 'from hopper import identity; print(identity())'
"$PYTHON" -B tests/hopper_test.py
```

第一项 Python 检查核对四档配置。第二项应显示 FA3 版本、Python 接口和 CUDA 扩展的 SHA-256、BF16 与静态编译标记。最后一项用 CPU 参考实现验证长短窗口和梯度检查器，还会故意传入错误窗口确认能拦截。以上步骤均不申请 GPU。

40M 首轮有 4,104 个唯一快照，80M 有 3,516 个。逐 token FP32 预测压缩前分别约 199 GB 和 170 GB。还需容纳模型、优化器、多级分叉断点和集成结果。建议每档先预留 1 TB，持续监控配额，尤其是多卡并行扩搜时。启动检查只检查当时剩余的空间，无法预留并发所需容量。

## 数据与环境变量

以下示例用 80M。换成 40M 时把脚本名和 `LS80_` 前缀中的数字一起改成 40。10M、20M 使用各自的数字。所有相对路径均以仓库根目录为基准。

```bash
export LS_RUNS="$PWD/runs-$(git rev-parse --short HEAD)"
export LS_DATA="$PWD/data"
bash run80.sh --plan
bash run80.sh --check
```

- `--plan` 只读配置。其余模式先核验固定的 upstream 子模块、依赖和配置。无数据时，使用作者的 prepare_data.py 生成对应档位。已有数据可在预检前设置 `LS80_SOURCE=/path/to/splits`，目录必须有 train.bin、val.bin 和 calib.bin。也可直接放在 `$LS_DATA/u80`。80M 的原始训练文件应为 160,000,000 字节。
- 对照 [清单](configs/data.json) 校验原始训练集、所有较小档位的前缀、校准和验证集。训练时才截掉短批。不得手动裁剪原始文件或跳过校验。
- 按站点设置 `LS80_PARTITION`、`LS80_ACCOUNT`、`LS80_QOS`、`LS80_GRES`、`LS80_TIME`。默认 GRES 为 `gpu:h100:1`。使用镜像时设置 `LS80_TORCH_INDEX`。离线站点须预置依赖、数据和子模块。

## 如何判断预检和训练是否成功

以 80M 为例，所有文件均在 `$LS_RUNS/u80_s0/` 下。每次续跑保持相同的 `LS_RUNS`。

| 阶段 | 成功信号 | 失败时检查 |
|---|---|---|
| CPU 预检 | 日志有 `PASS paper-v1`，生成 `manifest.json`、`preflight.ok` | Python 路径、FA3 扩展、原始数据字节数和 SHA-256、子模块与目录是否属于同一版本 |
| 数组提交 | `wave_0001.json`、对应校验值和 `submissions.log` | Slurm 资源、配额和已有控制器。排队期间尚无 GPU 自检结果 |
| GPU 自检 | 日志有 `GPU SELFTEST PASS`，`selftest/` 写入每项的 JSON | FA3 架构与 ABI、窗口语义、编译日志、非有限值和显存溢出 |
| 正式训练 | `progress/` 的 work 递增，`epoch_predictions/` 有快照 | 先检查任务日志、STOP、剩余存储及 `recovery/` |
| 首轮结束 | `ensemble.csv` 中 10M、20M、40M、80M 依次有 72、96、72、108 点 | 核对完整数组和每点的完成文件 |
| 搜索收敛 | `winners.csv`、`summary.md`，10M、20M、40M、80M 依次有 18、24、18、27 个赢家 | 首轮还不能判定收敛，需完成 dev 扩搜 |

每个正式进程先在 GPU 上将 FA3 的 1,024 和 2,048 左窗口与显式 FP32 因果掩码作对照，输出及 Q、K、V 梯度的相对 L2 误差须分别不超过 0.03。这是用于发现内核或掩码异常的工程阈值，不代表训练结果允许偏差 3%。随后用该任务真实模型和微批做四次试更新及两次完整评估。检查通过后复原初始权重、优化器、随机状态和行序，再开始正式训练或读取同版断点。试更新不进入轨迹、快照池和论文预算，实际耗时计入卡时。

10M、20M 每个深度首次训练前自检遇到 CUDA OOM 时，从首选值沿 30 → 24 → 20 → 16 → 12 逐档减小微批，在全新进程重试。全局每步 240 行，累积次数相应增加。成功后将实际微批固定在 `microbatch/D<深度>.json`。同深度的所有任务与扩搜须沿用该值。失败记录写入 `microbatch/`，实际微批见 `ensemble.csv` 的 `microbatch` 列。40M 和 80M 保持固定微批。

自检 JSON 中 `first_step_s` 包含首次编译，`train_step_s` 为随后三步平均，`eval_s` 为第二次评估时间，`peak_allocated_bytes` 为 PyTorch 分配的峰值显存。它们适合初步排查，持续吞吐以多个完整轮次的进度日志为准。定档后显存不足、候选耗尽或其他自检失败时保留日志并停止，禁止改动已锁定的微批或切换内核。

## 首轮、续跑与暂停

```bash
bash run80.sh --parallel 2 --first-wave
```

在同一个输出目录去掉 `--first-wave` 再运行会继续搜索。没有 Slurm 时，在已分配且只暴露一张 GPU 的环境里用 `--local`。同一档仅运行一个控制器，跨集群无共享调度锁。控制器用 sbatch --wait 等待整个数组，遇到任务失败时检查 submissions.log 和 logs/。退出提交端不保证已提交的任务退出。

- 接近时限时保存当前步、模型、优化器、随机状态和预测索引，退出码 75 表示等待续跑。Slurm 控制器会重发未完成组。单卡分配即将到期时，在新的分配中重新执行原命令。
- 请求暂停可创建 `$LS_RUNS/u80_s0/STOP`。运行中的任务会在检查点保存后退出，等待中的任务不会被自动撤销。授权恢复前核对旧数组和控制器已停止，再移走 STOP 并执行相同命令。
- 被抢占或提交失败时先查看队列、日志和磁盘。恢复使用相同版本、同一解释器、同一输出目录。不要更换源码、数据或在训练目录重建配置。不要加载来源不明的模型断点。
- [结果字段和汇总](analysis/README.md) 说明首轮与扩搜的区别。运行期间请保留 manifest.json、wave 文件、日志和断点。

## 离线验证

`python -B src/check.py` 用标准库核验子模块、四档调度、分叉步数及合并结果。Linux 已装好训练依赖时，`python -B tests/controller_test.py 80` 在临时目录使用模拟分数检查首轮、部分续跑、扩搜和汇总。可把参数改为 10、20 或 40。两项测试均不提交训练。
