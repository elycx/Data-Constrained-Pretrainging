"""Write the fixed-U report and comparison plots from verified experiment scores."""
import numpy as np

from experiment import OUT
from cim_common import ROOT


def report(law, leaders, selections, curves, diagnostics):
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties,fontManager
    font = ROOT/"reproduction/report/assets/NotoSansSC-Regular.ttf"
    fontManager.addfont(str(font))
    plt.rcParams.update({"font.family":FontProperties(fname=font).get_name(),"axes.unicode_minus":False})
    env = law["envelope"]
    fig, (ax, sx) = plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    colors = ("#347EB0","#288455","#97559B")
    domain = np.geomspace(.5,2)
    ax.plot(domain,env["A"]*domain**env["s"],color="#333333",label="最优 loss 的幂律拟合")
    lines = [
        "# U=10M 下 stable 主干与单 epoch decay 侧枝的 scaling law","",
        "每个预算测同样的 30 个模型和超参数组合。固定一个组合后，在同一轨迹上逐个枚举可用后缀 K。"
        "在 calibration 上拟合集成权重、选择该组合的 K，再比较不同组合。下表在独立 validation 上报告 I=∞ 的 NLL。","",
        "| C (FLOPs) | 选择方式 | 深度 | 非嵌入参数（M） | Peak LR 倍率 | Peak WD 倍率 | 后缀 K | 主干 epoch | 后缀占主干 | 实测 validation NLL |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    def line(r,mode,field):
        return (f'| {r["C"]:.0e} | {mode} | D{r["depth"]} | {r["N"]/1e6:.2f} | {r["lr"]:.1f} | '
                f'{r["wd"]:.1f} | {r["k"]} | {r["trunk_epochs"]:.2f} | {r["suffix_pct"]:.2f}% | {r[field]:.6f} |')
    for idx, r in enumerate(leaders):
        ss = [s for s in selections if s["C"]==r["C"]]
        lines.extend([line(r,"实测校准最优","validation_nll"), line(ss[0],"全数据 law 预测","actual_validation"),
                      line(ss[1],"留出该 C 后预测","actual_validation")])
        x = r["C"]/1e18
        ax.scatter(x,r["validation_nll"],c=colors[idx],s=52,zorder=3,
                   label="实测校准最优" if idx==0 else None)
        ax.scatter(x,ss[1]["actual_validation"],marker="x",c="#BD591E",s=66,zorder=4,
                   label="留出该 C 后预测组合的实测值" if idx==0 else None)
        curve = next(c for (C,d,_),c in curves.items() if C==r["C"] and d==r["depth"]
                     and c[0]["lr"]==r["lr"] and c[0]["wd"]==r["wd"])
        sx.plot([v["suffix_pct"] for v in curve],[v["validation_nll"] for v in curve],
                color=colors[idx],label=f'C={r["C"]:.0e}，D{r["depth"]}')
        sx.scatter(r["suffix_pct"],r["validation_nll"],color=colors[idx],s=34)
    ax.set(xscale="log",xticks=[.5,1,2],xticklabels=["0.5","1","2"],xlabel="训练 FLOPs（×10¹⁸）",ylabel="Validation NLL",
           title="三个训练预算的最优集成")
    ax.minorticks_off()
    sx.set(xlabel="后缀占主干的百分比",ylabel="Validation NLL",title="各预算实测首选组合的后缀曲线")
    for p in (ax,sx):
        p.legend(frameon=False,fontsize=8)
        p.spines[["top","right"]].set_visible(False)
        p.grid(axis="y",alpha=.2)
    fig.savefig(OUT/"scaling_law.png",dpi=165)
    plt.close(fig)
    lines.extend(["","## Loss 随算力的变化","",
       f'对三个预算的实测校准最优组合，用 validation NLL 拟合幂律，得到 **L(C) = {env["A"]:.6f} × (C / 10¹⁸)^({env["s"]:.6f})**。'
       f'三个点上最大绝对残差为 {env["max_abs_error"]:.6f}。这是固定 10M 唯一训练 token、5e17 至 2e18 FLOPs 范围内的局部斜率；仅三个预算点不足以估计不可约 loss。',"",
       "## 如何从 law 选择组合","",
       "设 x=ln(C/10¹⁸)、z=ln(N/81346560)、a=ln(LR倍率/0.8)、b=ln(WD倍率)。对每条轨迹先求校准最优 K。"
       "用 log NLL 对这四个变量及其二次项、交互项做岭回归。对每个预算，取预测校准 loss 最小的已测组合。"
       "validation 方程估计该组合在最优 K 附近的 loss，仅用于报告。","",
       "后缀独立拟合。令 R 为预算可训练的总行数除以每 epoch 行数，用相同候选特征预测 "
       "ln[(K+0.5)/(R−2K+0.5)]，反算后将 K 取最近的合法整数。每多一条侧枝，主干减少一整个 epoch，行级余数保留在主干上。","",
       "| 项 | log 校准 NLL | log validation NLL | 后缀方程 |","|---|---:|---:|---:|"])
    for f in dict.fromkeys(k for n in ("calibration","validation","suffix") for k in law[n]):
        lines.append("| "+" | ".join([f]+[f'{law[n].get(f,0):.8f}' for n in ("calibration","validation","suffix")])+" |")
    lines.extend(["","## 留出预测检验","",
       "分别把整个预算或整个 (深度, LR, WD) 组留出。后一种留出同时移走该组合在所有 C 的结果。每个外层训练集内，"
       "用按组合分的五折校准误差选择岭惩罚及预算交互项，选择后缀方程时使用预测 K 的实测校准损失增量。只有训练集含三个预算时才拟合 x²。",
       "","| 外层检验 | 组合数 | Validation profile NLL 的 MAE | RMSE | 选择后缀引入的平均校准 NLL 增量 | K 绝对偏差中位数 |",
       "|---|---:|---:|---:|---:|---:|"])
    for key, desc in (("held_out_budgets","按预算"),("held_out_configs","按超参数组合")):
        v = diagnostics[key]
        lines.append(f'| {desc} | {v["n"]} | {v["validation_profile_mae"]:.6f} | {v["validation_profile_rmse"]:.6f} | {v["mean_suffix_calibration_regret"]:.6f} | {v["median_abs_k_error"]:.1f} |')
    lines.extend(["", "## 最优配置的分辨率", "",
                  "同一首选轨迹上，列出 calibration NLL 距最低点不超过 0.001 的所有 K。另一列是将每组后缀都优化后，校准第二名落后第一名的幅度。","",
                  "| C | 接近最优的 K | 校准第二名 (D, LR, WD, K) | 第二名校准 NLL 增量 | 第二名 validation NLL 增量 |",
                  "|---:|---|---|---:|---:|"])
    from itertools import groupby
    for row in law["near_optima"]:
        spans = []
        for _, items in groupby(enumerate(row["within_001_k"]), lambda t:t[1]-t[0]):
            vals = [k for _,k in items]
            spans.append(str(vals[0]) if len(vals)==1 else f"{vals[0]}–{vals[-1]}")
        lines.append(f'| {row["C"]:.0e} | {", ".join(spans)} | (D{row["runner_depth"]}, {row["runner_lr"]:.1f}, {row["runner_wd"]:.1f}, {row["runner_k"]}) | {row["runner_calibration_delta"]:+.6f} | {row["runner_validation_delta"]:+.6f} |')
    lines.extend(["",
       "三个预算各测 D9、D10、D11 的全部 3×3 LR/WD 组合，D8、D12、D13 仅测 (0.8, 1.0) 中心组合。"
       "模型大小采用非嵌入参数量，LR/WD 倍率相对于每个 (C,N) 各自的迁移基准。CSV 同时给出乘到各优化器参数组基础 LR 上的 peak_lr_multiplier，以及实际 peak_wd。"
       "单种子结果仅支持在本次网格上选优，许多 K 共用快照，不能把它们当成独立训练重复。","",
       "[各预算预测](predictions.csv) · [实测最优](empirical_best.csv) · [全部 90 条轨迹的最优后缀](best_by_tuple.csv) · "
       "[全部后缀](all_suffixes.csv) · [方程系数](law.json) · [结果图](scaling_law.png)"])
    (OUT/"results.md").write_text("\n".join(lines)+"\n")
