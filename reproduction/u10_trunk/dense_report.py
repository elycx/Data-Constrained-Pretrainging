"""Two-level calibration selection and complete equal-compute suffix curves."""
import csv
import json
from pathlib import Path
from dense_search import OUT, FULL, DEPTHS, arms, folder, read
from cim_common import digest


def write_csv(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main():
    catalog=read(OUT/"plan.json")
    rows=[]; leaders=[]; coarses=[]
    for d,i in catalog["grid"]:
        p=read(folder(d)/"plan.json")
        g=p["groups"][i]
        record=read(OUT/f"d{d}"/g["id"]/"results.json")
        assert record["identity"]==dict(catalog=digest(OUT/"plan.json"),depth=d,group=i)
        curve=record["results"]
        assert len(curve)==len(arms(p))
        for a,r in zip(arms(p),curve,strict=True):
            assert all(r[k]==v for k,v in a.items()) and r["actual_flops"]==p["actual_flops"]
            assert r["k"]*p["rows_per_epoch"]+r["trunk_rows"]==p["rows"]
            assert r["solver_gap"]<=1e-7
        best=min(curve,key=lambda r:(r["calibration_nll"],r["k"]))
        assert best==record["best"]
        coarse_ks={a["k"] for a in p["arms"]}
        coarse=min((r for r in curve if r["k"] in coarse_ks), key=lambda r:r["calibration_nll"])
        coarses.append(coarse)
        leaders.append(dict(**best,coarse_k=coarse["k"],coarse_validation_nll=coarse["validation_nll"],
                            validation_delta_to_coarse=best["validation_nll"]-coarse["validation_nll"]))
        rows.extend(curve)
    leaders.sort(key=lambda r:(r["calibration_nll"],r["depth"],r["k"]))
    b=leaders[0]
    assert b["calibration_nll"]==min(r["calibration_nll"] for r in rows)
    assert len(rows)==catalog["expected"] and len(leaders)==len(catalog["grid"])
    write_csv(OUT/"all_suffixes.csv",rows)
    write_csv(OUT/"best_by_tuple.csv",leaders)
    coarse=min(coarses,key=lambda r:r["calibration_nll"])
    lines=["# U=10M、C=1e18：长 stable 主干的逐轮后缀搜索","",
           f'按 calibration 先选各组合的后缀，再在 {len(leaders)} 组中取最优。首选为 **D{b["depth"]}（{b["N"]:,} 个非嵌入参数），peak LR {b["lr"]:.1f}×，peak WD {b["wd"]:.1f}×**。'
           f'主干训练 {b["trunk_epochs"]:.2f} 个 epoch，最后 {b["k"]} 个锚点各接 1 个 epoch 的线性 decay；'
           f'后缀占主干 {b["suffix_pct"]:.2f}%。使用全部 {b["k"]} 个末端，validation NLL 为 **{b["validation_nll"]:.6f}**，calibration NLL 为 {b["calibration_nll"]:.6f}。',"",
           f'在同一批长轨迹上只允许原先三档后缀（约 25%、50%、75%），校准首选为 D{coarse["depth"]}，LR {coarse["lr"]:.1f}×，WD {coarse["wd"]:.1f}×，K={coarse["k"]}，validation NLL 为 {coarse["validation_nll"]:.6f}。'
           f'精细搜索相对三档搜索的 validation 变化为 {b["validation_nll"]-coarse["validation_nll"]:+.6f}。',"",
           "## 各尺寸的校准首选","", "| 模型 | 实测 LR/WD 组合数 | Peak LR | Peak WD | 主干 epoch | 后缀长度 K | 后缀占比 | Validation NLL |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for d in DEPTHS:
        items=[r for r in leaders if r["depth"]==d];r=items[0]
        lines.append(f'| D{d} | {len(items)} | {r["lr"]:.1f}× | {r["wd"]:.1f}× | {r["trunk_epochs"]:.2f} | {r["k"]} | {r["suffix_pct"]:.2f}% | {r["validation_nll"]:.6f} |')
    winner_curve=sorted((r for r in rows if (r["depth"],r["lr"],r["wd"])==(b["depth"],b["lr"],b["wd"])),key=lambda r:r["k"])
    neighbors=[r for r in winner_curve if abs(r["k"]-b["k"])<=2]
    lines+=["","## 首选组合附近的逐轮结果","","| 后缀 K | 主干 epoch | 后缀占比 | Calibration NLL | Validation NLL |","|---:|---:|---:|---:|---:|"]
    for r in neighbors:
        lines.append(f'| {r["k"]} | {r["trunk_epochs"]:.2f} | {r["suffix_pct"]:.2f}% | {r["calibration_nll"]:.6f} | {r["validation_nll"]:.6f} |')
    lines+=["","## 比较口径","",
            f"共得到 {len(rows):,} 个等算力的候选后缀。D9、D10、D12 各测 LR 0.6/0.8/1.0× 与 WD 0.5/1.0/1.5× 的九种组合；D8、D11、D13 各测 0.8×/1.0× 中心组。"
            "模型尺度的结论限于这批实测组合与单个随机种子。","",
            "若一组预算可训练 Q 行、每个 epoch 有 E 行，K 条侧枝花费 KE 行，主干恰好使用 Q−KE 行；"
            "候选快照是该段主干最后 K 个连续锚点各自延伸出的 1-epoch decay 末端。K 由 1 枚举到 ⌊Q/(2E)⌋，"
            "因此增加一条侧枝同时将主干缩短一个 epoch。行级余数保留在主干。每个深度按自己的行 FLOPs 计费，C 含主干和全部入选方案的侧枝。"
            "长主干和所有分叉作为不同候选共用的实验数据，总搜索开销大于单个候选的 C。","",
            "每次分叉完整继承并在侧枝结束后恢复主干的优化器、权重和随机数状态。主干使用 200 步 warmup，之后 LR 恒定；侧枝固定从 peak LR 线性降至 8%，"
            "WD 从 peak 的 70% 升至 100%，主干 WD 为 peak 的 85%。后缀延伸到 warmup 区间时，这些早期侧枝也从配置的 peak LR 起步。"
            "每个 K 单独在 calibration 上拟合非负和为 1 的权重。validation 仅作报告，所有评分均为 I=∞。","",
            "[各组合首选](best_by_tuple.csv) · [全部后缀](all_suffixes.csv) · [后缀曲线](suffix_curves.png)"]
    repeated=[]
    for d in DEPTHS:
        source=folder(d)/"lr080_wd100"/"results.json"
        baseline=read(source)["results"]
        dense={r["k"]:r for r in rows if r["depth"]==d and r["lr"]==.8 and r["wd"]==1.}
        repeated.extend(abs(dense[r["k"]]["validation_nll"]-r["validation_nll"]) for r in baseline)
    lines[-1:-1]=[f"此前 6 个尺寸的中心组（每组 3 个后缀）另跑过一次。在相同 K 上，两轮 validation NLL 的最大绝对差为 {max(repeated):.6f}。"
                  "因此逐轮与三档的收益使用本次同一条长主干上的分数计算；最优 K 的跨运行稳定性还未单独测量。",""]
    (OUT/"results.md").write_text("\n".join(lines)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties,fontManager
    from cim_common import ROOT
    font=ROOT/"reproduction/report/assets/NotoSansSC-Regular.ttf"
    fontManager.addfont(str(font))
    plt.rcParams.update({"font.family":FontProperties(fname=font).get_name(),"axes.unicode_minus":False})
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True)
    for d,ax in zip(DEPTHS,axes.flat,strict=True):
        items=[r for r in leaders if r["depth"]==d]
        for j,r in enumerate(items):
            line=[x for x in rows if (x["depth"],x["lr"],x["wd"])==(d,r["lr"],r["wd"])]
            color="#215FA5" if j==0 else "#AABAC8"
            ax.plot([x["suffix_pct"] for x in line],[x["validation_nll"] for x in line],color=color,
                    lw=1.8 if j==0 else .8,alpha=1 if j==0 else .65,zorder=3 if not j else 1)
        r=items[0]
        ax.scatter(r["suffix_pct"],r["validation_nll"],s=40,c="#CF541D",zorder=4)
        ax.set_title(f'D{d}   ·   {r["N"]/1e6:.1f}M',loc="left")
        ax.text(.97,.95,f'LR {r["lr"]:.1f}×  WD {r["wd"]:.1f}×\nK={r["k"]}  NLL {r["validation_nll"]:.5f}',transform=ax.transAxes,va="top",ha="right")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlim(0,100)
    fig.suptitle("等训练算力下，侧枝覆盖多长的主干后缀最合适？",x=.075,ha="left",fontsize=19)
    fig.subplots_adjust(left=.075,right=.98,top=.89,bottom=.14,hspace=.34,wspace=.26)
    fig.text(.015,.5,"Validation NLL",rotation=90,va="center")
    fig.text(.5,.08,"连续后缀占该方案主干长度的百分比",ha="center")
    fig.text(.075,.025,"蓝线为各尺寸的校准首选 LR/WD，橙点为该组合的校准首选 K。灰线为同尺寸的其他组合。各面板纵轴独立。")
    fig.savefig(OUT/"suffix_curves.png",dpi=160)
    plt.close(fig)
    print(b)


if __name__=="__main__":main()
