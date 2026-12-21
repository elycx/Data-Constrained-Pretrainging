"""Figures for post-prefix validation and unrestricted inference on the fixed 60-epoch comparison."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np

from design import OUT, ROOT

DEST = OUT / "validation_curves" / "infinite"
TRIAL = OUT / "trials"
font = ROOT / "reproduction/report/assets/NotoSansSC-Regular.ttf"
fontManager.addfont(str(font))
plt.rcParams.update({"font.family":FontProperties(fname=font).get_name(), "font.size":11,
                     "axes.unicode_minus":False, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False, "axes.spines.bottom":False, "xtick.major.size":0,
                     "ytick.major.size":0, "text.color":"#152F40","axes.labelcolor":"#394F60",
                     "xtick.color":"#435867","ytick.color":"#435867","figure.facecolor":"white"})
blue, teal, orange, purple, gray = "#245CB3","#007C67","#B84C17","#8250A0","#78848D"
names = ["stable 主干 + 线性 decay 侧支", "2-epoch 线性", "4 decay + 2 stable",
         "1-epoch 线性", "1-epoch 调参", "全程 stable", "2-epoch 调参",
         "2 decay + 2 stable", "stable 主干 + 调参 decay 侧支", "6 调参 decay + 1 stable",
         "1 stable + 1 decay"]
short = ["主干 + 线性侧支","2 轮线性","4D + 2S","1 轮线性","1 轮调参","全程 stable",
         "2 轮调参","2D + 2S","主干 + 调参侧支","6D + 1S（调参）","1S + 1D"]


def read(p):
    return json.loads(p.read_text())


def number(t):
    if t.startswith("m"):
        return int(t.split("-")[1])
    if t.endswith("b04e9b9738b157"):
        return 3
    return None


def label(t):
    idx = number(t)
    return short[idx] if idx is not None else f"1 轮搜索 · {t[3:9]}"


def score(trials, cost=60):
    return read(DEST / "scores" / "__".join(trials) / f"e{cost}.json")


def series(trial, stop):
    cfg = read(TRIAL/trial/"trial.json")
    source = Path(cfg.get("archive", TRIAL/trial/"cycle"))
    return [(p.get("trained_epochs",p.get("cycle")), p["val"]["nll"])
            for p in read(source/"complete.json")["snapshots"]
            if p.get("role","end")=="end" and p.get("trained_epochs",p.get("cycle"))<=stop]


def title(fig, main, sub):
    fig.text(.075,.955,main,size=22,va="top",weight="bold")
    fig.text(.075,.899,sub,size=11.4,color="#405D6C",va="top")


def axes_style(ax):
    ax.grid(axis="y",lw=.7,color="#DDE5EA")
    ax.set_axisbelow(True)
    ax.tick_params(pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))


def store(fig, name):
    fig.savefig(DEST / (name+".png"), dpi=165, facecolor="white")
    plt.close(fig)


def raw_curves(pair):
    fig, axes = plt.subplots(2,2,figsize=(14.2,9.1))
    fig.subplots_adjust(left=.075,right=.975,top=.805,bottom=.168,hspace=.70,wspace=.22)
    title(fig,"单个快照的 validation NLL","U = 20M，D13。从相同的 35-epoch 前缀出发；每个点是一次实测，NLL 越低越好。")
    groups = [[(f"m0-{i:02}-e60",label(f"m0-{i:02}-e60")) for i in indexes]
              for indexes in ((3,1,4,6),(3,2,7,9,10),(3,0,8,5))] + [
                 [(t,f"分支 {i} · {label(t)}") for i,t in enumerate(pair)]]
    for j,(ax,rows) in enumerate(zip(axes.flat,groups)):
        axes_style(ax)
        ax.set_title(["周期长度与 LR/WD","在周期之间插入 stable","stable 主干与独立 decay 侧支",
                      "校准集首选 M=2 的两条分支"][j],loc="left",fontsize=14,pad=11)
        for i,(trial,name) in enumerate(rows):
            epoch,nll=zip(*series(trial, 30 if j==3 else 60))
            palette = {3:gray, 1:blue, 4:teal, 6:orange, 2:blue, 7:teal, 9:purple, 10:orange, 0:blue, 8:teal, 5:orange}
            col=palette.get(number(trial),blue if i==0 else teal)
            ax.plot(epoch,nll,label=name,color=col,lw=1.5,ls="--" if i==0 and j<3 else "-",
                    marker="o",ms=2.8)
        ax.set_xlim(0,30.5 if j==3 else 61)
        ax.set_xticks(np.arange(0,31,5) if j==3 else np.arange(0,61,10))
        ax.set_xlabel("每条分支的前缀后训练 epoch" if j==3 else "前缀后训练 epoch")
        ax.legend(loc="upper left", bbox_to_anchor=(0,-.25), frameon=False, ncol=3,
                  fontsize=9.4,handlelength=1.7,columnspacing=1.1,borderaxespad=0)
    fig.text(.075,.024,"D 代表 decay，S 代表 stable。周期方案只记录 decay 末端；侧支方案将主干与侧支训练都计入横轴。各面板纵轴范围不同。",size=10,color=gray)
    store(fig,"snapshot_validation_curves")


def ensemble_curves(complete):
    curves=complete["curves"]
    fig,axes=plt.subplots(1,2,figsize=(14.2,6.5),gridspec_kw={"width_ratios":[1,1.13]})
    fig.subplots_adjust(left=.075,right=.965,top=.72,bottom=.245,wspace=.23)
    title(fig,"随训练推进的 ensemble validation NLL","每个预算点均用当时全部合格快照在 calibration 上重新拟合权重，再在 validation 上评分。")
    handles=[]
    for k,t in enumerate(curves):
        points=[score(t,c) for c in (4,8,12,20,30,40,50,60)]
        m=len(t)
        name="原线性" if k<2 else "校准集首选"
        for j,ax in enumerate(axes):
            picked=points if j==0 else points[-4:]
            line,=ax.plot([p["cost"] for p in picked],[p["validation_nll"] for p in picked],
                          lw=1.9,marker="o" if m==1 else "s",ms=4.5,c=blue if m==1 else orange,
                          ls="--" if k<2 else "-",alpha=.75 if k<2 else 1,
                          label=f"M={m} · {name}")
            if j==0: handles.append(line)
    for j,ax in enumerate(axes):
        axes_style(ax)
        ax.set_title(["全部训练预算","最后 30 个 epoch 放大"][j],loc="left",fontsize=14,pad=10)
        ax.set_xticks([4,12,20,30,40,50,60] if j==0 else [30,40,50,60])
        ax.set_xlabel("前缀后累计训练 epoch（所有分支合计）",labelpad=8)
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.50,.142),ncol=4,frameon=False)
    desc=[" / ".join(label(t) for t in team) for team in complete["leaders"]]
    fig.text(.075,.057,f"首选配置按 60 epoch 的 calibration NLL 确定。M=1 为 {desc[0]}；M=2 两支为 {desc[1]}。",size=10.5,color=gray)
    store(fig,"ensemble_validation_curves")


def final_comparison(complete):
    singles=[score([f"m0-{i:02}-e60"]) for i in range(11)]
    with (OUT/"m2_comparison.csv").open() as f:
        earlier=list(csv.DictReader(f))
    pairs=[score([r["seed0"],r["seed1"]]) for r in earlier]
    matched={number(r["seed0"]):p for r,p in zip(earlier,pairs) if r["same_schedule"]=="True"}
    leaders=[score(t) for t in complete["leaders"]]
    fig=plt.figure(figsize=(14,9.6))
    title(fig,"无限推理预算下的最终 validation NLL","相同 35-epoch 前缀，之后共训练 60 epoch。M=1 的每种方案独享 60 epoch；shared-prefix M=2 每支各用 30 epoch，侧支训练计入成本。")
    fig.text(.075,.825,"相同 schedule 的对照",fontsize=15,weight="bold")
    fig.text(.53,.825,"全部配置",fontsize=15,weight="bold")
    ax=fig.add_axes([.077,.222,.393,.53]); ax.axis("off")
    ax.set(xlim=(0,1),ylim=(-.7,11.5))
    for x,s in [(0,"训练方案"),(.69,"M=1"),(.985,"M=2")]:
        ax.text(x,11.25,s,ha="left" if x==0 else "right",color=gray,size=10)
    for row,i in enumerate(sorted(range(11),key=lambda i:singles[i]["calibration_nll"])):
        y=10.3-row
        ax.axhline(y-.45,color="#E8EDF1",lw=.8)
        ax.text(0,y,names[i],va="center",size=10.6)
        for x,col,p in [(.69,blue,singles[i]),(.985,orange,matched.get(i))]:
            ax.text(x,y,f'{p["validation_nll"]:.5f}  ({p["k"]})' if p else "—",
                    color=col if p else gray,ha="right",va="center",size=10.1)
    fig.text(.53,.767,"每点一个配置。菱形标出各自的 calibration 首选。",color=gray,fontsize=10)
    axes=[fig.add_axes([.55,.57,.405,.125]),fig.add_axes([.55,.326,.405,.145])]
    rng=np.random.default_rng(72)
    for j,ax in enumerate(axes):
        for level,(pool,col,winner) in enumerate(zip((singles,pairs),(blue,orange),leaders)):
            values=np.array([p["validation_nll"] for p in pool])
            jit=rng.uniform(-.15,.15,len(pool))
            ax.scatter(values,level+jit,s=19,color=col,alpha=.56,linewidths=0)
            ax.scatter(winner["validation_nll"],level,marker="D",s=60,c=col,edgecolor="#14293A",lw=1.25,zorder=3)
        ax.set_yticks([0,1],["M=1","M=2"]); ax.set_ylim(-.4,1.4)
        if j: ax.set_xlim(min(p["validation_nll"] for p in singles+pairs)-.0007,
                          max(p["validation_nll"] for p in leaders)+.006)
        ax.grid(axis="x",color="#DBE3E9",lw=.7); ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(6)); ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.set_title("全部范围" if not j else "低 NLL 区域放大",fontsize=11,loc="left",pad=8)
    for y,m,win,col in zip([.206,.154],[1,2],leaders,[blue,orange]):
        fig.text(.53,y,f'M={m}  {win["validation_nll"]:.5f}   ·   '+ " / ".join(label(t) for t in win["trials"])+f'   ·   {win["k"]} 个快照',color=col,size=12)
    gap=leaders[1]["validation_nll"]-leaders[0]["validation_nll"]
    fig.text(.075,.117,f"按 calibration 选方案后，M=2 减 M=1 的 validation NLL 为 {gap:+.5f}。",fontsize=13,weight="bold")
    fig.text(.075,.064,"括号为全部候选快照数，横线表示缺少同配置的双分支实验。11 个 M=1 和 105 个 M=2 组合分别排名。",fontsize=10.5,color=gray)
    fig.text(.075,.032,"推理不限制快照个数；每个方案使用它定义的全部末端快照，拟合非负、和为 1 的权重。侧支方案取 decay 末端，全程 stable 方案取 stable 末端。",fontsize=10.5,color=gray)
    store(fig,"final_validation_I_infinite")


if __name__=="__main__":
    complete=read(DEST/"complete.json")
    raw_curves(complete["leaders"][1])
    ensemble_curves(complete)
    final_comparison(complete)
