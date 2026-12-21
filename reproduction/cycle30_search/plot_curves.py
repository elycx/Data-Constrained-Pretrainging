"""Plot measured decay endpoints and calibration-weighted validation curves."""
import csv
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from design import OUT, ROOT, factors

DEST = OUT / "validation_curves"
DEST.mkdir(exist_ok=True)
fontfile = ROOT / "reproduction/report/assets/NotoSansSC-Regular.ttf"
mpl.font_manager.fontManager.addfont(str(fontfile))
mpl.rcParams.update({"font.family":FontProperties(fname=fontfile).get_name(),
                     "axes.unicode_minus":False,"figure.facecolor":"white","font.size":12})
ink,muted,grid="#142940","#4A6176","#DFE6EE"
colors=["#215AC8","#00816D","#CE511A","#808B9D"]
names=["4D + 2S","2D + 2S","6D + 1S","原始 M=1"]
shapes=["o","s","^","D"]
data=[]
rows=sorted(csv.DictReader((OUT/"schedule_comparison.csv").open()),key=lambda x:float(x["m1_60e_30snap_calibration"]))
assert [r["seed0_trial"] for r in rows[:3]]==[f"m0-{q}-e60" for q in ["02","07","09"]]
for q in ["02","07","09","03"]:
    key=f"m0-{q}-e60"
    src=OUT/"trials"/key
    cfg=json.loads((src/"macro_result.json").read_text())
    score=cfg["scores"]["equal_cost_60e_30snap"]
    points=json.loads((src/"cycle/complete.json").read_text())["snapshots"]
    ep=[p["trained_epochs"] for p in points]
    nll=[p["val"]["nll"] for p in points]
    assert ep==[i+1 for i in range(60) if cfg["pattern"][i%len(cfg["pattern"])]=="decay"]
    assert len(score["positions"])==30
    data.append((cfg,score,ep,nll))

def tx(x,y,s,size=12,c=ink,ha="left",strong=False):
    fig.text(x,y,s,ha=ha,va="center",fontsize=size,color=c,
             path_effects=[mpl.patheffects.withStroke(linewidth=.48,foreground=c)] if strong else [])

def line(x0,x1,y,c=grid,lw=.9):
    fig.add_artist(Line2D([x0,x1],[y,y],transform=fig.transFigure,color=c,lw=lw))

def axes(box):
    ax=fig.add_axes(box)
    for edge in ax.spines.values(): edge.set_visible(False)
    ax.tick_params(length=0,pad=8,labelcolor=muted,labelsize=11)
    ax.grid(axis="y",color=grid,lw=.9)
    ax.set_axisbelow(True)
    return ax

def header(title,sub,num):
    tx(.047,.954,title,24,strong=True)
    tx(.95,.954,num,14,muted,"right")
    tx(.048,.909,sub,13,muted)
    line(.048,.952,.876)

def key(y):
    for i,x in enumerate([.43,.56,.69,.82]):
        fig.add_artist(Line2D([x,x+.026],[y,y],transform=fig.transFigure,
                              color=colors[i],lw=2,ls="--" if i==3 else "-"))
        fig.add_artist(Line2D([x+.013],[y],transform=fig.transFigure,color=colors[i],
                              marker=shapes[i],ms=6))
        tx(x+.034,y,names[i],12,colors[i],strong=True)

def save(name):
    fig.savefig(DEST/(name+".png"),dpi=180)
    fig.savefig(DEST/(name+"_preview.png"),dpi=75)
    plt.close(fig)

import matplotlib.patheffects
fig=plt.figure(figsize=(16,12))
header("三种周期训练方案的单快照验证曲线",
       "按 30 快照集成的校准集 NLL 选出前三名   /   M=1   ·   D13   ·   20M tokens   ·   共享前缀 35 轮，之后训练 60 轮   ·   seed 0","01  /  02")
tx(.048,.844,"D 为衰减轮，S 为恒定轮。下图展示前 14 轮的倍率变化，浅色背景标出 S 轮。",12,muted)
for i,(cfg,score,ep,nll) in enumerate(data[:3]):
    x=.05+i*.312
    color=colors[i]
    tx(x,.797,names[i],19,color,strong=True)
    tx(x+.27,.797,f"{len(ep)} 个衰减末端",12,muted,"right")
    tx(x,.757,["连续 4 次线性衰减，保持恒定 2 轮","连续 2 次线性衰减，保持恒定 2 轮","连续 6 次幂律衰减，保持恒定 1 轮"][i],13)
    tx(x,.723,["峰值 1.05，最低 0.08","峰值 1.05，最低 0.08","峰值 1.05 升至 1.155，最低 0.14，指数 0.65"][i],11.5,muted)
    tx(x,.694,"衰减轮的权重衰减倍率  "+("0.70 → 1.00" if i<2 else "0.583 → 0.833"),11.5,muted)
    for row in range(2):
        ax=fig.add_axes([x+.035,.594-row*.086,.235,.071])
        ax.set(xlim=(0,14),ylim=((0,1.24) if row==0 else (.5,1.07)))
        ax.set_axis_off()
        tx(x,.633-row*.086,["LR","WD"][row],11,muted)
        xx=[];yy=[]
        for j in range(14):
            stage=cfg["pattern"][j%len(cfg["pattern"])]
            if stage=="stable":
                ax.axvspan(j,j+1,color=color,alpha=.11,lw=0)
            f=np.linspace(0,1,81)
            v=[factors(cfg["params"],min(30,j+1),t)[row] if stage=="decay"
               else cfg[["stable_lr","stable_wd"][row]] for t in f]
            xx.extend(j+f);yy.extend(v)
        ax.plot(xx,yy,color=color,lw=1.6)
        ax.axhline(ax.get_ylim()[0],lw=1,color=grid)
line(.048,.952,.485)
tx(.048,.454,"单快照验证 NLL   ↓",16,strong=True)
key(.454)
ax=axes([.088,.132,.858,.278])
ax.set(xlim=(0,60.6),ylim=(4.065,4.142),xticks=np.arange(0,61,5),yticks=np.arange(4.07,4.141,.01))
ax.set_xlabel("共享前缀之后的训练轮次（epoch）",color=muted,labelpad=9)
for i in [3,2,0,1]:
    cfg,score,ep,nll=data[i]
    ax.plot(ep,nll,c=colors[i],lw=1.7 if i!=3 else 1.4,marker=shapes[i],ms=4.2 if i!=3 else 3,
            ls="--" if i==3 else "-",mec="white",mew=.35)
tx(.048,.048,"点为每个衰减轮末端的实测值，连线仅表示先后顺序。恒定轮未做验证，LR 和 WD 倍率分别保持在 1.05 和 0.85。",11.5,muted)
tx(.048,.021,"6D + 1S 的峰值按前缀后的轮次递增，第 30 轮起固定为 1.155。原始 M=1 每轮都做一次线性衰减。",11.5,muted)
save("top3_recipes_validation")

series=[]
for cfg,score,ep,nll in data:
    pts=json.loads((DEST/(cfg["id"]+".json")).read_text())
    assert abs(pts[-1]["val_nll"]-score["validation_nll"])<1e-9
    series.append({p["k"]:p["val_nll"] for p in pts})
fig=plt.figure(figsize=(16,10))
header("快照数量与集成验证 NLL",
       "按 30 快照集成的校准集 NLL 选出前三名   /   M=1   ·   D13   ·   20M tokens   ·   35 轮前缀 + 60 轮训练   ·   seed 0","02  /  02")
tx(.048,.827,"验证 NLL   ↓",16,strong=True)
key(.827)
for j,rect in enumerate([[.09,.417,.353,.31],[.55,.417,.398,.31]]):
    ax=axes(rect)
    tx(rect[0],.767,["全部 30 个入选快照的累积效果","放大后半段"][j],13,strong=True)
    for i in [3,2,0,1]:
        pairs=[(k,v) for k,v in series[i].items() if k>=(15 if j else 1)]
        a,b=zip(*pairs)
        ax.plot(a,b,color=colors[i],lw=2,marker=shapes[i],ms=6,ls="--" if i==3 else "-",mec="white",mew=.65)
    ax.set_xticks([15,18,21,24,27,30] if j else [1,5,10,15,20,25,30])
    ax.set_xlabel("按时间顺序累积的入选快照数 K",color=muted,labelpad=8)
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3f" if j else "%.2f"))
line(.048,.952,.33)
cols=[.05,.288,.435,.58,.742,.945]
for j,t in enumerate(["训练方案","K = 5","K = 10","K = 21","K = 30","K = 30 相对原始的变化"]):
    tx(cols[j],.302,t,12,muted,"right" if j else "left")
for row,i in enumerate([0,1,2,3]):
    y=.261-row*.043
    tx(cols[0],y,names[i],13,colors[i],strong=True)
    for col,k in enumerate([5,10,21,30],1):
        tx(cols[col],y,f"{series[i][k]:.5f}",13,colors[i] if k==30 else ink,"right",k==30)
    tx(cols[5],y,f"{series[i][30]-series[3][30]:+.5f}" if i!=3 else "基线",12,ink,"right")
line(.048,.952,.104)
tx(.048,.071,"各方案从全部衰减末端按顺序等距抽取 30 个快照。每个点只用入选序列的前 K 个，在校准集上重新拟合非负权重，再计算验证 NLL。",11.5,muted)
tx(.048,.034,"各方案达到相同 K 时的训练轮次可能不同。K = 30 对应推理开销约 10.73 GFLOPs/token，原始 M=1 使用第 2、4、…、60 轮。",11.5,muted)
save("top3_ensemble_validation")
