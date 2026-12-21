"""Compare the original M=3 benchmark and later D13 schedules at full training cost."""
import csv
import numpy as np
from plot_infinite import DEST, OUT, blue,teal,orange,purple,gray, axes_style, read,plt,store,title

base=OUT.parent
archive=base/"u20_c3e18_paper_vs_shared_m2m3"
ddss=base/"u20_d13_ddss_3e18"
with (ddss/"comparison.csv").open() as f:
    finite=[r for r in csv.DictReader(f) if r["I"]!="inf"]
x=np.array([int(r["I"])/1e9 for r in finite])
fig=plt.figure(figsize=(14.4,7.1))
title(fig,r"U = 20M、C = $3\times10^{18}$ 时的最终 validation NLL",
      "独立 M=2、M=3 采用原论文配置（D12）；共享前缀和后续单轨迹实验采用 D13。每条轨迹的训练成本按所属方案计入总预算。")
ax=fig.add_axes([.085,.28,.42,.47])
for key,caption,col,marker,ls in [("archived_M1","旧 M=1",gray,"o","--"),
                                  ("paper-m2","独立 M=2",purple,"s","-"),
                                  ("paper-m3","独立 M=3",blue,"o","-"),
                                  ("tuned_ddss","M=1 · 调参 2D + 2S",teal,"D","-")]:
    if key.startswith("paper"):
        records=read(archive/"evaluation"/key/"scores.json")["scores"]
        assert np.array_equal([r["I"]/1e9 for r in records],x)
        y=[r["validation_nll"] for r in records]
    else:
        y=[float(r[key]) for r in finite]
    ax.plot(x,y,c=col,marker=marker,lw=1.8,ms=4.8,ls=ls,label=caption)
axes_style(ax); ax.set_xscale("log"); ax.set_xticks(x,labels=[f"{v:g}" for v in x]); ax.minorticks_off()
ax.set(xlabel="推理预算 I（GFLOPs/token）",ylabel="validation NLL")
ax.set_title("有限推理预算",loc="left",pad=14,fontsize=14)
ax.legend(loc="upper center",bbox_to_anchor=(.50,-.19),ncol=2,frameon=False,fontsize=10.4)
tab=fig.add_axes([.55,.236,.40,.52])
tab.set(xlim=(0,1),ylim=(-.5,8.9));tab.axis("off")
tab.text(0,8.62,"最高已测有限预算与无限预算",size=14)
columns=[("训练方案",0),("I = 14.4",.62),("I = ∞",.85),("快照数",1)]
for s,xp in columns:
    tab.text(xp,7.75,s,ha="left" if xp==0 else "right",fontsize=10,color=gray)
rows=[]
for folder,title_,field in [("r12","M=1 · 调参 2D + 2S","tuned_ddss"),
                            ("original","M=1 · 原 2D + 2S","original_ddss"),
                            ("linear","M=1 · 同前缀线性","matched_linear")]:
    s=read(ddss/folder/"result_full.json")["unlimited"]
    rows.append((title_,float(finite[-1][field]),s["validation_nll"],s["k"]))
for key,title_ in [("paper-m3","独立 M=3"),("paper-m2","独立 M=2"),
                   ("shared-m2","共享 M=2 · 1.00×"),("shared-m2-105","共享 M=2 · 1.05×"),
                   ("shared-m3","共享 M=3 · 1.00×")]:
    s=read(DEST/"c3e18"/key/"result.json")
    rows.append((title_,s["finite"],s["validation_nll"],s["k"]))
rows.sort(key=lambda r:r[2])
for i,(s,a,b,k) in enumerate(rows):
    y=6.90-i
    color=teal if s.startswith("M=1 · 调参") else (blue if s=="独立 M=3" else "#233C4E")
    tab.axhline(y-.43,color="#E1E7EB",lw=.8)
    for (unused,xp),v in zip(columns,(s,f"{a:.6f}",f"{b:.6f}",k)):
        tab.text(xp,y,v,color=color,ha="left" if xp==0 else "right",va="center",fontsize=11)
fig.text(.075,.096,"I = ∞ 使用全部合格末端快照，权重用 calibration 拟合。表中快照数对应无限预算；旧 M=1 网格未保留无限预算结果。",color=gray,fontsize=10.6)
fig.text(.075,.055,"D 为 decay，S 为 stable。旧 M=1 曲线是各档预算的校准集首选；表中的线性 M=1 是同前缀重跑。",color=gray,fontsize=10.6)
store(fig,"full_C3e18_M1_M2_M3")
