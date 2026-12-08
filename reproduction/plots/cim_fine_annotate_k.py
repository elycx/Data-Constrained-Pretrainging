"""Render existing audited results; no training or weight fitting."""
import csv
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/outputs/u20_cim_fine/report'
rows=list(csv.DictReader((OUT/'comparison.csv').open()))
def point(c,i,m,n,method):
    return next(r for r in rows if r['pool']=='matched' and r['method']==method and
                (int(r['C']),int(r['I']),int(r['M']),int(r['N']))==(c,i,m,n))
ns=[16023552,22241280,29933568,39395328,50921472]
fig,axes=plt.subplots(3,3,figsize=(17,12))
labels=[];panels=[]
for ci,c in enumerate([5*10**16,10**17,2*10**17]):
    for ii,i in enumerate([600000000,1200000000,2400000000]):
        ax=axes[ci,ii];pairs=[]
        for m,color in zip([1,2,4],['tab:blue','tab:orange','tab:green']):
            for method,style in [('weighted_greedy','-'),('paper_converged','--')]:
                rr=[point(c,i,m,n,method) for n in ns]
                ax.plot([n/1e6 for n in ns],[float(r['validation_nll']) for r in rr],style+'o',ms=3.5,color=color)
            for n in ns:
                g=point(c,i,m,n,'weighted_greedy');p=point(c,i,m,n,'paper_converged')
                pairs.append((n/1e6,(float(g['validation_nll'])+float(p['validation_nll']))/2,m,color,f"{g['k']}/{p['k']}"))
                labels.append(dict(C=c,I=i,M=m,N=n,k_greedy=int(g['k']),k_paper=int(p['k'])))
        ax.set_title(f'C={c:.0e}, I={i/1e9:g}G');ax.set_xscale('log')
        ax.set_xticks([n/1e6 for n in ns],['16','22','30','39','51']);ax.minorticks_off()
        ax.grid(alpha=.2);ax.margins(x=.09,y=.17)
        if ii==0:ax.set_ylabel('Validation NLL')
        if ci==2:ax.set_xlabel('Per-model N (millions; paper convention)')
        panels.append((ax,pairs))
handles=[Line2D([],[],color=color,label=f'M={m}') for m,color in zip([1,2,4],['tab:blue','tab:orange','tab:green'])]
handles += [Line2D([],[],color='black',linestyle='-',label='Weighted greedy'),Line2D([],[],color='black',linestyle='--',label='Paper selection + converged fit')]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.955),ncol=5,fontsize=10)
fig.suptitle('U=20M, matched candidate pools | labels: k_greedy / k_paper (actual snapshots used)',fontsize=15,y=.99)
fig.tight_layout(rect=(0,.035,1,.925));fig.canvas.draw()
for ax,pairs in panels:
    for n in [v/1e6 for v in ns]:
        occupied=[]
        for x,y,m,color,label in sorted([p for p in pairs if p[0]==n],key=lambda p:p[1]):
            pixel=ax.transData.transform((x,y))[1]
            offsets=[9,-13,23,-27,37,-41,51]
            offset=next((v for v in offsets if all(abs(pixel+v*fig.dpi/72-q)>13*fig.dpi/72 for q in occupied)),65)
            occupied.append(pixel+offset*fig.dpi/72)
            ax.annotate(label,(x,y),xytext=(0,offset),textcoords='offset points',ha='center',va='center',fontsize=8,color=color,
                        bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=.5),
                        arrowprops=dict(arrowstyle='-',color=color,lw=.45,alpha=.5),annotation_clip=False)
fig.text(.5,.012,'Each colored label gives both methods at that N and M: solid / dashed. k counts positive-weight snapshots, not the budget limit.',ha='center',fontsize=10)
for suffix in ['png','pdf']:
    original=OUT/f'selection_comparison.{suffix}';backup=OUT/f'selection_comparison_unannotated.{suffix}'
    if original.exists() and not backup.exists():shutil.copy2(original,backup)
    target=OUT/f'selection_comparison_k.{suffix}';fig.savefig(target,dpi=200);shutil.copy2(target,original)
with (OUT/'selection_comparison_k.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(labels[0]));w.writeheader();w.writerows(labels)
print('Annotated',len(labels),'paired points:',OUT/'selection_comparison_k.png')
