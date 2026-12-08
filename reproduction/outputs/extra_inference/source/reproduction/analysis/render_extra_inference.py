import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def render(rows, OUT):
    colors={1:'#2878b5',2:'#e77b20',4:'#369446'}
    for pool in ['matched','native']:
     fig,axes=plt.subplots(5,5,figsize=(21,18),squeeze=False,sharey="row")
     for ri,C in enumerate(sorted(set(r['C'] for r in rows))):
      budgets=sorted(set(r['I'] for r in rows if r['C']==C))
      for ci,I in enumerate(budgets):
       ax=axes[ri,ci]
       for M,col in colors.items():
        for method,style in [('weighted_greedy','-'),('paper_converged','--')]:
         rs=sorted([r for r in rows if r['C']==C and r['I']==I and r['M']==M and r['pool']==pool and r['method']==method],key=lambda r:r['N'])
         if not rs:continue
         ax.plot([r['N']/1e6 for r in rs],[r['validation_nll'] for r in rs],style,marker='o',color=col,label=f'M{M} {method}')
         for r in rs:ax.annotate(str(r['k']),(r['N']/1e6,r['validation_nll']),xytext=(0,5 if style=='-' else -10),textcoords='offset points',fontsize=6,color=col)
       ax.set_title(f'C={C:.0e}, I={I/1e9:g}G',fontsize=10);ax.set_xlabel('N (million)');ax.set_ylabel('Validation NLL');ax.grid(alpha=.2)
     handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.975),ncol=6,fontsize=9)
     fig.suptitle(f'{pool}: actual k annotated; calibration-selected weights',y=.995)
     fig.tight_layout(rect=(0,0,1,.945));fig.savefig(OUT/f'selection_comparison_{pool}.png',dpi=150);fig.savefig(OUT/f'selection_comparison_{pool}.pdf');plt.close(fig)

if __name__=="__main__":
 OUT=Path(__file__).resolve().parents[2]/"reproduction/outputs/extra_inference"
 rows=list(csv.DictReader((OUT/"comparison.csv").open()))
 for r in rows:
  for k in ["C","I","M","N","k"]:r[k]=int(r[k])
  r["validation_nll"]=float(r["validation_nll"])
 render(rows,OUT)
