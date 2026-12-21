import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

from cycle_budget_d9_proxy_ablation import EXPERIMENT, OUT, PROXY, atomic_json, read_json, write_csv

SERIES=(('m1','M=1 · 164','#315d87'),('m2','M=2 independent · 51+51','#7a5592'),
        ('full_proxy','Full proxy · 113+51','#26705a'),('long_only','Long only · 113','#b66234'),
        ('two_short','Two short · 51+51','#397f9e'))


def report(mode):
    if mode=='original':
        root=OUT
        paths={key:EXPERIMENT/'weighted_greedy'/key/'scores.json' for key in ('m1','m2')}
        paths.update(full_proxy=PROXY/'scores.json',long_only=root/'long_only/scores.json',
                     two_short=root/'two_short/scores.json')
        selection='Exhaustive forward greedy'
    else:
        root=OUT/'directional_check'
        paths={key:root/key/'scores.json' for key,_,_ in SERIES}
        selection='Directional forward greedy'
    scores=[read_json(paths[key])['scores'] for key,_,_ in SERIES]
    rows=[]
    for group in zip(*scores,strict=True):
        budgets={r.get('inference_budget',r.get('I')) for r in group}
        I,=budgets
        assert len({r['k'] for r in group})==1
        row=dict(I_gflops_per_token=I/1e9,k=group[0]['k'])
        for (key,_,_),r in zip(SERIES,group,strict=True):
            row.update({f'{key}_{field}':r[field] for field in ('validation_nll','calibration_nll','train_flops','candidates')})
            row[f'{key}_delta_vs_full_proxy']=r['validation_nll']-group[2]['validation_nll']
        rows.append(row)
    assert len(rows)==5 and [x['k'] for x in rows]==[1,3,7,15,30]
    write_csv(root/'five_way_comparison.csv',rows)
    atomic_json(root/'five_way_comparison.json',dict(method=selection,rows=rows))
    x=[r['I_gflops_per_token'] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.6),layout='constrained')
    for key,label,color in SERIES:
        y=[r[f'{key}_validation_nll'] for r in rows]
        axes[0].plot(x,y,color=color,label=label,marker='o',lw=1.5)
        axes[1].plot(x,[r[f'{key}_delta_vs_full_proxy'] for r in rows],color=color,marker='o',lw=1.5)
    for axis in axes:
        axis.set_xscale('log',base=2)
        axis.set_xticks(x,labels=[f'{v:g}' for v in x])
        axis.set_xlabel('Inference budget (GFLOPs/token)')
        axis.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Validation NLL')
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].set_ylabel('Validation NLL difference vs. full proxy')
    fig.suptitle(f'D9 · Five trajectory configurations · {selection}')
    fig.savefig(root/'five_way_comparison.png',dpi=165)
    plt.close(fig)
    for r in rows:
        print(r['I_gflops_per_token'],r['k'],*[f"{r[f'{key}_validation_nll']:.8f}" for key,_,_ in SERIES],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('original','directional'))
    report(parser.parse_args().mode)
