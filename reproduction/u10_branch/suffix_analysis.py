"""Audit the completed 1–3 cycle sweep, report matched budgets, and plot the scores."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'outputs/u10_branch/suffix'
D = ROOT / 'full'


def read(path):
    return json.loads(path.read_text())


def paired(v):
    starts=np.arange(0,len(v),32)
    counts=np.diff(np.r_[starts,len(v)])
    totals=np.add.reduceat(v,starts)
    rng=np.random.default_rng(20261216)
    n=len(counts)
    vals=[]
    for _ in range(20):
        samples=rng.multinomial(n,np.full(n,1/n),size=500)
        vals.extend((samples@totals)/(samples@counts))
    return np.quantile(vals,[.025,.975]).tolist()


def main():
    sums=read(D/'summary.json')
    pick=read(D/'selection.json')
    w=np.load(D/'weights.npy',allow_pickle=False)
    pairs=[tuple(map(int,s[1:].split('-C'))) for s in pick['ids']]
    rows=list(csv.DictReader((D/'scores.csv').open()))
    assert len(rows)==585 and w.shape==(585,710)
    assert len(set(pairs))==710
    assert np.isfinite(w).all() and (w>=0).all() and np.max(abs(w.sum(1)-1))<1e-9
    assert len([1 for _,c in pairs if c])==531
    scores={}
    for j,r in enumerate(rows):
        n,k=int(r['length']),int(r['k'])
        pool=r['pool']
        first,last=int(r['first']),int(r['last'])
        assert last+k*n==180 and first==last-k+1
        assert int(r['flops'])==999999240363048960 and float(r['gap'])<=1e-7
        start={'decay':last+1,'joint64':64,'joint':1}[pool]
        allowed=[(start<=i<=last if c==0 else first<=i<=last and c<=n) for i,c in pairs]
        assert sum(allowed)==int(r['candidates']) and not np.any(w[j,~np.asarray(allowed)])
        if pool=='joint':
            assert sum(allowed)==180
        scores[n,k,pool]=r
    for n in (1,2,3):
        for p in ('decay','joint64','joint'):
            key=f'L{n}_{p}'
            winner=min(range(1,180//(n+1)+1), key=lambda k:float(scores[n,k,p]['calibration_nll']))
            assert winner==sums['selected'][key]['k']
    assert read(ROOT/'extension/decision.json')['extend'] is False
    seq=read(D/'sequences.json')['best']
    diff=np.array(seq['L3_joint'])-np.array(seq['L2_joint'])
    print('L3 minus L2',float(diff.mean()),paired(diff))
    matched=[]
    for total in range(6,91,6):
        values=[float(scores[n,total//n,'joint']['validation_nll']) for n in (1,2,3)]
        matched.append([total,180-total,*values,values[1]-values[0],values[2]-values[0]])
    with (D/'matched_cycles.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['decay_epochs','last_stable_anchor','L1_val','L2_val','L3_val','L2_minus_L1','L3_minus_L1'])
        out.writerows(matched)
    with (D/'best_weights.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['anchor','cycle_0_is_stable','L1_joint','L2_joint','L3_joint'])
        ww=w[[pick['best'][f'L{n}_joint'] for n in (1,2,3)]]
        for i,pair in enumerate(pairs):
            if max(ww[:,i])>1e-10:
                out.writerow([*pair,*ww[:,i]])
    print('Matched',sum(r[-1]>0 and r[-2]>0 for r in matched),'out of',len(matched))
    print('L1 stable weight within branch suffix',sum(ww[0,j] for j,(a,c) in enumerate(pairs) if c==0 and a>=125))
    print('Checked all 585 rows and 710 weight columns')
    plot(scores,sums)


def plot(scores,sums):
    ink='#182e41'
    muted='#475c6e'
    colors=['#006c72','#c0541b','#6555ad']
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.bottom':False,'axes.spines.left':False,
                         'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,
                         'text.color':ink,'font.size':10,'font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(1,2,figsize=(12.2,5.35))
    fig.subplots_adjust(left=.075,right=.979,top=.74,bottom=.215,wspace=.24)
    fig.text(.03,.92,'One cycle per branch wins at fixed training compute',fontsize=18,weight='bold')
    fig.text(.03,.85,'U = 10M    /    N = 81.35M    /    C = 1e18 FLOPs    /    All available stable and decay snapshots',fontsize=11,color=muted)
    for idx,ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.8,color='#dce6e9')
        ax.tick_params(length=0,pad=6)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        ax.set_title(['Full sweep by branch count','Equal decay budget near the optima'][idx],loc='left',pad=13,weight='bold',fontsize=12)
        ax.set_ylabel('Validation NLL   (lower is better)')
        for n,color in enumerate(colors,1):
            chosen=sums['selected'][f'L{n}_joint']
            ks=np.arange(1,180//(n+1)+1)
            vals=[float(scores[n,k,'joint']['validation_nll']) for k in ks]
            x=ks if idx==0 else ks*n
            ax.plot(x,vals,color=color,lw=1.9,label=f'{n} cycle'+('s' if n>1 else ''))
            k=chosen['k']
            ax.scatter(x[k-1],vals[k-1],s=65,color=color,edgecolor='white',lw=1.3,zorder=5)
            if idx==1:
                offset={1:(0,-18),2:(48,24),3:(-21,24)}[n]
                ax.annotate(f'K = {k}',xy=(x[k-1],vals[k-1]),xytext=offset,textcoords='offset points',ha='center',weight='bold',color=color,arrowprops=dict(arrowstyle='-',color=color,lw=.9))
        if idx==0:
            ax.set(xlim=(0,91),xticks=np.arange(0,91,15),xlabel='Branches, K')
            ax.legend(frameon=False,loc='upper left')
        else:
            ax.set(xlim=(9,51),ylim=(4.33045,4.3389),xticks=np.arange(12,51,6),xlabel='Total decay epochs, K × cycles per branch')
    fig.text(.03,.052,'Dots mark the K selected on calibration data. The right panel shows a narrower NLL range. Each point has 180 candidate snapshots.',color=muted,fontsize=9.5)
    fig.savefig(D/'suffix_sweep.png',dpi=175)
    fig.savefig(D/'suffix_sweep.pdf')
    fig.savefig(D/'preview.png',dpi=90)
    plt.close(fig)


if __name__=='__main__':
    main()
