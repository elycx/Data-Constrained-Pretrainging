"""Audit saved NLLs, export plot data, and generate reproducible scientific figures.
No model training or GPU use. Train loss is the last optimizer batch of each epoch.
"""
import csv
import json
import math
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import OUT, ROOT, configurations

DEST=OUT/'analysis'
DEST.mkdir(parents=True,exist_ok=True)
COLORS={'fixed':'#C76A28','transfer':'#176B9A'}
LABELS={'fixed':'Fixed reference HPs','transfer':'Transferred HPs'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
    'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#243447',
    'text.color':'#243447','axes.edgecolor':'#AAB6C2','grid.color':'#DDE3E9',
    'grid.alpha':0.7,'savefig.facecolor':'white','figure.facecolor':'white',
    'pdf.fonttype':42,'svg.fonttype':'none'})

def export_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def save(fig,name):
    fig.savefig(DEST/f'{name}.png',dpi=190,bbox_inches='tight')
    fig.savefig(DEST/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)

# Epoch loss is only printed once per epoch; do not invent validation before epoch 9.
training={}; current=None
for line in (ROOT/'slurm-20413.out').read_text().splitlines():
    match=re.match(r'=== U10M_d6_R16_elr([\d.]+)_wd[\d.]+_s(\d+) ===',line)
    if match:
        elr,seed=float(match[1]),int(match[2])
        arm=next(a for a,(e,w) in configurations().items() if e==elr)
        current=(arm,seed); training[current]=[]
    match=re.match(r'step (\d+)/320 \| epoch ([\d.]+) \| train loss ([\d.]+) \| ([\d.]+) min',line)
    if match and current:
        training[current].append(dict(step=int(match[1]),epoch=float(match[2]),
                                     train_loss=float(match[3]),elapsed_minutes=float(match[4])))
assert len(training)==4 and all(len(rows)==16 for rows in training.values())
export_csv(DEST/'training_curves.csv',[dict(arm=arm,seed=seed,**row)
    for (arm,seed),rows in training.items() for row in rows])

results=json.loads((OUT/'results.json').read_text())
audit=json.loads((DEST/'score_audit.json').read_text())
assert len(audit)==4
models={}; val_curves={}; snapshot_rows=[]; ensemble_rows=[]; checks=[]; summary=[]
for arm in configurations():
    with (OUT/arm/'runs.csv').open() as f: rows=sorted(csv.DictReader(f),key=lambda x:int(x['seed']))
    assert [int(r['seed']) for r in rows]==[0,1]
    maps=[]; infos=[]
    for row in rows:
        seed=int(row['seed']); folder=Path(row['path']); info=json.loads((folder/'args.json').read_text())
        assert len(info['snapshots'])==8 and info['total_steps']==320
        infos.append(info); models[(arm,seed)]=info
        for split in ('val','calib'):
            p=folder/f'{split}_nll.f16'; n=info[f'{split}_tokens']
            assert p.stat().st_size==8*n*2, f'File size mismatch: {p}'
            data=np.memmap(p,mode='r',dtype=np.float16,shape=(8,n))
            for i in range(8):
                total=0.; low=math.inf; high=-math.inf
                for start in range(0,n,524288):
                    block=data[i,start:start+524288].astype(np.float64)
                    assert np.isfinite(block).all() and (block>=0).all(),str(p)
                    total+=block.sum(); low=min(low,float(block.min())); high=max(high,float(block.max()))
                nll=total/n; expected=info['snapshots'][i][f'{split}_loss']
                assert abs(nll-expected)<2e-5,(p,i,nll,expected)
                checks.append(dict(arm=arm,seed=seed,split=split,snapshot=i+1,epoch=9+i,
                    tokens=n,mean_nll=nll,min_nll=low,max_nll=high,all_finite=True))
            if split=='val': maps.append(data)
        for s in info['snapshots']:
            snapshot_rows.append(dict(arm=arm,seed=seed,epoch=s['step']/20,**s))
    values=np.array([[s['val_loss'] for s in info['snapshots']] for info in infos])
    val_curves[arm]=values
    pairs=[]
    for i in range(8):
        n=infos[0]['val_tokens']; total=0.
        for start in range(0,n,524288):
            a=maps[0][i,start:start+524288].astype(np.float64)
            b=maps[1][i,start:start+524288].astype(np.float64)
            total+=(np.log(2)-np.logaddexp(-a,-b)).sum()
        pair=total/n; pairs.append(pair)
        ensemble_rows.append(dict(arm=arm,epoch=9+i,single_mean_nll=float(values[:,i].mean()),
                                  two_seed_equal_nll=pair,gain_nats=float(values[:,i].mean())-pair))
    assert abs(pairs[-1]-results[arm]['final_equal_ensemble_nll'])<1e-7
    best=[int(np.argmin([s['calib_loss'] for s in info['snapshots']])) for info in infos]
    selected_single_mean=float(np.mean([values[j,k] for j,k in enumerate(best)]))
    score1=next(x for x in audit if x['arm']==arm and x['members']==1)
    score2=next(x for x in audit if x['arm']==arm and x['members']==2)
    finalmean=results[arm]['final_single_mean_nll']
    summary.append(dict(arm=arm,final_seed0_nll=float(values[0,-1]),final_seed1_nll=float(values[1,-1]),
        final_single_mean_nll=finalmean,final_single_seed_range=float(np.ptp(values[:,-1])),
        final_single_geometric_mean_ppl=math.exp(finalmean),calib_best_single_mean_nll=selected_single_mean,
        calib_best_single_epochs=','.join(str(9+i) for i in best),
        final_two_seed_equal_nll=pairs[-1],final_two_seed_equal_ppl=math.exp(pairs[-1]),
        final_ensemble_gain_nats=finalmean-pairs[-1],
        final_ensemble_ppl_reduction_pct=100*(1-math.exp(pairs[-1]-finalmean)),
        snapshot_seed0_nll=score1['audit_val_nll'],snapshot_two_seed_nll=score2['audit_val_nll'],
        snapshot_two_seed_ppl=math.exp(score2['audit_val_nll']),
        epoch9_val_mean=float(values[:,0].mean()),epoch16_val_mean=float(values[:,-1].mean()),
        saved_window_val_change=float(values[:,-1].mean()-values[:,0].mean()),
        training_plus_eval_minutes=sum(i['train_minutes'] for i in infos)))
    results[arm]['epoch_equal_ensemble_nll']=pairs
export_csv(DEST/'snapshot_curves.csv',snapshot_rows)
export_csv(DEST/'ensemble_curves.csv',ensemble_rows)
export_csv(DEST/'nll_integrity.csv',checks)
export_csv(DEST/'summary.csv',summary)
byarm={r['arm']:r for r in summary}
metrics=dict(training_runs=4,saved_snapshots=32,nll_files=8,checked_snapshot_splits=len(checks),
    validation_targets_per_snapshot=9998336,calibration_targets_per_snapshot=2097152,
    nominal_train_tokens=10000000,actual_train_targets_per_epoch=9830400,
    processed_train_targets=4*16*9830400,
    per_arm=byarm,score_audit=audit,
    transfer_gain_final_single_nats=byarm['fixed']['final_single_mean_nll']-byarm['transfer']['final_single_mean_nll'],
    transfer_gain_calib_best_single_nats=byarm['fixed']['calib_best_single_mean_nll']-byarm['transfer']['calib_best_single_mean_nll'],
    transfer_gain_selected_snapshot_two_seed_nats=byarm['fixed']['snapshot_two_seed_nll']-byarm['transfer']['snapshot_two_seed_nll'],
    selected_snapshot_two_seed_ppl_reduction_pct=100*(1-math.exp(byarm['transfer']['snapshot_two_seed_nll']-byarm['fixed']['snapshot_two_seed_nll'])))
(DEST/'analysis.json').write_text(json.dumps(metrics,indent=2)+'\n')

def train_panel(ax):
    epochs=np.arange(1,17)
    for arm in configurations():
        a=np.array([[r['train_loss'] for r in training[(arm,s)]] for s in (0,1)])
        ax.plot(epochs,a.mean(0),color=COLORS[arm],lw=2.3,label=LABELS[arm])
        ax.fill_between(epochs,a.min(0),a.max(0),color=COLORS[arm],alpha=.18)
    ax.axvline(8,color='#98A7B5',lw=1,ls=':')
    ax.set(title='A  Training loss keeps falling',xlabel='Epoch',ylabel='Train batch NLL (nats)',xlim=(1,16))
    ax.set_xticks([1,4,8,12,16]);ax.grid(axis='y');ax.legend(frameon=False,fontsize=10)

def val_panel(ax):
    epochs=np.arange(9,17)
    for arm,a in val_curves.items():
        ax.plot(epochs,a.mean(0),color=COLORS[arm],lw=2.3,marker='o',ms=4,label=LABELS[arm])
        ax.fill_between(epochs,a.min(0),a.max(0),color=COLORS[arm],alpha=.18)
        ax.annotate(f'{a[:,-1].mean():.3f}',(16,a[:,-1].mean()),xytext=(-4,8),textcoords='offset points',ha='right',color=COLORS[arm],weight='bold')
    ax.set(title='B  Fixed HPs overfit; transferred HPs improve',xlabel='Epoch (saved snapshots only)',ylabel='Validation NLL (nats)',xlim=(8.8,16.3),ylim=(4.65,6.85))
    ax.set_xticks(range(9,17));ax.grid(axis='y')

def ensemble_panel(ax):
    epochs=np.arange(9,17)
    for arm in configurations():
        a=val_curves[arm].mean(0); b=results[arm]['epoch_equal_ensemble_nll']
        ax.plot(epochs,a,color=COLORS[arm],lw=1.5,ls='--',label=f'{LABELS[arm]}: single mean')
        ax.plot(epochs,b,color=COLORS[arm],lw=2.3,label=f'{LABELS[arm]}: 2 seeds')
    ax.set(title='C  Probability averaging improves both recipes',xlabel='Epoch',ylabel='Validation NLL (nats)',xlim=(8.8,16.2))
    ax.set_xticks(range(9,17));ax.grid(axis='y');ax.legend(frameon=False,fontsize=8.6)

def comparison_panel(ax):
    fields=['final_single_mean_nll','final_two_seed_equal_nll','snapshot_seed0_nll','snapshot_two_seed_nll']
    labels=['Final single\nmean (2 seeds)','Final 2-seed\nequal ensemble','Selected snapshots\n(seed 0)','Selected snapshots\n(2 seeds)']
    x=np.arange(4)
    for offset,arm in [(-.19,'fixed'),(.19,'transfer')]:
        y=[byarm[arm][k] for k in fields]
        bars=ax.bar(x+offset,y,.35,color=COLORS[arm],label=LABELS[arm])
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    ax.set(title='D  Separate final models from snapshot selection',ylabel='Validation NLL (nats)',ylim=(0,7.3))
    ax.set_xticks(x,labels,fontsize=8.5);ax.grid(axis='y');ax.set_axisbelow(True)

fig,axs=plt.subplots(2,2,figsize=(14,10))
train_panel(axs[0,0]);val_panel(axs[0,1]);ensemble_panel(axs[1,0]);comparison_panel(axs[1,1])
fig.suptitle('10M-token pilot: hyperparameter transfer reduces overfitting',fontsize=18,weight='bold',y=.98)
fig.text(.5,.932,'4 runs  |  N = 29.93M (107.20M total)  |  16 epochs  |  1 H100, 17m 44s  |  Lower NLL is better',ha='center',fontsize=11,color='#526779')
fig.text(.055,.018,'Shading = range of 2 seeds, not confidence intervals. Validation saved only at epochs 9–16.\nSnapshot choices/weights use calibration, not validation. Single vs 2-seed comparisons use different training compute.',fontsize=9,color='#526779')
fig.subplots_adjust(top=.865,bottom=.12,hspace=.34,wspace=.23)
save(fig,'overview')
fig,axs=plt.subplots(1,2,figsize=(13,4.8));train_panel(axs[0]);val_panel(axs[1]);fig.tight_layout();save(fig,'learning_curves')
fig,ax=plt.subplots(figsize=(10,5));comparison_panel(ax);fig.tight_layout();save(fig,'ensemble_comparison')
fig,ax=plt.subplots(figsize=(10,5));ensemble_panel(ax);fig.tight_layout();save(fig,'ensemble_trajectory')
print(json.dumps(metrics,indent=2))
