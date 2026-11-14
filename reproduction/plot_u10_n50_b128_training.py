"""Overlay actual training and held-out trajectories for the four latest recipes."""
import csv
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from run import ROOT
from u10_n50_b128 import BASE, CASES, config, STEPS_PER_EPOCH

HEADER=re.compile(r'^=== (.+)_s(\d+) ===[ \t]*$',re.M)
STEP=re.compile(r'^step (\d+)/(\d+) \| epoch ([\d.]+) \| train loss ([\d.]+) \|',re.M)
rows=[]; curves=[]; summary=[]
for case in CASES:
    c=config(case); folder=BASE/case
    job=json.loads((folder/'slurm_job.json').read_text())['job_id']
    text=(ROOT/f'slurm-{job}.out').read_text()
    headers=list(HEADER.finditer(text))
    stages=[('single',0)] if c['members']==1 else [('prefix',0),('branch',0),('branch',1)]
    assert len(headers)==len(stages)
    case_rows=[]
    for i,(stage,seed) in enumerate(stages):
        assert int(headers[i].group(2))==seed
        section=text[headers[i].end():headers[i+1].start() if i+1<len(headers) else len(text)]
        records=STEP.findall(section); train={}
        for step,total,epoch,loss in records:
            assert int(total)==c['epochs']*STEPS_PER_EPOCH
            e=int(step)//STEPS_PER_EPOCH
            assert float(epoch)==e and int(step)%STEPS_PER_EPOCH==0 and e not in train
            train[e]=float(loss)
        first=c['shared_epochs']+1 if stage=='branch' else 1
        last=c['shared_epochs'] if stage=='prefix' else c['epochs']
        assert sorted(train)==list(range(first,last+1)),(case,stage,seed)
        records=list(csv.DictReader((folder/stage/'runs.csv').open()))
        record=next(r for r in records if int(r['seed'])==seed)
        info=json.loads((Path(record['path'])/'args.json').read_text())
        assert info['stage']==stage
        snaps={s['step']//STEPS_PER_EPOCH:s for s in info['snapshots']}
        curve=[]
        for e in sorted(train):
            row=dict(case=case,recipe_epochs=c['epochs'],shared_prefix=c['shared_epochs'],
                     stage=stage,seed=seed,epoch=e,train_last_batch_nll=train[e],
                     validation_nll=snaps[e]['val_loss'] if e in snaps else None,
                     calibration_nll=snaps[e]['calib_loss'] if e in snaps else None)
            case_rows.append(row);curve.append(row)
        curves.append(dict(case=case,stage=stage,seed=seed,rows=curve))
    assert len(case_rows)==128
    heldout=[r for r in case_rows if r['calibration_nll'] is not None]
    expected=c['snapshots_per_member']*c['members']-c['shared_snapshots']
    assert len(heldout)==expected
    best=min(heldout,key=lambda r:r['calibration_nll'])
    summary.append(dict(case=case,recipe_epochs=c['epochs'],shared_prefix=c['shared_epochs'],
                        heldout_start_epoch=c['epochs']//2+1,heldout_points=len(heldout),
                        best_measured_calibration=dict(epoch=best['epoch'],stage=best['stage'],seed=best['seed'],
                            calibration_nll=best['calibration_nll'],validation_nll=best['validation_nll'])))
    rows.extend(case_rows)
with (BASE/'training_curves.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(BASE/'training_curves_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,axes=plt.subplots(2,2,figsize=(12,8.8))
colors=dict(zip(CASES,['tab:blue','tab:orange','tab:green','tab:red']))
metrics=[('train_last_batch_nll','Training NLL: entire run'),
         ('train_last_batch_nll','Training NLL: later epochs (zoom)'),
         ('validation_nll','Validation NLL: measured snapshots'),
         ('calibration_nll','Calibration NLL: measured snapshots')]
for ax,(metric,title) in zip(axes.flat,metrics):
    for curve in curves:
        data=[r for r in curve['rows'] if r[metric] is not None]
        if not data:continue
        # Join each branch to the common checkpoint without duplicating the shared trajectory.
        if curve['stage']=='branch':
            common=next(s for s in curves if s['case']==curve['case'] and s['stage']=='prefix')
            endpoint=common['rows'][-1]
            if endpoint[metric] is not None:data=[endpoint]+data
        dashed=curve['stage']=='branch' and curve['seed']==1
        ax.plot([r['epoch'] for r in data],[r[metric] for r in data],
                color=colors[curve['case']],ls='--' if dashed else '-',
                lw=1.3 if dashed else 1.6,alpha=.85 if dashed else 1.)
    for case in CASES[:-1]:
        c=config(case);p=c['shared_epochs']
        common=next(s for s in curves if s['case']==case and s['stage']=='prefix')
        endpoint=common['rows'][-1]
        if endpoint[metric] is not None:
            ax.plot(p,endpoint[metric],marker='o',color=colors[case],markersize=4)
        ax.axvline(p,color=colors[case],ls=':',lw=.8,alpha=.25)
    ax.set(title=title,xlabel='Epoch',ylabel='NLL (nats)')
    ax.grid(alpha=.2)
axes[0,0].set_xlim(1,128)
late=[r['train_last_batch_nll'] for r in rows if r['epoch']>=45]
axes[0,1].set_xlim(45,128);axes[0,1].set_ylim(min(late)-.06,max(late)+.06)
for ax in axes[1,:]:ax.set_xlim(52,128)
handles=[Line2D([],[],color=colors[case],lw=2,label=f"R={config(case)['epochs']}, "+('single trajectory' if case=='k128' else f"shared {config(case)['shared_epochs']}")) for case in CASES]
handles += [Line2D([],[],color='black',lw=1.5,label='Solid: shared prefix / branch seed 0'),
            Line2D([],[],color='black',lw=1.5,ls='--',label='Dashed: branch seed 1')]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.035),ncol=3,fontsize=9)
fig.suptitle('U=10M, N=50.9M: training trajectories for R=104,112,120,128',fontsize=14,y=.985)
fig.text(.5,.012,'Training values are the last optimizer batch per epoch, not full training-set means. Held-out NLL exists only in each recipe\'s second half.',ha='center',fontsize=8.5)
fig.tight_layout(rect=(0,.12,1,.95))
fig.savefig(BASE/'training_curves.png',dpi=180);fig.savefig(BASE/'training_curves.pdf')
print(json.dumps(summary,indent=2))
print(f'Checked {len(rows)} trained model-epochs; shared trajectories counted once.')
