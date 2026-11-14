"""Audit and plot forward-greedy snapshot ensembles for the 128-epoch budget."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from u10_n50_b128 import BASE, CASES, config, N, U, STEPS_PER_EPOCH
from u10_n50_b128_selection import DEST
from snapshot_selection import FIT, SIZES, atomic_json

rows=[]; weight_rows=[]; audits=[]
for case in CASES:
    c=config(case); folder=DEST/case
    report=json.loads((folder/'results.json').read_text()); manifest=json.loads((folder/'manifest.json').read_text())
    assert report['fit_config']==FIT
    assert {s['k'] for s in report['selections']}==set(SIZES)
    for inp in manifest['inputs']:
        info=json.loads(Path(inp['args_path']).read_text())
        assert info['U']==10 and info['d']==8 and info['N']==N
        assert info['R']==c['epochs'] and info['elr']==c['eLR'] and info['wd']==c['WD']
        assert info['steps_per_epoch']==STEPS_PER_EPOCH and info['total_steps']==c['epochs']*STEPS_PER_EPOCH
        assert info['device_batch_size']==40 and info['grad_accum_steps']==6
        assert [s['step'] for s in info['snapshots']]==list(range((c['epochs']//2+1)*STEPS_PER_EPOCH,(c['epochs']+1)*STEPS_PER_EPOCH,STEPS_PER_EPOCH))
    previous=set()
    for s in sorted(report['selections'],key=lambda r:r['k']):
        k=s['k']; ids=s['subset_indices']; weights=s['weights']
        assert s['method']=='greedy' and len(ids)==len(set(ids))==len(weights)==k
        assert previous<=set(ids);previous=set(ids)
        assert abs(sum(weights)-1)<1e-12 and all(w>=0 for w in weights)
        assert s['snapshot_ids']==[manifest['candidates'][i]['id'] for i in ids]
        arrays=[]
        for index in ids:
            alias=manifest['candidates'][index]['aliases'][0]; run=Path(alias['path'])
            info=json.loads((run/'args.json').read_text())
            array=np.memmap(run/'calib_nll.f16',dtype=np.float16,mode='r',shape=(len(info['snapshots']),info['calib_tokens']))
            arrays.append(array[alias['snapshot_index']])
        count=len(arrays[0]);total=0.
        for start in range(0,count,262144):
            mixture=np.full(min(262144,count-start),-np.inf,dtype=np.float64)
            for array,w in zip(arrays,weights):
                if w>0:mixture=np.logaddexp(mixture,np.log(w)-array[start:start+262144].astype(np.float64))
            total-=float(mixture.sum())
        difference=total/count-s['calibration_nll']; assert abs(difference)<1e-9
        audits.append(dict(case=case,k=k,difference=difference))
        rows.append(dict(case=case,U=U,N=N,total_model_epochs=128,prefix=c['shared_epochs'],member_epochs=c['epochs'],
                         candidate_count=report['candidate_count'],method='greedy',k=k,
                         calibration_nll=s['calibration_nll'],validation_nll=s['validation_nll'],
                         snapshot_ids=json.dumps(s['snapshot_ids']),weights=json.dumps(weights)))
        for identity,w in zip(s['snapshot_ids'],weights):
            weight_rows.append(dict(case=case,prefix=c['shared_epochs'],k=k,snapshot_id=identity,weight=w))
for name,data in [('comparison',rows),('selected_snapshot_weights',weight_rows),('calibration_audit',audits)]:
    atomic_json(DEST/f'{name}.json',data)
    with (DEST/f'{name}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
fig,ax=plt.subplots(figsize=(8.5,5.5))
for k,color,marker in [(2,'tab:blue','o'),(3,'tab:orange','s'),(4,'tab:green','^')]:
    data=sorted((r for r in rows if r['k']==k),key=lambda r:r['prefix'])
    ax.plot([r['prefix'] for r in data],[r['validation_nll'] for r in data],color=color,marker=marker,label=f'Forward greedy: k={k}')
ax.set(xlabel='Shared prefix (epochs; 128 = single trajectory)',ylabel='Validation NLL (nats; lower is better)',
       title='U=10M, N=50.9M, total budget=128 model-epochs')
ax.set_xticks([80,96,112,128]);ax.grid(alpha=.2);ax.legend(fontsize=10)
top=ax.secondary_xaxis('top',functions=(lambda p:64+p/2,lambda r:2*r-128))
top.set_xticks([104,112,120,128]);top.set_xlabel('Member recipe length (epochs)')
fig.text(.5,.015,'Shared snapshots deduplicated. Every candidate set is refitted on calibration; validation is used only for reporting.',ha='center',fontsize=8.5)
fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(DEST/'forward_greedy.png',dpi=180);fig.savefig(DEST/'forward_greedy.pdf')
lines=['# U10M/N50M/128 model-epochs: forward greedy','',
       '| Shared prefix | Member epochs | Unique candidates | k=2 | k=3 | k=4 |',
       '|---:|---:|---:|---:|---:|---:|']
for case in CASES:
    data=[r for r in rows if r['case']==case];c=config(case)
    values={r['k']:r['validation_nll'] for r in data}
    lines.append(f"| {c['shared_epochs']} | {c['epochs']} | {data[0]['candidate_count']} | "+' | '.join(f'{values[k]:.6f}' for k in SIZES)+' |')
(DEST/'results.md').write_text('\n'.join(lines)+'\n')
print(f'All {len(rows)} selected ensembles, nesting and full training metadata audited.')
print('\n'.join(lines))
