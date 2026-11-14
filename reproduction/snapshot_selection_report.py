"""Audit and compare fixed-size, refitted snapshot selection methods."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from snapshot_selection import DEST, cases, SIZES, FIT, atomic_json

METHODS=[('greedy','Forward greedy','tab:blue','o'),
         ('full_topk','Full-fit top-k + refit','tab:orange','s'),
         ('iterative_prune','Refit and prune','tab:green','^')]
rows=[]; weight_rows=[]; references=[]; audits=[]
for case,config in cases().items():
    folder=DEST/case
    report=json.loads((folder/'results.json').read_text())
    manifest=json.loads((folder/'manifest.json').read_text())
    assert report['fit_config']==FIT
    assert {(r['method'],r['k']) for r in report['selections']}=={(m,k) for m,_,_,_ in METHODS for k in SIZES}
    references.append(dict(case=case,budget=config['budget'],prefix=config['prefix'],
                           full_pool_validation_nll=report['full_fit']['validation_nll']))
    for result in report['selections']:
        indices=result['subset_indices']; weights=result['weights']; k=result['k']
        assert len(indices)==len(set(indices))==len(weights)==k
        assert all(w>=0 for w in weights) and abs(sum(weights)-1)<1e-12
        expected_ids=[manifest['candidates'][i]['id'] for i in indices]
        assert expected_ids==result['snapshot_ids']
        # Independent log-space CPU check using raw calibration NLL, not GPU-shifted probabilities.
        arrays=[]
        for index in indices:
            alias=manifest['candidates'][index]['aliases'][0]; run=Path(alias['path'])
            info=json.loads((run/'args.json').read_text())
            array=np.memmap(run/'calib_nll.f16',dtype=np.float16,mode='r',
                            shape=(len(info['snapshots']),info['calib_tokens']))
            arrays.append(array[alias['snapshot_index']])
        n=len(arrays[0]); total=0.
        for start in range(0,n,262144):
            mixture=np.full(min(262144,n-start),-np.inf,dtype=np.float64)
            for array,w in zip(arrays,weights):
                if w>0: mixture=np.logaddexp(mixture,np.log(w)-array[start:start+262144].astype(np.float64))
            total-=float(mixture.sum())
        audit_nll=total/n
        assert abs(audit_nll-result['calibration_nll'])<1e-9,(case,result,audit_nll)
        audits.append(dict(case=case,method=result['method'],k=k,independent_calibration_nll=audit_nll,
                           difference=audit_nll-result['calibration_nll']))
        row=dict(case=case,budget=config['budget'],prefix=config['prefix'],member_epochs=(config['budget']+config['prefix'])//2,
                 candidate_count=report['candidate_count'],method=result['method'],k=k,
                 calibration_nll=result['calibration_nll'],validation_nll=result['validation_nll'],
                 snapshot_ids=json.dumps(result['snapshot_ids']),weights=json.dumps(weights))
        rows.append(row)
        for identity,w in zip(result['snapshot_ids'],weights):
            weight_rows.append(dict(case=case,budget=config['budget'],prefix=config['prefix'],method=result['method'],
                                    k=k,snapshot_id=identity,weight=w))
for name,values in [('comparison',rows),('selected_snapshot_weights',weight_rows),('calibration_audit',audits)]:
    atomic_json(DEST/f'{name}.json',values)
    with (DEST/f'{name}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
fig,axes=plt.subplots(3,2,figsize=(13,11),sharex='col',sharey='col')
for column,budget in enumerate((32,64)):
    prefix_values=sorted({row['prefix'] for row in rows if row['budget']==budget})
    refs=sorted((r for r in references if r['budget']==budget),key=lambda r:r['prefix'])
    for r,k in enumerate(SIZES):
        ax=axes[r,column]
        for method,label,color,marker in METHODS:
            data=sorted((row for row in rows if row['budget']==budget and row['k']==k and row['method']==method),key=lambda row:row['prefix'])
            ax.plot([x['prefix'] for x in data],[x['validation_nll'] for x in data],
                    marker=marker,color=color,label=label,markersize=4,linewidth=1.6)
        ax.plot([x['prefix'] for x in refs],[x['full_pool_validation_nll'] for x in refs],
                ls='--',color='gray',label='Full pool fitted (unrestricted size)',linewidth=1)
        ax.set_title(f'{budget} model-epochs | subset size k={k}',fontsize=11)
        ax.set_xticks(prefix_values); ax.grid(alpha=.2)
        if column==0: ax.set_ylabel('Validation NLL (nats; lower is better)')
        if r==2: ax.set_xlabel('Shared prefix (epochs; endpoint = single trajectory)')
        if r==0:
            top=ax.secondary_xaxis('top',functions=(lambda p,b=budget:(b+p)/2,lambda e,b=budget:2*e-b))
            top.set_xticks([(budget+p)/2 for p in prefix_values]); top.set_xlabel('Member recipe length (epochs)')
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.045),ncol=2,fontsize=10)
fig.suptitle('Snapshot subset selection: weights refitted on calibration for every evaluated set',y=.995,fontsize=14)
fig.text(.5,.018,'k = number of distinct snapshots. Shared-prefix duplicates are removed. Validation is never used for selection.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.115,1,.965))
fig.savefig(DEST/'method_comparison.png',dpi=180); fig.savefig(DEST/'method_comparison.pdf')
# Compact tables of validation NLL across all cases.
lines=['# Snapshot subset selection results','',
       'Every subset is refitted using softmax weights, AdamW lr=0.5, wd=0, clipping=1, 300 full-batch steps.',
       'The full calibration split is used; all selections ignore validation. Shared-prefix duplicates are removed.','']
for budget in (32,64):
    lines += [f'## {budget} model-epoch budget','',
              '| Prefix | k | Greedy | Full-fit top-k + refit | Refit and prune |',
              '|---:|---:|---:|---:|---:|']
    for prefix in sorted({r['prefix'] for r in rows if r['budget']==budget}):
        for k in SIZES:
            data={r['method']:r['validation_nll'] for r in rows if r['budget']==budget and r['prefix']==prefix and r['k']==k}
            lines.append(f"| {prefix} | {k} | "+' | '.join(f"{data[m]:.6f}" for m,_,_,_ in METHODS)+' |')
    lines.append('')
(DEST/'results.md').write_text('\n'.join(lines)+'\n')
print(f'Checked {len(rows)} selected ensembles and {len(weight_rows)} weights; independent calibration audits passed.')
for budget in (32,64):
    for k in SIZES:
        best=min((r for r in rows if r['budget']==budget and r['k']==k),key=lambda r:r['validation_nll'])
        print('Descriptive best validation:',budget,k,best['prefix'],best['method'],best['validation_nll'])
