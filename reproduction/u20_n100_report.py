"""Audit fixed-size selection and plot the three requested curves for U20M/N100M."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from u20_n100 import BASE, CASES, config, N, U, STEPS_PER_EPOCH
from u20_n100_selection import DEST
from snapshot_selection import FIT, SIZES, atomic_json

METHODS=[('greedy','Forward greedy','tab:blue','o'),
         ('full_topk','Full-fit top-k + refit','tab:orange','s'),
         ('full_top_n_over_k2_greedy','Full-fit top-max(k, floor(n/k^2)) + greedy','tab:red','D')]
rows=[]; weights=[]; audits=[]; references=[]
for case in CASES:
    c=config(case); folder=DEST/case
    result=json.loads((folder/'results.json').read_text()); manifest=json.loads((folder/'manifest.json').read_text())
    assert result['fit_config']==FIT
    assert {(s['method'],s['k']) for s in result['selections']}=={(m,k) for m,_,_,_ in METHODS for k in SIZES}
    for inp in manifest['inputs']:
        info=json.loads(Path(inp['args_path']).read_text())
        assert info['U']==20 and info['d']==11 and info['N']==N
        assert info['R']==c['epochs'] and info['elr']==c['eLR'] and info['wd']==c['WD']
        assert info['steps_per_epoch']==STEPS_PER_EPOCH
        assert info['total_steps']==c['epochs']*STEPS_PER_EPOCH
        assert [s['step'] for s in info['snapshots']]==list(range((c['epochs']//2+1)*STEPS_PER_EPOCH,(c['epochs']+1)*STEPS_PER_EPOCH,STEPS_PER_EPOCH))
    references.append(dict(prefix=c['shared_epochs'],validation_nll=result['full_fit']['validation_nll']))
    for s in result['selections']:
        k=s['k']; ids=s['subset_indices']; w=s['weights']
        assert len(ids)==len(set(ids))==len(w)==k and abs(sum(w)-1)<1e-12 and all(x>=0 for x in w)
        assert s['snapshot_ids']==[manifest['candidates'][i]['id'] for i in ids]
        arrays=[]
        for index in ids:
            alias=manifest['candidates'][index]['aliases'][0]; run=Path(alias['path'])
            info=json.loads((run/'args.json').read_text())
            array=np.memmap(run/'calib_nll.f16',dtype=np.float16,mode='r',shape=(len(info['snapshots']),info['calib_tokens']))
            arrays.append(array[alias['snapshot_index']])
        count=len(arrays[0]); total=0.
        for start in range(0,count,262144):
            mixture=np.full(min(262144,count-start),-np.inf,dtype=np.float64)
            for array,wi in zip(arrays,w):
                if wi>0:mixture=np.logaddexp(mixture,np.log(wi)-array[start:start+262144].astype(np.float64))
            total-=float(mixture.sum())
        actual=total/count; assert abs(actual-s['calibration_nll'])<1e-9
        audits.append(dict(case=case,method=s['method'],k=k,difference=actual-s['calibration_nll']))
        pool=min(result['candidate_count'],max(k,result['candidate_count']//(k*k)))
        rows.append(dict(case=case,U=U,N=N,total_model_epochs=64,prefix=c['shared_epochs'],member_epochs=c['epochs'],
                         candidate_count=result['candidate_count'],method=s['method'],k=k,
                         restricted_pool_size=pool,calibration_nll=s['calibration_nll'],validation_nll=s['validation_nll'],
                         snapshot_ids=json.dumps(s['snapshot_ids']),weights=json.dumps(w)))
        for identity,wi in zip(s['snapshot_ids'],w):
            weights.append(dict(case=case,prefix=c['shared_epochs'],method=s['method'],k=k,snapshot_id=identity,weight=wi))
    for k in SIZES:
        a=next(s for s in result['selections'] if s['method']=='full_topk' and s['k']==k)
        b=next(s for s in result['selections'] if s['method']=='full_top_n_over_k2_greedy' and s['k']==k)
        if b['shortlist_size']==k:
            assert a['subset_indices']==b['subset_indices'] and abs(a['validation_nll']-b['validation_nll'])<1e-12
for name,data in [('comparison',rows),('selected_snapshot_weights',weights),('calibration_audit',audits)]:
    atomic_json(DEST/f'{name}.json',data)
    with (DEST/f'{name}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
fig,axes=plt.subplots(1,3,figsize=(16,5.8),sharey=True)
for ax,k in zip(axes,SIZES):
    for method,label,color,marker in METHODS:
        data=sorted((r for r in rows if r['k']==k and r['method']==method),key=lambda r:r['prefix'])
        ax.plot([r['prefix'] for r in data],[r['validation_nll'] for r in data],color=color,marker=marker,label=label,
                linestyle='--' if method=='full_top_n_over_k2_greedy' else '-',markersize=5,linewidth=1.6)
    ax.plot([r['prefix'] for r in references],[r['validation_nll'] for r in references],color='gray',ls=':',label='Full pool fitted (unrestricted size)')
    ax.set(title=f'Subset size k={k}',xlabel='Shared prefix (epochs)')
    ax.set_xticks([32,40,48,56,64]); ax.grid(alpha=.2)
    top=ax.secondary_xaxis('top',functions=(lambda p:32+p/2,lambda r:2*r-64))
    top.set_xticks([48,52,56,60,64]); top.set_xlabel('Member recipe length (epochs)')
axes[0].set_ylabel('Validation NLL (nats; lower is better)')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.045),ncol=2,fontsize=10)
fig.suptitle('U=20M, N=100.8M non-embedding parameters, total budget=64 model-epochs',fontsize=14,y=.995)
fig.text(.5,.015,'Distinct snapshots only. Candidate pool is clamped to at least k; thus the two top-based methods coincide at k=4.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.19,1,.92)); fig.savefig(DEST/'method_comparison.png',dpi=180); fig.savefig(DEST/'method_comparison.pdf')
lines=['# U20M/N100M/64 model-epoch snapshot selection','',
       '| Prefix | k | Candidates n | Restricted pool | Forward greedy | Full top-k + refit | Full top-n/k² + greedy |',
       '|---:|---:|---:|---:|---:|---:|---:|']
for case in CASES:
    prefix=config(case)['shared_epochs']
    for k in SIZES:
        data=[r for r in rows if r['case']==case and r['k']==k]
        d={r['method']:r['validation_nll'] for r in data}
        lines.append(f"| {prefix} | {k} | {data[0]['candidate_count']} | {data[0]['restricted_pool_size']} | "+' | '.join(f'{d[m]:.6f}' for m,_,_,_ in METHODS)+' |')
(DEST/'results.md').write_text('\n'.join(lines)+'\n')
print(f'All {len(rows)} ensembles and full training metadata independently audited.')
print('\n'.join(lines))
