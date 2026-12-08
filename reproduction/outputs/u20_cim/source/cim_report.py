"""Validated C/I/M tables, conditional uncertainty and comparative figures (CPU Slurm)."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cim_common import BASE,GRID,RUNS,atomic_json

def main():
    records=[]
    expected=sum(g['feasible']=='True' for g in GRID)
    files=sorted((BASE/'selection').glob('*/complete.json'))
    assert len(files)==expected,(len(files),expected)
    for p in files:records.extend(json.loads(p.read_text())['results'])
    assert len(records)==expected*2*3*3
    members=[];table=[]
    for r in records:
        assert r['k']<=r['kmax'] and r['actual_inference_flops']<=r['I']
        assert abs(sum(m['weight'] for m in r['members'])-1)<1e-10
        key={k:r[k] for k in ['C','I','M','N','pool','method']}
        members.extend(dict(**key,**m) for m in r['members'])
        masses={s:sum(m['weight'] for m in r['members'] if m['seed']==s) for s in range(r['M'])}
        table.append(dict(**{k:v for k,v in r.items() if k not in ['members','audit_path']},
                          M_used=sum(v>0 for v in masses.values()),trajectory_weight_mass=json.dumps(masses)))
        audit=json.loads(Path(r['audit_path']).read_text())
        assert abs(audit['calib']['nll']-r['calibration_nll'])<1e-9
        assert abs(audit['val']['nll']-r['validation_nll'])<1e-9
    out=BASE/'report';out.mkdir(exist_ok=True)
    for name,rows in [('comparison.csv',table),('members.csv',members)]:
        with (out/name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    optima=[];rng=np.random.default_rng(20261117)
    for pool in ['matched','native']:
        for method in ['weighted_greedy','paper_converged','paper30']:
            for c in [5*10**16,10**17,2*10**17]:
                for inference in [600_000_000,1_200_000_000,2_400_000_000]:
                    for m in [1,2,4]:
                        rows=sorted([r for r in records if (r['pool'],r['method'],r['C'],r['I'],r['M'])==(pool,method,c,inference,m)],key=lambda r:r['N'])
                        best=min(rows,key=lambda r:r['validation_nll']);calib_best=min(rows,key=lambda r:r['calibration_nll'])
                        audits=[json.loads(Path(r['audit_path']).read_text())['val'] for r in rows]
                        sums=np.asarray([a['block_sums'] for a in audits]);counts=np.asarray(audits[0]['block_counts'])
                        draws=rng.multinomial(len(counts),np.ones(len(counts))/len(counts),size=1000)
                        means=draws@sums.T/(draws@counts)[:,None]
                        choices=np.argmin(means,axis=1);winner=rows.index(best)
                        differences=means-means[:,winner,None]
                        entry=dict(pool=pool,method=method,C=c,I=inference,M=m,
                                   N_star_validation_grid=best['N'],R_star=best['R'],k_star=best['k'],validation_nll=best['validation_nll'],
                                   N_selected_by_calibration=calib_best['N'],validation_nll_at_calibration_choice=calib_best['validation_nll'],
                                   boundary=best['N'] in [rows[0]['N'],rows[-1]['N']],
                                   bootstrap_argmin_frequencies={r['N']:float(np.mean(choices==i)) for i,r in enumerate(rows)},
                                   paired_difference_CI={r['N']:np.quantile(differences[:,i],[.025,.975]).tolist() for i,r in enumerate(rows)},
                                   caveat='Conditional on one trained seed bundle and fitted weights; validation-grid optimum is exploratory')
                        optima.append(entry)
            fig,axes=plt.subplots(3,3,figsize=(12,9),sharex=True)
            for ci,c in enumerate([5*10**16,10**17,2*10**17]):
                for ii,inference in enumerate([600_000_000,1_200_000_000,2_400_000_000]):
                    ax=axes[ci,ii]
                    for m,color in zip([1,2,4],['tab:blue','tab:orange','tab:green']):
                        rows=sorted([r for r in records if (r['pool'],r['method'],r['C'],r['I'],r['M'])==(pool,method,c,inference,m)],key=lambda r:r['N'])
                        ax.plot([r['N']/1e6 for r in rows],[r['validation_nll'] for r in rows],'-o',color=color,label=f'M={m}')
                    ax.set_title(f'C={c:.0e}, I={inference/1e9:g}G');ax.grid(alpha=.25)
                    ax.set_xscale('log');ax.set_xticks([30,51,101,214],['30','51','101','214'])
                    if ci==2:ax.set_xlabel('Per-model N (million; paper convention)')
                    if ii==0:ax.set_ylabel('Validation NLL')
            axes[0,0].legend();fig.suptitle(f'U=20M | {pool} candidate pool | {method}')
            fig.tight_layout();fig.savefig(out/f'loss_vs_N_{pool}_{method}.png',dpi=180);fig.savefig(out/f'loss_vs_N_{pool}_{method}.pdf');plt.close(fig)
    atomic_json(out/'optima.json',optima)
    with (out/'optima.csv').open('w') as f:
        rows=[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in optima]
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(2,3,figsize=(11,6))
    for mi,method in enumerate(['weighted_greedy','paper_converged']):
        for j,m in enumerate([1,2,4]):
            a=np.array([[next(r['N_star_validation_grid']/1e6 for r in optima if (r['pool'],r['method'],r['C'],r['I'],r['M'])==('matched',method,c,inference,m)) for inference in [600_000_000,1_200_000_000,2_400_000_000]] for c in [5*10**16,10**17,2*10**17]])
            ax=axes[mi,j];ax.imshow(a,vmin=29,vmax=215,cmap='viridis')
            for y in range(3):
                for x in range(3):ax.text(x,y,f'{a[y,x]:.1f}',ha='center',va='center',color='white')
            ax.set_xticks(range(3),['.6','1.2','2.4']);ax.set_yticks(range(3),['5e16','1e17','2e17']);ax.set_title(f'{method}, M={m}');ax.set_xlabel('I (GFLOPs/token)');ax.set_ylabel('C (FLOPs)')
    fig.suptitle('Grid-optimal per-model N (millions); one trained bundle, no extrapolation')
    fig.tight_layout();fig.savefig(out/'N_star.png',dpi=180);fig.savefig(out/'N_star.pdf');plt.close(fig)
    completed=[json.loads((BASE/'runs'/r['run_id']/'complete.json').read_text()) for r in RUNS]
    atomic_json(out/'summary.json',dict(status='COMPLETE',trained_trajectories=len(completed),groups=expected,
                evaluated_records=len(records),snapshots=sum(len(r['snapshots']) for r in completed),
                selection_methods=['weighted_greedy','paper_converged','paper30'],pools=['matched','native'],
                note='C/I are frozen architecture FLOP conventions; N* is discrete, recipe/selection conditional; one seed bundle'))
    print('REPORT_COMPLETE',out,flush=True)

if __name__=='__main__':main()
