"""Validated C/I/M tables, conditional uncertainty and comparative figures (CPU Slurm)."""
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cim_common import BASE,GRID,RUNS,MODELS,atomic_json

def training_curves(out,completed):
    jobs=json.loads((BASE/'jobs.json').read_text());remaining=json.loads((BASE/'remaining_runs.json').read_text())
    paths={r['run_id']:BASE.parents[2]/f'slurm-{jobs["main_array"]["job"]}_{i}.out' for i,r in enumerate(remaining)}
    paths.update({rid:Path(j['log']) for rid,j in jobs['pilot_jobs'].items()})
    paths.update({rid:Path(log) for rid,log in jobs['reused_logs'].items()})
    progress=[];heldout=[]
    pattern=re.compile(r'PROGRESS (\S+) update=(\d+)/(\d+) rows=(\d+)/(\d+) R=([\d.]+) train_nll=([\d.]+) elapsed=([\d.]+)')
    for complete in completed:
        run=complete['identity']['run'];rid=run['run_id'];points={}
        for line in paths[rid].read_text().splitlines():
            match=pattern.search(line)
            if match:
                _,update,total,row,q,epoch,loss,elapsed=match.groups()
                points[int(update)]=dict(run_id=rid,depth=int(run['depth']),budget=int(run['budget_per_trajectory']),seed=int(run['seed']),update=int(update),epoch=float(epoch),train_nll=float(loss))
        progress.extend(points.values())
        for snap in complete['snapshots']:
            row=dict(run_id=rid,depth=int(run['depth']),budget=int(run['budget_per_trajectory']),seed=int(run['seed']),epoch=snap['epoch'])
            for split in ['calib','val']:row[split+'_nll']=-float(np.memmap(snap[split]['path'],dtype=np.float32,mode='r').mean(dtype=np.float64))
            heldout.append(row)
    for name,rows in [('training_progress.csv',progress),('snapshot_single_NLL.csv',heldout)]:
        with (out/name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(2,5,figsize=(18,7))
    budgets=sorted({r['budget'] for r in progress});colors=plt.cm.viridis(np.linspace(0,1,len(budgets)))
    for col,d in enumerate([4,5,6,7,8]):
        for budget,color in zip(budgets,colors):
            rows=sorted([r for r in progress if r['depth']==d and r['budget']==budget and r['seed']==0],key=lambda r:r['epoch'])
            snap=sorted([r for r in heldout if r['depth']==d and r['budget']==budget and r['seed']==0],key=lambda r:r['epoch'])
            if rows:axes[0,col].plot([r['epoch'] for r in rows],[r['train_nll'] for r in rows],color=color,label=f'B={budget:.2g}')
            if snap:axes[1,col].plot([r['epoch'] for r in snap],[r['val_nll'] for r in snap],'-o',ms=3,color=color)
        for row in range(2):axes[row,col].grid(alpha=.2);axes[row,col].set_xlabel('Epoch')
        axes[0,col].set_title(f'd={d}');axes[0,col].set_ylabel('Training batch NLL');axes[1,col].set_ylabel('Single snapshot validation NLL')
    axes[0,0].legend(fontsize=7);fig.suptitle('Independent seed-0 trajectories by per-trajectory budget; held-out snapshots only in cyclic phase')
    fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=180);fig.savefig(out/'training_curves.pdf');plt.close(fig)

def main():
    assert json.loads((BASE/'weight_backend_audit.json').read_text())['passed']
    assert json.loads((BASE/'new_architecture_audit.json').read_text())['passed']
    assert json.loads((BASE/'full_model_audit.json').read_text())['passed']
    assert json.loads((BASE/'full_model_audit_fp32.json').read_text())['passed']
    records=[]
    expected=sum(g['feasible']=='True' for g in GRID)
    files=sorted((BASE/'selection').glob('*/complete.json'))
    assert len(files)==expected,(len(files),expected)
    for p in files:records.extend(json.loads(p.read_text())['results'])
    assert len(records)==expected*2*3*3
    members=[];table=[]
    for r in records:
        model=next(m for m in MODELS if int(m['N_paper'])==r['N'])
        g=next(g for g in GRID if (int(g['C']),int(g['M']),int(g['N']))==(r['C'],r['M'],r['N']))
        r.setdefault('actual_training_flops',int(g['actual_train_flops']))
        r.setdefault('model_total_parameters',int(model['N_total']))
        r.setdefault('per_model_inference_flops',int(model['decode_budget_flops_per_token']))
        r.setdefault('canonical_updates_per_trajectory',int(g['updates_per_trajectory']))
        r.setdefault('candidate_pool_limits_k',r['n_pool']<=r['I']//r['per_model_inference_flops'])
        r.setdefault('unused_inference_fraction',1-r['actual_inference_flops']/r['I'])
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
                        late_best=min(rows,key=lambda r:r['late_prefix_validation_nll'])
                        audits=[json.loads(Path(r['audit_path']).read_text())['val'] for r in rows]
                        sums=np.asarray([a['block_sums'] for a in audits]);counts=np.asarray(audits[0]['block_counts'])
                        draws=rng.multinomial(len(counts),np.ones(len(counts))/len(counts),size=1000)
                        means=draws@sums.T/(draws@counts)[:,None]
                        choices=np.argmin(means,axis=1);winner=rows.index(best)
                        differences=means-means[:,winner,None]
                        entry=dict(pool=pool,method=method,C=c,I=inference,M=m,
                                   N_star_validation_grid=best['N'],R_star=best['R'],k_star=best['k'],validation_nll=best['validation_nll'],
                                   N_selected_by_calibration=calib_best['N'],validation_nll_at_calibration_choice=calib_best['validation_nll'],
                                   diagnostic_N_best_late_prefix=late_best['N'],diagnostic_late_prefix_nll=late_best['late_prefix_validation_nll'],
                                   boundary=best['N'] in [rows[0]['N'],rows[-1]['N']],
                                   boundary_kind=('lower_grid' if best['N']==rows[0]['N'] else ('upper_feasible_grid' if best['N']==rows[-1]['N'] else 'interior')),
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
                    ax.set_xscale('log');ax.set_xticks([16,22,30,39,51],['16','22','30','39','51'])
                    ax.minorticks_off()
                    if ci==2:ax.set_xlabel('Per-model N (million; paper convention)')
                    if ii==0:ax.set_ylabel('Validation NLL')
            axes[0,0].legend();fig.suptitle(f'U=20M | {pool} candidate pool | {method}')
            fig.text(.5,.005,'Five-size refinement; curves connect tested sizes only; smaller-than-base models use HP extrapolation.',ha='center',fontsize=8)
            fig.tight_layout(rect=(0,.025,1,1));fig.savefig(out/f'loss_vs_N_{pool}_{method}.png',dpi=180);fig.savefig(out/f'loss_vs_N_{pool}_{method}.pdf');plt.close(fig)
    atomic_json(out/'optima.json',optima)
    # Compare against the frozen coarse scan without refitting or changing its data.
    parent=BASE.parent/'u20_cim/report/optima.json'
    old_optima=json.loads(parent.read_text())
    refinement=[]
    available={int(m['N_paper']) for m in MODELS}
    for r in optima:
        old=next(s for s in old_optima if (s['pool'],s['method'],s['C'],s['I'],s['M'])==(r['pool'],r['method'],r['C'],r['I'],r['M']))
        comparable=old['N_star_validation_grid'] in available
        if comparable:assert r['validation_nll']<=old['validation_nll']+1e-9
        refinement.append(dict(pool=r['pool'],method=r['method'],C=r['C'],I=r['I'],M=r['M'],
                               old_N=old['N_star_validation_grid'],new_N=r['N_star_validation_grid'],
                               old_validation_nll=old['validation_nll'],new_validation_nll=r['validation_nll'],
                               improvement_nats=old['validation_nll']-r['validation_nll'],
                               old_optimum_in_fine_grid=comparable,new_boundary=r['boundary'],
                               R=r['R_star'],k=r['k_star'],
                               conditional_bootstrap_choice_frequency=r['bootstrap_argmin_frequencies'][r['N_star_validation_grid']]))
    atomic_json(out/'refinement_comparison.json',refinement)
    primary=[r for r in refinement if r['pool']=='matched' and r['method']=='weighted_greedy']
    with (out/'refinement_comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(primary[0]));writer.writeheader();writer.writerows(primary)
    fig,axes=plt.subplots(3,3,figsize=(12,9))
    for ci,c in enumerate([5*10**16,10**17,2*10**17]):
        for ii,inference in enumerate([600_000_000,1_200_000_000,2_400_000_000]):
            ax=axes[ci,ii]
            for m,color in zip([1,2,4],['tab:blue','tab:orange','tab:green']):
                for method,style in [('weighted_greedy','-'),('paper_converged','--')]:
                    rows=sorted([r for r in records if (r['pool'],r['method'],r['C'],r['I'],r['M'])==('matched',method,c,inference,m)],key=lambda r:r['N'])
                    ax.plot([r['N']/1e6 for r in rows],[r['validation_nll'] for r in rows],style+'o',ms=3,color=color,label=f'M={m} {method}')
            ax.set_title(f'C={c:.0e}, I={inference/1e9:g}G');ax.set_xscale('log');ax.set_xticks([16,22,30,39,51],['16','22','30','39','51']);ax.grid(alpha=.2)
            ax.minorticks_off()
            if ii==0:ax.set_ylabel('Validation NLL')
            if ci==2:ax.set_xlabel('Per-model N (millions)')
    axes[0,0].legend(fontsize=6);fig.suptitle('U=20M, matched pools: jointly weighted greedy vs paper-style converged fitting')
    fig.text(.5,.005,'Five-size refinement; identical training, candidate pools and inference budgets for selection comparisons.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.025,1,1));fig.savefig(out/'selection_comparison.png',dpi=180);fig.savefig(out/'selection_comparison.pdf');plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(12,9))
    for ci,c in enumerate([5*10**16,10**17,2*10**17]):
        for mi,m in enumerate([1,2,4]):
            ax=axes[ci,mi]
            for n,color in zip(sorted({r['N'] for r in records}),['tab:purple','tab:blue','tab:orange','tab:green','tab:red']):
                rows=sorted([r for r in records if (r['pool'],r['method'],r['C'],r['M'],r['N'])==('matched','weighted_greedy',c,m,n)],key=lambda r:r['I'])
                if rows:ax.plot([r['I']/1e9 for r in rows],[r['validation_nll'] for r in rows],'-o',color=color,label=f'N={n/1e6:.1f}M')
            ax.set_title(f'C={c:.0e}, M={m}');ax.set_xlabel('I budget (GFLOPs/token)');ax.set_ylabel('Validation NLL');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.suptitle('Weighted greedy: loss vs inference budget; low-C plateaus can be candidate-limited')
    fig.tight_layout();fig.savefig(out/'loss_vs_I.png',dpi=180);fig.savefig(out/'loss_vs_I.pdf');plt.close(fig)
    with (out/'optima.csv').open('w') as f:
        rows=[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in optima]
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(2,3,figsize=(11,6))
    for mi,method in enumerate(['weighted_greedy','paper_converged']):
        for j,m in enumerate([1,2,4]):
            a=np.array([[next(r['N_star_validation_grid']/1e6 for r in optima if (r['pool'],r['method'],r['C'],r['I'],r['M'])==('matched',method,c,inference,m)) for inference in [600_000_000,1_200_000_000,2_400_000_000]] for c in [5*10**16,10**17,2*10**17]])
            ax=axes[mi,j];ax.imshow(a,vmin=15,vmax=52,cmap='viridis')
            for y,c in enumerate([5*10**16,10**17,2*10**17]):
                for x,inference in enumerate([600_000_000,1_200_000_000,2_400_000_000]):
                    optimum=next(r for r in optima if (r['pool'],r['method'],r['C'],r['I'],r['M'])==('matched',method,c,inference,m))
                    star='*' if optimum['boundary'] else ''
                    ax.text(x,y,f'{a[y,x]:.1f}{star}',ha='center',va='center',color='white')
            ax.set_xticks(range(3),['.6','1.2','2.4']);ax.set_yticks(range(3),['5e16','1e17','2e17']);ax.set_title(f'{method}, M={m}');ax.set_xlabel('I (GFLOPs/token)');ax.set_ylabel('C (FLOPs)')
    fig.suptitle('Grid-optimal N (millions); * = tested feasible-grid boundary; one bundle, no extrapolation')
    fig.tight_layout();fig.savefig(out/'N_star.png',dpi=180);fig.savefig(out/'N_star.pdf');plt.close(fig)
    disagreements=[]
    for r in optima:
        if r['pool']!='matched' or r['method']!='weighted_greedy':continue
        other=next(s for s in optima if (s['pool'],s['method'],s['C'],s['I'],s['M'])==('matched','paper_converged',r['C'],r['I'],r['M']))
        native=next(s for s in optima if (s['pool'],s['method'],s['C'],s['I'],s['M'])==('native','weighted_greedy',r['C'],r['I'],r['M']))
        disagreements.append(dict(C=r['C'],I=r['I'],M=r['M'],greedy_N=r['N_star_validation_grid'],paper_N=other['N_star_validation_grid'],
                                  native_greedy_N=native['N_star_validation_grid'],selection_changes_grid_optimum=r['N_star_validation_grid']!=other['N_star_validation_grid'],
                                  candidate_matching_changes_grid_optimum=r['N_star_validation_grid']!=native['N_star_validation_grid']))
    atomic_json(out/'method_comparison.json',disagreements)
    for m in [1,2,4]:
        fig,axes=plt.subplots(3,3,figsize=(12,8))
        for ci,c in enumerate([5*10**16,10**17,2*10**17]):
            for ii,inference in enumerate([600_000_000,1_200_000_000,2_400_000_000]):
                optimum=next(s for s in optima if (s['pool'],s['method'],s['C'],s['I'],s['M'])==('matched','weighted_greedy',c,inference,m))
                r=next(s for s in records if (s['pool'],s['method'],s['C'],s['I'],s['M'],s['N'])==('matched','weighted_greedy',c,inference,m,optimum['N_star_validation_grid']))
                ax=axes[ci,ii]
                for seed in range(m):
                    mm=[s for s in r['members'] if s['seed']==seed]
                    if mm:ax.scatter([s['epoch'] for s in mm],[s['weight'] for s in mm],label=f'seed{seed}',s=25)
                ax.set_title(f'C={c:.0e}, I={inference/1e9:g}G, N={r["N"]/1e6:.1f}M, k={r["k"]}',fontsize=9)
                ax.set_xlabel('Snapshot epoch');ax.set_ylabel('Mixture weight');ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8);fig.suptitle(f'Grid-best weighted greedy members, M={m}')
        fig.tight_layout();fig.savefig(out/f'members_M{m}.png',dpi=180);plt.close(fig)
    completed=[json.loads((BASE/'runs'/r['run_id']/'complete.json').read_text()) for r in RUNS]
    assert len(completed)==len(RUNS) and sum(len(r['snapshots']) for r in completed)==sum(int(r['snapshots']) for r in RUNS)
    for run in completed:
        assert run['identity']['data_manifest']['train']['tokens']==20_000_000
        for snap in run['snapshots']:
            for split in ['calib','val']:
                path=Path(snap[split]['path'])
                with path.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
                assert checksum==snap[split]['sha256'],str(path)
    training_curves(out,completed)
    certified=[json.loads(p.read_text()) for p in (BASE/'fits').glob('*.json')]
    assert all(r['gap']<=1e-7 for r in certified)
    canonical_flops=sum(int(r['sequence_rows'])*2048*int(next(m['train_flops_per_padded_token'] for m in MODELS if m['N_paper']==r['N'])) for r in RUNS)
    atomic_json(out/'summary.json',dict(status='COMPLETE',trained_trajectories=len(completed),groups=expected,
                new_trained_trajectories=45,reused_trajectories=30,N_grid=[int(m['N_paper']) for m in MODELS],mup_base_width=384,
                new_small_model_HP_extrapolation=[16023552,22241280],
                evaluated_records=len(records),snapshots=sum(len(r['snapshots']) for r in completed),
                canonical_architecture_training_flops_unique=canonical_flops,
                certified_simplex_fits=len(certified),maximum_certified_gap=max(r['gap'] for r in certified),
                fitting_backends=sorted({r.get('backend','cpu') for r in certified}),
                backend_parity_audit=str(BASE/'weight_backend_audit.json'),
                weight_solver=dict(initialization='uniform',algorithm='SLSQP, followed by active-simplex Newton polishing when necessary',
                                   primary_ftol=1e-10,primary_maxiter=2000,retry_ftol=1e-13,retry_maxiter=10000,
                                   maximum_newton_polish_steps=20,KKT_gap_threshold=1e-7,probability_floor=None,dtype='float64'),
                selection_methods=['weighted_greedy','paper_converged','paper30'],pools=['matched','native'],
                note='C/I are frozen architecture FLOP conventions; N* is discrete, recipe/selection conditional; one seed bundle'))
    print('REPORT_COMPLETE',out,flush=True)

if __name__=='__main__':main()
