"""Audit and report the U20M high-compute extension; run on a CPU Slurm allocation."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cim_common import BASE,ROOT,GRID,RUNS,MODELS,atomic_json

CS=[4*10**17,8*10**17];IS=[600000000,1200000000,2400000000];MS=[1,2]
def write_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    assert json.loads((BASE/'gpu_gate.json').read_text())['passed']
    assert json.loads((BASE/'new_architecture_audit.json').read_text())['passed']
    files=list((BASE/'selection').glob('*/complete.json'));assert len(files)==12
    records=[r for f in files for r in json.loads(f.read_text())['results']];assert len(records)==216
    out=BASE/'report';out.mkdir(exist_ok=True);members=[];table=[]
    for r in records:
        assert r['k']<=r['kmax'] and r['actual_inference_flops']<=r['I']
        assert all(m['weight']>0 for m in r['members']) and abs(sum(m['weight'] for m in r['members'])-1)<1e-10
        audit=json.loads(Path(r['audit_path']).read_text())
        assert abs(audit['calib']['nll']-r['calibration_nll'])<1e-9 and abs(audit['val']['nll']-r['validation_nll'])<1e-9
        key={k:r[k] for k in ['C','I','M','N','pool','method']}
        members.extend(dict(**key,**m) for m in r['members'])
        table.append({k:v for k,v in r.items() if k not in ['members','audit_path']})
    write_csv(out/'comparison.csv',table);write_csv(out/'members.csv',members)
    optima=[];rng=np.random.default_rng(20261118)
    for pool in ['matched','native']:
        for method in ['weighted_greedy','paper_converged','paper30']:
            for c in CS:
                for i in IS:
                    for m in MS:
                        rr=sorted([r for r in records if (r['pool'],r['method'],r['C'],r['I'],r['M'])==(pool,method,c,i,m)],key=lambda r:r['N']);assert len(rr)==3
                        best=min(rr,key=lambda r:r['validation_nll']);cal=min(rr,key=lambda r:r['calibration_nll'])
                        aa=[json.loads(Path(r['audit_path']).read_text())['val'] for r in rr]
                        sums=np.asarray([a['block_sums'] for a in aa]);counts=np.asarray(aa[0]['block_counts'])
                        draws=rng.multinomial(len(counts),np.ones(len(counts))/len(counts),size=1000)
                        means=draws@sums.T/(draws@counts)[:,None];choices=means.argmin(axis=1);winner=rr.index(best)
                        optima.append(dict(pool=pool,method=method,C=c,I=i,M=m,N_star_validation_grid=best['N'],R_star=best['R'],k_star=best['k'],validation_nll=best['validation_nll'],calibration_nll=best['calibration_nll'],N_selected_by_calibration=cal['N'],boundary=best['N'] in [rr[0]['N'],rr[-1]['N']],boundary_kind='lower' if best['N']==rr[0]['N'] else ('upper' if best['N']==rr[-1]['N'] else 'interior'),bootstrap_argmin_frequencies={r['N']:float(np.mean(choices==j)) for j,r in enumerate(rr)},paired_difference_CI={r['N']:np.quantile(means[:,j]-means[:,winner],[.025,.975]).tolist() for j,r in enumerate(rr)}))
            fig,axes=plt.subplots(2,3,figsize=(13,8))
            for ci,c in enumerate(CS):
                for ii,i in enumerate(IS):
                    ax=axes[ci,ii]
                    for m,color in zip(MS,['tab:blue','tab:orange']):
                        rr=sorted([r for r in records if (r['pool'],r['method'],r['C'],r['I'],r['M'])==(pool,method,c,i,m)],key=lambda r:r['N'])
                        ax.plot([r['N']/1e6 for r in rr],[r['validation_nll'] for r in rr],'-o',color=color,label=f'M={m}')
                        for r in rr:ax.annotate(f"k={r['k']}",(r['N']/1e6,r['validation_nll']),xytext=(0,9 if m==1 else -14),textcoords='offset points',ha='center',fontsize=8,color=color)
                    ax.set_title(f'C={c:.0e}, I={i/1e9:g}G');ax.set_xticks([float(m['N_paper'])/1e6 for m in MODELS],['39.4','64.8','100.8']);ax.grid(alpha=.2);ax.margins(x=.12,y=.16)
                    if ci==1:ax.set_xlabel('Per-model N (millions; paper convention)')
                    if ii==0:ax.set_ylabel('Validation NLL')
            axes[0,0].legend();fig.suptitle(f'U=20M high-compute extension | {pool} | {method} | labels give actual k')
            fig.tight_layout();fig.savefig(out/f'loss_vs_N_{pool}_{method}.png',dpi=180);fig.savefig(out/f'loss_vs_N_{pool}_{method}.pdf');plt.close(fig)
    atomic_json(out/'optima.json',optima);write_csv(out/'optima.csv',[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in optima])
    fig,axes=plt.subplots(2,3,figsize=(15,9))
    for ci,c in enumerate(CS):
        for ii,i in enumerate(IS):
            ax=axes[ci,ii]
            for m,color in zip(MS,['tab:blue','tab:orange']):
                for method,style,offset in [('weighted_greedy','-',10),('paper_converged','--',-15)]:
                    rr=sorted([r for r in records if (r['pool'],r['method'],r['C'],r['I'],r['M'])==('matched',method,c,i,m)],key=lambda r:r['N'])
                    ax.plot([r['N']/1e6 for r in rr],[r['validation_nll'] for r in rr],style+'o',color=color,label=f'M={m} {method}')
                    for r in rr:ax.annotate(str(r['k']),(r['N']/1e6,r['validation_nll']),xytext=(0,offset),textcoords='offset points',ha='center',color=color,fontsize=7,bbox=dict(facecolor='white',edgecolor='none',alpha=.7,pad=.4))
            ax.set_title(f'C={c:.0e}, I={i/1e9:g}G');ax.set_xticks([float(m['N_paper'])/1e6 for m in MODELS],['39.4','64.8','100.8']);ax.grid(alpha=.2);ax.margins(x=.12,y=.2)
            if ci==1:ax.set_xlabel('Per-model N (millions)')
            if ii==0:ax.set_ylabel('Validation NLL')
    axes[0,0].legend(fontsize=7);fig.suptitle('U=20M, matched pools | solid: weighted greedy; dashed: paper-style + converged shortlist fits | labels: actual k')
    fig.tight_layout();fig.savefig(out/'selection_comparison.png',dpi=180);fig.savefig(out/'selection_comparison.pdf');plt.close(fig)
    comparisons=[]
    for r in optima:
        if r['pool']=='matched' and r['method']=='weighted_greedy':
            same=lambda s:s['C']==r['C'] and s['I']==r['I'] and s['M']==r['M']
            p=next(s for s in optima if same(s) and s['pool']=='matched' and s['method']=='paper_converged')
            n=next(s for s in optima if same(s) and s['pool']=='native' and s['method']=='weighted_greedy')
            comparisons.append(dict(C=r['C'],I=r['I'],M=r['M'],greedy_N=r['N_star_validation_grid'],paper_N=p['N_star_validation_grid'],native_greedy_N=n['N_star_validation_grid']))
    atomic_json(out/'method_comparison.json',comparisons)
    held=[];completed=[]
    for row in RUNS:
        run=json.loads((BASE/'runs'/row['run_id']/'complete.json').read_text());completed.append(run)
        assert run['training_target_tokens']>=20_000_000 and run['rows']==int(row['sequence_rows'])
        for snap in run['snapshots']:
            v=dict(run_id=row['run_id'],depth=int(row['depth']),seed=int(row['seed']),budget=int(row['budget_per_trajectory']),epoch=snap['epoch'])
            for split in ['calib','val']:
                path=Path(snap[split]['path'])
                with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==snap[split]['sha256']
                v[split+'_nll']=-float(np.memmap(path,dtype=np.float32,mode='r').mean(dtype=np.float64))
            held.append(v)
    write_csv(out/'snapshot_single_NLL.csv',held)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,d in zip(axes,[7,9,11]):
        for budget in sorted({r['budget'] for r in held}):
            rr=sorted([r for r in held if r['depth']==d and r['seed']==0 and r['budget']==budget],key=lambda r:r['epoch'])
            ax.plot([r['epoch'] for r in rr],[r['val_nll'] for r in rr],'-o',ms=3,label=f'B={budget:.1e}')
        ax.set_title(f'depth={d}');ax.set_xlabel('Epoch');ax.set_ylabel('Single snapshot validation NLL');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.suptitle('Seed-0 single-snapshot held-out curves; snapshots collected during cyclic phase');fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=180);fig.savefig(out/'training_curves.pdf');plt.close(fig)
    cert=[json.loads(p.read_text()) for p in (BASE/'fits').glob('*.json')];assert all(r['gap']<=1e-7 for r in cert)
    snapshots=sum(len(r['snapshots']) for r in completed);assert snapshots==sum(int(r['snapshots']) for r in RUNS)
    atomic_json(out/'summary.json',dict(status='COMPLETE',trajectories=len(completed),new_trajectories=13,reused_trajectories=2,groups=12,records=len(records),snapshots=snapshots,cache_checksum_files=snapshots*2,certified_fits=len(cert),max_gap=max(r['gap'] for r in cert),N_grid=[int(m['N_paper']) for m in MODELS],C_grid=CS,I_grid=IS,M_grid=MS,seed_uncertainty='One seed bundle; bootstrap conditional on trained models and fitted weights',paper_comparison='Existing paper-style heuristics plus shortlist fits; not every candidate is refitted'))
    print('REPORT_COMPLETE',out,flush=True)
if __name__=='__main__':main()
