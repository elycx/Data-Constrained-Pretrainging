"""Extend the archived short arm and re-score the d9 proxy with equal suffix lengths."""
import argparse
import hashlib
import math
from pathlib import Path

from cim_common import DATA, E, ROOT, atomic_json, digest, targets_at
from cycle_budget_d9_m import OUT as EXPERIMENT, PLAN as TRAINING_PLAN, read_json, write_csv
from cycle_budget_d9_shared_proxy import OUT as ASYMMETRIC
from cycle_budget_followup import batches_for
import cycle_compute_curve as training

OUT = ASYMMETRIC / 'balanced_suffixes'
PLAN = OUT / 'plan.json'
SHORT = OUT / 'short_extended'


def continuation(spec, old_spec):
    start = spec['prefix_rows']
    old = batches_for(start, old_spec['cycle_ends'])
    cutoff = old[-1][1]
    ends = [end for end in spec['cycle_ends'] if end>cutoff]
    new = [(a,min(a+240,end)) for begin,end in zip([cutoff,*ends[:-1]],ends,strict=True)
           for a in range(begin,end,240)]
    assert old[-1][1] == new[0][0] and new[-1][1] == ends[-1]
    return old + new


def freeze_plan():
    source = read_json(TRAINING_PLAN)
    proxy = read_json(ASYMMETRIC/'plan.json')
    assert digest(TRAINING_PLAN) == proxy['training_plan_sha256']
    long, short = (case['trajectories'][0] for case in source['cases'])
    long_file = EXPERIMENT/long['label']/'complete.json'
    short_file = Path(short['archived_manifest'])
    old = read_json(short_file)
    assert digest(short_file) == proxy['branches'][1]['manifest_sha256']
    assert digest(long_file) == proxy['branches'][0]['manifest_sha256']
    base = short['spec']
    assert old['identity']['spec'] == base and old['identity']['data'] == source['data']
    for path, expected in old['identity']['sha256'].items():
        assert digest(ROOT/path)==expected, path
    assert source['data'] == read_json(DATA.parent/'data_manifest.json')
    start, row_flops = base['prefix_rows'], base['row_flops']
    suffix_rows, remainder = divmod(proxy['virtual_train_flops']//row_flops-start,2)
    assert not remainder and base['prefix_flops']==start*row_flops
    cutoff = start+suffix_rows
    assert base['cycle_ends'][-1] < cutoff < proxy['branches'][0]['cutoff_row']
    ends=[*range(start+E,cutoff,E),cutoff]
    full=suffix_rows//E
    spec=dict(base,reference_epochs=targets_at(cutoff)/base['U'],reference_budget=cutoff*row_flops,
              actual_train_flops=cutoff*row_flops,cycle_ends=ends,complete_cycles=full)
    old_batches=batches_for(start,base['cycle_ends'])
    assert len(old_batches)==old['updates']==base['updates']
    assert [s['row'] for s in old['snapshots']]==ends[:base['complete_cycles']]
    long_run=read_json(long_file)
    assert long_run['identity']['data']==source['data'] and long_run['identity']['spec']==long['spec']
    assert [s['row'] for s in long_run['snapshots'] if s['row']<=cutoff]==ends[:full]
    batches=continuation(spec,base)
    assert batches[:len(old_batches)]==old_batches and len(batches)>len(old_batches)
    spec['updates']=len(batches)
    checkpoint=short_file.with_name('resume.pt')
    plan=dict(spec=spec,old_short=dict(path=str(short_file),sha256=digest(short_file),checkpoint=str(checkpoint),
                                     checkpoint_bytes=checkpoint.stat().st_size,updates=len(old_batches),
                                     cutoff_row=old_batches[-1][1]),
              long=dict(path=str(long_file),sha256=digest(long_file)),data=source['data'],
              train_flops=(start+2*suffix_rows)*row_flops,
              incremental_flops=(cutoff-old_batches[-1][1])*row_flops,
              suffix_rows=suffix_rows,cutoff_row=cutoff,candidates_per_arm=full,
              decode_flops=base['decode_flops'],inference_budgets=proxy['inference_budgets'],
              source_proxy_plan_sha256=digest(ASYMMETRIC/'plan.json'),
              accounting='Archived seed-0 arms were trained separately. Count the prefix once as in the asymmetric proxy.')
    assert plan['train_flops']==proxy['virtual_train_flops']
    if PLAN.exists():
        assert read_json(PLAN)==plan
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        atomic_json(PLAN,plan)
    print('PLAN',full,len(batches)-len(old_batches),plan['incremental_flops'],plan['train_flops'],flush=True)


def train():
    import torch
    from cim_high import cim_train as trainer

    plan=read_json(PLAN)
    spec=plan['spec']
    archived=plan['old_short']
    assert digest(Path(archived['path']))==archived['sha256']
    old=read_json(Path(archived['path']))
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and 'H100' in torch.cuda.get_device_name()
    assert torch.__version__==old['identity']['torch']
    for path, expected in old['identity']['sha256'].items():
        assert digest(ROOT/path)==expected, path
    batches=continuation(spec,old['identity']['spec'])
    assert len(batches)==spec['updates']
    assert batches[archived['updates']-1][1]==batches[archived['updates']][0]==archived['cutoff_row']
    SHORT.mkdir(parents=True,exist_ok=True)
    sources=(Path(__file__),PLAN)
    checkpoint=SHORT/'resume.pt'
    if not checkpoint.exists() and not (SHORT/'complete.json').exists():
        reference=Path(archived['checkpoint'])
        assert reference.stat().st_size==archived['checkpoint_bytes']
        state=torch.load(reference,map_location='cpu',weights_only=False)
        assert state['identity']==old['identity'] and state['completed']==old['updates']==archived['updates']
        assert state['snapshots']==old['snapshots']
        assert all(k in state for k in ('model','optimizer','torch_rng','cuda_rng','np_rng','python_rng'))
        files=(Path(training.__file__),Path(trainer.__file__),ROOT/'upstream/train.py',
               ROOT/'reproduction/cim_common.py',*sources)
        state['identity']=dict(spec=spec,data=plan['data'],torch=torch.__version__,attention='SDPA',calibration=True,
                               sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in files})
        trainer.atomic_torch(checkpoint,state)
        del state
        print('CONTINUE_ARCHIVED_SHORT',archived['updates'],archived['cutoff_row'],len(old['snapshots']),flush=True)
    training.train_cycles(spec,batches,SHORT,plan['data'],'m2-s0-balanced',trainer,
                          old['identity']['spec']['reference_epochs'],sources,calibration=True,score_partial_cycle=False)
    result=read_json(SHORT/'complete.json')
    assert result['updates']==spec['updates'] and result['snapshots'][:len(old['snapshots'])]==old['snapshots']
    assert len(result['snapshots'])==plan['candidates_per_arm']


def candidates_from_plan(plan):
    long=Path(plan['long']['path'])
    assert digest(long)==plan['long']['sha256']
    short=read_json(SHORT/'complete.json')
    assert short['identity']['spec']==plan['spec'] and short['identity']['data']==plan['data']
    candidates=[]
    for arm,label,source in [('long','m1-s0',read_json(long)),('extended','m2-s0',short)]:
        picked=[s for s in source['snapshots'] if s['row']<=plan['cutoff_row']]
        assert [r['row'] for r in picked]==plan['spec']['cycle_ends'][:plan['candidates_per_arm']]
        candidates.extend(dict(s,id=f'{label}:c{i}',branch=arm) for i,s in enumerate(picked,1))
    return candidates


def score():
    import numpy as np
    from cim_fine.cim_select import SOLVER, greedy
    from cim_select import mixture_audit
    from cycle_start_transfer_score import ProgressFits

    plan=read_json(PLAN)
    manifest=dict(plan_sha256=digest(PLAN),short_sha256=digest(SHORT/'complete.json'),solver=SOLVER)
    target=OUT/'scores.json'
    if target.exists():
        assert read_json(target)['manifest']==manifest
        return
    candidates=candidates_from_plan(plan)
    tokens=candidates[0]['calib']['tokens']
    matrix=np.empty((len(candidates),tokens),dtype=np.float32)
    for i,s in enumerate(candidates):
        meta=s['calib']
        raw=Path(meta['path']).read_bytes()
        assert len(raw)==4*tokens and hashlib.sha256(raw).hexdigest()==meta['sha256']
        matrix[i]=np.frombuffer(raw,dtype=np.float32)
    fits=ProgressFits(matrix,[s['id'] for s in candidates],OUT/'fits')
    del matrix
    caps={I:I//plan['decode_flops'] for I in plan['inference_budgets']}
    path,trace=greedy(fits,max(caps.values()))
    atomic_json(OUT/'greedy_path.json',dict(manifest=manifest,path=path,trace=trace))
    rows=[]
    verified=set()
    for I,cap in caps.items():
        best=min(path[:cap],key=lambda r:r['loss'])
        subset,weights=zip(*[(i,w) for i,w in zip(best['subset'],best['weights'],strict=True) if w>0],strict=True)
        assert math.isclose(sum(weights),1.,abs_tol=1e-10) and len(subset)<=cap
        for i in set(subset)-verified:
            meta=candidates[i]['val']
            assert digest(Path(meta['path']))==meta['sha256']
            verified.add(i)
        audit={s:mixture_audit(candidates,subset,weights,s) for s in ('calib','val')}
        assert abs(audit['calib']['nll']-best['loss'])<1e-9
        rows.append(dict(inference_budget=I,k=len(subset),train_flops=plan['train_flops'],candidates=len(candidates),
                         validation_nll=audit['val']['nll'],calibration_nll=best['loss'],audit=audit,
                         members=[dict(id=candidates[i]['id'],branch=candidates[i]['branch'],
                                       epoch=candidates[i]['epoch'],weight=w) for i,w in zip(subset,weights,strict=True)]))
        print('SCORE_BALANCED',I,len(subset),audit['val']['nll'],flush=True)
    atomic_json(target,dict(manifest=manifest,scores=rows))


def report():
    import matplotlib
    import numpy as np
    from cycle_start_transfer_score import compare

    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    old={key:read_json(EXPERIMENT/'weighted_greedy'/key/'scores.json')['scores'] for key in ('m1','m2')}
    old['asymmetric']=read_json(ASYMMETRIC/'scores.json')['scores']
    new=read_json(OUT/'scores.json')['scores']
    counts=np.array(new[0]['audit']['val']['block_counts'])
    draws=np.random.default_rng(0).integers(0,len(counts),size=(2000,len(counts)))
    rows=[]
    for balanced,*refs in zip(new,*old.values(),strict=True):
        I=balanced['inference_budget']
        assert all(r['inference_budget']==I and r['train_flops']==balanced['train_flops'] for r in refs)
        row=dict(inference_budget=I,balanced_validation_nll=balanced['validation_nll'],balanced_k=balanced['k'],
                 balanced_extended_branch_weight=sum(s['weight'] for s in balanced['members'] if s['branch']=='extended'))
        for label,ref in zip(old,refs,strict=True):
            row.update({f'{label}_validation_nll':ref['validation_nll'],f'{label}_k':ref['k']})
            row.update({f'balanced_vs_{label}_{k}':v for k,v in compare(balanced,ref,draws,counts).items()})
        rows.append(row)
    write_csv(OUT/'comparison.csv',rows)
    atomic_json(OUT/'summary.json',dict(settings=read_json(PLAN),results=rows))
    fig,ax=plt.subplots(figsize=(8.2,4.7),layout='constrained')
    x=[r['inference_budget']/1e9 for r in rows]
    for key,label,color in [('m1','M=1 · 164','#315d87'),('m2','M=2 independent · 51+51','#7a5592'),
                            ('asymmetric','Proxy · 113+51','#a44f33'),('balanced','Proxy · 82+82','#26705a')]:
        ax.plot(x,[r[f'{key}_validation_nll'] for r in rows],color=color,label=label,marker='o')
    ax.set_xscale('log',base=2)
    ax.set_xticks(x,labels=[f'{v:g}' for v in x])
    ax.set(xlabel='Inference budget (GFLOPs/token)',ylabel='Validation NLL')
    ax.grid(axis='y',alpha=.22)
    ax.legend(frameon=False)
    fig.savefig(OUT/'comparison.png',dpi=170)
    plt.close(fig)
    print('COMPLETE_REPORT',len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    commands={'plan':freeze_plan,'train':train,'score':score,'report':report}
    parser.add_argument('mode',choices=tuple(commands))
    commands[parser.parse_args().mode]()
