"""Re-select weighted ensembles after restricting the archived d9 proxy pools."""
import argparse
import hashlib
import json
from pathlib import Path

from cim_common import atomic_json, digest
from cycle_budget_d9_m import OUT as EXPERIMENT, PLAN as TRAINING_PLAN, read_json, write_csv
from cycle_budget_d9_shared_proxy import OUT as PROXY

OUT = PROXY / 'branch_ablation'
ARMS = ('long_only', 'two_short')


def pool(arm):
    proxy = read_json(PROXY/'plan.json')
    training = read_json(TRAINING_PLAN)
    assert digest(TRAINING_PLAN) == proxy['training_plan_sha256']
    prefix = proxy['prefix_flops']
    long, short = proxy['branches']
    same_length = short['cutoff_row']
    cutoffs = {'long_only': (long['cutoff_row'], None), 'two_short': (same_length, same_length)}[arm]
    selected = []
    cycle_flops = 0
    for recipe, branch, cutoff in zip((case['trajectories'][0] for case in training['cases']),
                                      proxy['branches'], cutoffs, strict=True):
        if cutoff is None:
            continue
        assert recipe['label'] == branch['label']
        manifest = Path(recipe.get('archived_manifest', EXPERIMENT/recipe['label']/'complete.json'))
        assert digest(manifest) == branch['manifest_sha256']
        train = read_json(manifest)
        spec = recipe['spec']
        assert train['identity']['spec'] == spec and train['identity']['data'] == training['data']
        cycle_flops += (cutoff-spec['prefix_rows'])*spec['row_flops']
        for i, snapshot in enumerate(train['snapshots'],1):
            if spec['prefix_rows'] < snapshot['row'] <= cutoff:
                selected.append(dict(snapshot,id=f"{recipe['label']}:c{i}",branch=branch['arm']))
    count = {'long_only': long['snapshots'], 'two_short': 2*short['snapshots']}[arm]
    assert len(selected) == count
    return selected, prefix+cycle_flops, proxy


def score(arm):
    import numpy as np
    from cim_fine.cim_select import SOLVER, greedy
    from cim_select import mixture_audit
    from cycle_start_transfer_score import ProgressFits

    source, compute, proxy = pool(arm)
    destination = OUT/arm
    manifest = dict(arm=arm, proxy_plan_sha256=digest(PROXY/'plan.json'), source_sha256=digest(Path(__file__)),
                    solver=SOLVER, candidates=len(source), train_flops=compute)
    scores_path = destination/'scores.json'
    if scores_path.exists():
        assert read_json(scores_path)['manifest'] == manifest
        return
    destination.mkdir(parents=True,exist_ok=True)
    cached = (PROXY/'fits', EXPERIMENT/'weighted_greedy/m1/fits', EXPERIMENT/'weighted_greedy/m2/fits')

    class ArchivedFits(ProgressFits):
        def _fit(self, subset):
            indices = sorted(subset)
            names = [self.ids[i] for i in indices]
            key = hashlib.sha256(json.dumps([SOLVER,names],sort_keys=True).encode()).hexdigest()
            for folder in cached:
                file = folder/f'{key}.json'
                if not file.exists():
                    continue
                fit = read_json(file)
                assert fit['ids'] == names and fit['solver'] == SOLVER and fit['gap'] <= SOLVER['gap_tol']
                assert abs(self.loss(indices,fit['weights'])-fit['loss']) < 1e-9
                return dict(fit,subset=indices)
            return super()._fit(indices)

    tokens = source[0]['calib']['tokens']
    matrix = np.empty((len(source),tokens),dtype=np.float32)
    for i, snapshot in enumerate(source):
        meta = snapshot['calib']
        data = Path(meta['path']).read_bytes()
        assert meta['tokens']==tokens and len(data)==4*tokens and hashlib.sha256(data).hexdigest()==meta['sha256']
        matrix[i] = np.frombuffer(data,dtype=np.float32)
    fits = ArchivedFits(matrix,[s['id'] for s in source],destination/'fits')
    del matrix
    caps = {I: min(len(source), I//proxy['decode_flops']) for I in proxy['inference_budgets']}
    path, trace = greedy(fits,max(caps.values()))
    atomic_json(destination/'greedy_path.json',dict(manifest=manifest,path=path,trace=trace))
    rows = []
    verified = set()
    for I, cap in caps.items():
        chosen = min(path[:cap], key=lambda item:item['loss'])
        support, weights = zip(*[(i,w) for i,w in zip(chosen['subset'],chosen['weights'],strict=True) if w>0],strict=True)
        assert 0<len(support)<=cap and abs(sum(weights)-1)<1e-10
        for index in set(support)-verified:
            meta = source[index]['val']
            file = Path(meta['path'])
            assert file.stat().st_size==4*meta['tokens'] and digest(file)==meta['sha256']
            verified.add(index)
        audit = {split:mixture_audit(source,support,weights,split) for split in ('calib','val')}
        assert abs(audit['calib']['nll']-chosen['loss'])<1e-9
        rows.append(dict(inference_budget=I,k=len(support),candidates=len(source),train_flops=compute,
                         actual_inference_flops=len(support)*proxy['decode_flops'],
                         validation_nll=audit['val']['nll'],calibration_nll=audit['calib']['nll'],audit=audit,
                         members=[dict(id=source[i]['id'],branch=source[i]['branch'],epoch=source[i]['epoch'],weight=w)
                                  for i,w in zip(support,weights,strict=True)]))
        atomic_json(destination/'scored_budgets.json',dict(manifest=manifest,scores=rows))
        print('SCORE',arm,I,len(support),audit['val']['nll'],flush=True)
    atomic_json(scores_path,dict(manifest=manifest,scores=rows))
    print('COMPLETE_SCORE',arm,len(source),len(rows),flush=True)


def report():
    import matplotlib
    import numpy as np
    from cycle_start_transfer_score import compare

    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    complete = read_json(PROXY/'scores.json')['scores']
    ablations = [read_json(OUT/arm/'scores.json')['scores'] for arm in ARMS]
    counts = np.array(complete[0]['audit']['val']['block_counts'])
    draws = np.random.default_rng(0).integers(0,len(counts),size=(2000,len(counts)))
    rows=[]
    for control, *trials in zip(complete,*ablations,strict=True):
        row=dict(inference_budget=control['inference_budget'],full_proxy_k=control['k'],
                 full_proxy_validation_nll=control['validation_nll'],full_proxy_train_flops=control['train_flops'])
        for arm,trial in zip(ARMS,trials,strict=True):
            assert trial['inference_budget']==control['inference_budget']
            row.update({f'{arm}_{key}':trial[key] for key in ('k','validation_nll','calibration_nll','train_flops','candidates')})
            row.update({f'{arm}_vs_full_{key}':value for key,value in compare(trial,control,draws,counts).items()})
        row.update({f'long_only_vs_two_short_{key}':value for key,value in compare(trials[0],trials[1],draws,counts).items()})
        rows.append(row)
    write_csv(OUT/'comparison.csv',rows)
    atomic_json(OUT/'summary.json',dict(rows=rows,selection='Exhaustive forward greedy with joint calibration weight fitting',
                                       compute='Re-accounted compute, saved predictions used for both ablations'))
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.2),layout='constrained')
    x=[r['inference_budget']/1e9 for r in rows]
    for label,key,color in [('Full proxy (113 + 51)','full_proxy','#26705a'),
                            ('Long only (113)','long_only','#315d87'),
                            ('Two short (51 + 51)','two_short','#a44f33')]:
        y=[r[f'{key}_validation_nll'] for r in rows]
        axes[0].plot(x,y,color=color,label=label,marker='o')
        axes[1].plot(x,[v-r['full_proxy_validation_nll'] for v,r in zip(y,rows,strict=True)],color=color,marker='o')
    for axis in axes:
        axis.set_xscale('log',base=2)
        axis.set_xticks(x,labels=[f'{v:g}' for v in x])
        axis.set_xlabel('Inference budget (GFLOPs/token)')
        axis.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Validation NLL')
    axes[1].set_ylabel('Validation NLL increase vs. full proxy')
    axes[0].legend(frameon=False)
    fig.savefig(OUT/'comparison.png',dpi=165)
    plt.close(fig)
    print('COMPLETE_REPORT',len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('score','report'))
    parser.add_argument('arm',nargs='?',choices=ARMS)
    args=parser.parse_args()
    if args.mode=='score':
        score(args.arm)
    else:
        report()
