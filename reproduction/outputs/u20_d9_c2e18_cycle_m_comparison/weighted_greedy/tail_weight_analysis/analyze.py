import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt

OUT = Path(__file__).resolve().parent
G = OUT.parent / 'm1'
RUN = OUT.parent.parent / 'm1-s0' / 'complete.json'
QUARTERS = ((1, 41), (42, 82), (83, 123), (124, 164))


def read(path):
    return json.loads(path.read_text())


def cycle(name):
    label, number = name.split(':c')
    assert label == 'm1-s0'
    return int(number)


def pairs_from_cache(path, snapshots):
    anchor = cycle(path['path'][0]['ids'][0])
    solver = path['manifest']['solver']
    paired = []
    for partner in sorted(set(snapshots) - {anchor}):
        names = [f'm1-s0:c{i}' for i in sorted((anchor, partner))]
        key = hashlib.sha256(json.dumps([solver, names], sort_keys=True).encode()).hexdigest()
        pair = read(G/'fits'/f'{key}.json')
        assert pair['ids'] == names and pair['gap'] <= solver['gap_tol']
        assert math.isclose(sum(pair['weights']), 1.0, abs_tol=1e-10)
        loss = pair['loss']
        paired.append(dict(partner_cycle=partner, pair_calibration_nll=loss,
                           anchor_calibration_improvement=path['path'][0]['loss']-loss,
                           weights={cycle(i): w for i, w in zip(names, pair['weights'], strict=True)}))
    assert min(p['pair_calibration_nll'] for p in paired) == path['path'][1]['loss']
    return anchor, paired


def prediction_mixtures(snapshots, split, choices):
    uses = defaultdict(list)
    for label, weights in choices.items():
        assert math.isclose(sum(weights.values()), 1.0, abs_tol=1e-10)
        for c, w in weights.items():
            uses[c].append((label, w))
    size = next(iter(snapshots.values()))[split]['tokens']
    mixed = {label:np.zeros(size, dtype=np.float64) for label in choices}
    for c, members in uses.items():
        source = snapshots[c][split]
        file = Path(source['path'])
        assert source['tokens'] == size and file.stat().st_size == size*4
        logp = np.memmap(file, dtype=np.float32, mode='r')
        for start in range(0, size, 262144):
            stop = min(size, start+262144)
            p = np.exp(logp[start:stop],dtype=np.float64)
            for label, w in members:
                mixed[label][start:stop] += w*p
    return {label:-np.log(probs) for label, probs in mixed.items()}


def conditional_impact(reference, alternative):
    gain = reference-alternative
    bins = np.quantile(reference,[.2,.4,.6,.8])
    groups = np.searchsorted(bins,reference,side='right')
    return [dict(fifth=i+1,tokens=int((groups==i).sum()), mean_gain=float(gain[groups==i].mean()))
            for i in range(5)]


def normalized(weights, lo, hi):
    chosen = {c:w for c,w in weights.items() if lo<=c<=hi}
    total = math.fsum(chosen.values())
    return {c:w/total for c,w in chosen.items()}


def plot(anchor, pairs, quarters, result):
    fig,axes = plt.subplots(1,2,figsize=(11.2,4.5),layout='constrained',width_ratios=(1.5,1))
    a,b = axes
    for row,color in zip(quarters,('#527692','#84a6b9','#7f7195','#ad563b'),strict=True):
        lo,hi = row['cycles']
        selected = [p for p in pairs if lo<=p['partner_cycle']<=hi]
        a.scatter([p['partner_cycle'] for p in selected],[p['pair_calibration_nll'] for p in selected],s=9,color=color,alpha=.78)
        a.hlines(row['median_pair_calibration_nll'],lo,hi,color=color,lw=1.5)
    a.axvline(123.5,color='#929ba2',lw=.9,ls='--')
    a.set(title=f'Pair each candidate with cycle {anchor}',xlabel='Partner cycle',ylabel='Calibration NLL · 2 snapshots')
    a.grid(axis='y',alpha=.2)
    impacts=result['full_vs_non_tail_by_non_tail_nll_fifth']
    values=[v['mean_gain'] for v in impacts]
    b.bar(range(1,6),values,color=['#1a776d' if v>=0 else '#ad563b' for v in values])
    b.axhline(0,color='#626a72',lw=.75)
    b.set(title='Adding the late snapshots',xlabel='Token groups by non-tail NLL (easy → hard)',
          ylabel='Validation NLL improvement (nats)',xticks=range(1,6))
    b.grid(axis='y',alpha=.2)
    fig.suptitle('D9 M=1 · Why the last quarter earns substantial ensemble weight',fontsize=13)
    fig.savefig(OUT/'tail_complementarity.png',dpi=170)
    plt.close(fig)


def main():
    run=read(RUN)
    snapshots=dict(enumerate(run['snapshots'],1))
    assert len(snapshots)==164
    greedy=read(G/'greedy_path.json')
    assert hashlib.sha256(RUN.read_bytes()).hexdigest()==greedy['manifest']['training_sha256'][0]
    anchor,pairs=pairs_from_cache(greedy,snapshots)
    assert len(pairs)==163 and anchor==3
    reference=min((p for p in pairs if p['partner_cycle']<=123),key=lambda p:p['pair_calibration_nll'])
    unrestricted=min(pairs,key=lambda p:p['pair_calibration_nll'])
    original,=(row for row in read(G/'scores.json')['scores'] if row['inference_budget']==4_800_000_000)
    weights={cycle(row['id']):row['weight'] for row in original['members']}
    assert len(weights)==original['k']==30
    early=normalized(weights,1,123)
    tail=normalized(weights,124,164)
    choices=dict(anchor={anchor:1.0},partner_late={unrestricted['partner_cycle']:1.0},
                 pair_early=reference['weights'],pair_late=unrestricted['weights'],
                 full=weights,non_tail=early,tail=tail)
    val=prediction_mixtures(snapshots,'val',choices)
    vals={name:float(p.mean()) for name,p in val.items()}
    assert abs(vals['full']-original['validation_nll'])<1e-10
    assert abs(vals['anchor']-snapshots[anchor]['val']['nll'])<1e-10
    quarters=[]
    for lo,hi in QUARTERS:
        selected=[p for p in pairs if lo<=p['partner_cycle']<=hi]
        quarters.append(dict(cycles=[lo,hi],median_pair_calibration_nll=statistics.median(
            p['pair_calibration_nll'] for p in selected),best_pair=min(selected,key=lambda p:p['pair_calibration_nll'])))
    result=dict(anchor_cycle=anchor,quarters=quarters,top10_partner_cycles=[p['partner_cycle'] for p in sorted(
        pairs,key=lambda p:p['pair_calibration_nll'])[:10]],best_pair_without_last_quarter=reference,
        best_pair_all_cycles=unrestricted,validation_nll=vals,chosen_k_full=30,chosen_k_non_tail=len(early),
        tail_weight=math.fsum(w for c,w in weights.items() if c>=124),
        tail_beats_non_tail_token_fraction=float((val['tail']<val['non_tail']).mean()),
        late_partner_beats_anchor_token_fraction=float((val['partner_late']<val['anchor']).mean()),
        pair_late_vs_anchor_by_anchor_nll_fifth=conditional_impact(val['anchor'],val['pair_late']),
        full_vs_non_tail_by_non_tail_nll_fifth=conditional_impact(val['non_tail'],val['full']))
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'pair_candidates.csv').open('w',newline='') as stream:
        fields=['partner_cycle','pair_calibration_nll','anchor_calibration_improvement']
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(pairs)
    plot(anchor,pairs,quarters,result)
    print('COMPLETE_TAIL_ANALYSIS',vals,flush=True)


if __name__=='__main__':
    main()
