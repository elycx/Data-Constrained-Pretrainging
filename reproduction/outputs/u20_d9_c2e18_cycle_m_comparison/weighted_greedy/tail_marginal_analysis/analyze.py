import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / 'm1'
RUN = OUT.parent.parent / 'm1-s0/complete.json'
THRESHOLD = 123
QUARTERS = ((1,41),(42,82),(83,123),(124,164))
LAGS = (1,5,10,20)


def read(path):
    return json.loads(path.read_text())


def weights(fit):
    return {int(name.split(':c')[1]):w for name,w in zip(fit['ids'],fit['weights'],strict=True) if w>0}


def find_trial(previous, candidate, solver):
    names = [f'm1-s0:c{i}' for i in sorted(set(previous)|{candidate})]
    digest = hashlib.sha256(json.dumps([solver,names],sort_keys=True).encode()).hexdigest()
    fit=read(BASE/'fits'/f'{digest}.json')
    assert fit['ids']==names and fit['gap']<=solver['gap_tol']
    return fit


def decisions(path):
    chosen=path['path']
    rows=[]
    mixtures=[]
    for i,(previous,current) in enumerate(zip(chosen,chosen[1:]),2):
        support = {j+1 for j in previous['subset']}
        added, = {j+1 for j in current['subset']}-support
        if added<=THRESHOLD:
            continue
        other = min((find_trial(support,j,path['manifest']['solver'])
                     for j in range(1,THRESHOLD+1) if j not in support),key=lambda fit:fit['loss'])
        alternative,=set(weights(other))-support
        previous_tail=sum(j>THRESHOLD for j in support)
        indices=list(range(len(mixtures),len(mixtures)+3))
        mixtures.extend(weights(fit) for fit in (previous,current,other))
        rows.append(dict(k=i,tail_already_selected=previous_tail,chosen_cycle=added,
                         best_non_tail_cycle=alternative,calib_gain_chosen=previous['loss']-current['loss'],
                         calib_gain_best_non_tail=previous['loss']-other['loss'],
                         calib_advantage_chosen=other['loss']-current['loss'],indices=indices))
    return rows,mixtures


def read_inputs(snapshots):
    maps={}
    for j,snap in enumerate(snapshots,1):
        record=snap['val']
        path=Path(record['path'])
        assert path.stat().st_size==record['tokens']*4
        maps[j]=np.memmap(path,dtype=np.float32,mode='r')
    return maps


def held_out(maps, mixtures):
    ids=sorted({i for mix in mixtures for i in mix})
    matrix=np.array([[m.get(i,0.) for i in ids] for m in mixtures],dtype=np.float64)
    assert np.allclose(matrix.sum(axis=1),1,rtol=0,atol=1e-10)
    size=len(maps[ids[0]])
    sums=np.zeros(len(mixtures),dtype=np.float64)
    for start in range(0,size,65536):
        block=np.stack([maps[i][start:start+65536] for i in ids])
        p=np.exp(block,dtype=np.float64)
        sums-=np.log(matrix@p).sum(axis=1)
    return sums/size


def within_quarter(maps):
    length=2048
    n=len(maps[1]); assert n%length==0
    rows=np.linspace(0,n//length-1,128,dtype=int)
    tokens={i:np.asarray(array.reshape(-1,length)[rows],dtype=np.float64).ravel() for i,array in maps.items()}
    result=[]
    for start,end in QUARTERS:
        for lag in LAGS:
            gaps=[]
            for i in range(start,end-lag+1):
                half_delta=(tokens[i]-tokens[i+lag])*0.5
                # Equal-weight member NLL minus probability-mixture NLL for this pair.
                gaps.append(float(np.log(np.cosh(half_delta)).mean()))
            result.append(dict(first_cycle=start,last_cycle=end,lag=lag,pairs=len(gaps),
                               median_equal_weight_gain=statistics.median(gaps)))
    return result, len(rows)*length


def main():
    path=read(BASE/'greedy_path.json')
    assert hashlib.sha256(RUN.read_bytes()).hexdigest()==path['manifest']['training_sha256'][0]
    snapshots=read(RUN)['snapshots']
    assert len(snapshots)==164
    rows,mixtures=decisions(path)
    assert len(rows)==13
    maps=read_inputs(snapshots)
    nlls=held_out(maps,mixtures)
    for row in rows:
        prev,chosen,alt=[float(nlls[i]) for i in row.pop('indices')]
        row.update(val_nll_chosen=chosen,val_nll_best_non_tail=alt,val_gain_chosen=prev-chosen,
                   val_gain_best_non_tail=prev-alt,val_advantage_chosen=alt-chosen)
    original=[r for r in read(BASE/'scores.json')['scores'] if r['k']==30][0]
    assert abs(rows[-1]['val_nll_chosen']-original['validation_nll'])<1e-10
    print('HELD_OUT_COMPLETE',[(r['k'],r['val_advantage_chosen']) for r in rows],flush=True)
    within,tokens=within_quarter(maps)
    output=dict(val_tokens_for_within_quarter=tokens,within_quarter=within,late_addition_comparisons=rows)
    (OUT/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    with (OUT/'late_additions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('COMPLETE',within,flush=True)


if __name__=='__main__':
    main()
