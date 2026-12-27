"""All losses are validation nats/token. The bootstrap resamples fixed predictions, never seeds."""
from pathlib import Path
import json, csv
import numpy as np

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'inputs'
def read(name): return json.loads((SRC/name).read_text(encoding='utf8'))
def table(name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (ROOT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)

def vec(row): return np.array(row['rows'],dtype='float64')
def checked(row):
    assert abs(sum(row['weights'])-1)<1e-8 and min(row['weights'])>-1e-10
    assert row['gap']<=1.01e-7
    if 'rows' in row:
        assert len(row['rows'])==4882 and abs(np.mean(row['rows'])-row['val'])<1e-7
    return row

def individuals(s):
    v=np.array([x['val'] for x in s])
    c=np.array([x['cal'] for x in s])
    return dict(n=len(v),mean_individual=v.mean(),best_individual=v.min(),
                best_index_in_pool=v.argmin()+1,cal_selected_individual=v[c.argmin()],
                cal_selected_index_in_pool=c.argmin()+1)
def stats(s,r):
    v=np.array([x['val'] for x in s])
    w=np.array(r['weights'])
    assert len(w)==len(v)
    weighted=w@v
    return dict(**individuals(s),ensemble=r['val'],gain_mean=v.mean()-r['val'],
        weighted_individual=weighted,gain_weighted=weighted-r['val'],
        gain_best=min(v)-r['val'],active=(w>1e-10).sum(),ess=1/(w@w),
        calibration=r['cal'],gap=r['gap'])

data=read('long.json')
ind=read('independent.json')
scores=read('rescored.json')
runs=['keep','once11','twice','once162','once177']
full=runs+['ramp97','serial97','independent']
assert set(scores)=={'keep','once11','twice','ramp97','serial97'}
snaps={k:v['snaps'] for k,v in data.items()}
snaps['independent']=ind['seed0']['snaps']+ind['seed1']['snaps']
fits={k:{s['epoch']:s for s in v['rows']} for k,v in data.items()}
for k,v in data.items():
    fits[k][len(snaps[k])]['rows']=v['final']
    for r in v['rows']: checked(r)
fits['independent']={113:checked(ind['seed0']),226:checked(ind['joint'])}
solo={('independent',114,226):checked(ind['seed1'])}
for k,items in scores.items():
    for r in items:
        checked(r)
        b=r['last']
        if r['first']>1:
            solo[k,r['first'],b]=r
        elif b in fits[k]:
            prev=fits[k][b]
            assert abs(r['val']-prev['val'])<1e-7
            if 'rows' in prev: assert np.max(np.abs(vec(prev)-vec(r)))<1e-6
            prev['rows']=r['rows']
        else: fits[k][b]=r
for k in runs:
    assert np.allclose([v['val'] for v in snaps[k][:161]],[v['val'] for v in snaps['keep'][:161]],atol=0,rtol=0)
    assert fits[k][161]['val']==fits['keep'][161]['val']
    assert fits[k][161]['weights']==fits['keep'][161]['weights']
    if k in ['once11','twice']:fits[k][113]=fits['keep'][113]
assert np.corrcoef(vec(ind['joint']),vec(fits['serial97'][225]))[0,1]>.95

# Sample contiguous 32-row blocks jointly across all arms, preserving the short last block.
beg=np.arange(0,4882,32)
lens=np.diff(np.r_[beg,4882])
draw=np.random.default_rng(20261225).integers(0,len(beg),size=(10000,len(beg)))
freq=np.zeros((len(draw),len(beg)))
np.add.at(freq,(np.arange(len(draw))[:,None],draw),1.)
norm=freq@lens
def ci(x):
    b=np.add.reduceat(x,beg)
    lo,hi=np.percentile((freq@b)/norm,[2.5,97.5])
    return dict(low95=lo,high95=hi)
def paired(x):
    return dict(estimate=x.mean(),**ci(x))
def delta(k,a,b):
    return vec(fits[k][a])-vec(fits[k][b])

endpoints=[dict(run=k,n_source=ind['source'] if k=='independent' else data[k]['source'],
                **stats(snaps[k],fits[k][len(snaps[k])])) for k in full]
table('endpoints',endpoints)
table('checkpoints',[dict(run=k,epoch=i,**r) for k in full for i,r in enumerate(snaps[k],1)])
trajectory=[]
for k in runs:
    for t in range(161,227):
        f=fits[k][t]
        trajectory.append(dict(run=k,epoch=t,**stats(snaps[k][:t],f),
            G_since161=fits[k][161]['val']-f['val'],
            G_since193=fits[k][193]['val']-f['val'] if t>=193 else None,
            G_last8=fits[k][t-8]['val']-f['val'] if t>=169 else None))
assert len(trajectory)==330
table('trajectory',trajectory)

segments=[]
metrics={}
def compute(label,k,ends):
    prior=0
    total=0.
    for idx,b in enumerate(ends,1):
        pool=snaps[k][:b]
        f=fits[k][b]
        piece=pool[prior:]
        sl=solo.get((k,prior+1,b)) if prior else f
        row=dict(design=label,run=k,segment=idx,first=prior+1,last=b,**stats(pool,f),
                 new_weight=sum(f['weights'][prior:]),G=None,low95=None,high95=None,
                 **{'segment_'+key:val for key,val in individuals(piece).items()})
        if sl:
            row.update({'segment_'+key:val for key,val in stats(piece,sl).items()})
        if prior:
            p=fits[k][prior]
            G=p['val']-f['val']
            row.update(G=G,G_per_epoch=G/len(piece),G_previous_NLL=p['val'])
            total+=G
            if 'rows' in p and 'rows' in f:
                row.update(ci(delta(k,prior,b)))
            if sl:
                stronger=min(p['val'],sl['val'])
                row.update(improvement_from_better_segment=p['val']-stronger,
                    gain_over_better_pool=stronger-f['val'])
                better=sl if sl['val']<p['val'] else p
                row.update({'better_pool_'+key:val for key,val in ci(vec(better)-vec(f)).items()})
                assert abs(row['improvement_from_better_segment']+row['gain_over_better_pool']-G)<1e-10
        segments.append(row)
        metrics[label,k,idx]=row
        prior=b
    assert abs(total-fits[k][ends[0]]['val']+fits[k][ends[-1]]['val'])<1e-10

for k in runs:
    compute('reset_boundaries',k,[161,193,226])
    compute('equal_32',k,[161,193,225])
    compute('windows_8',k,list(range(161,226,8)))
for k in ['ramp97','serial97','independent','keep','once11','twice']:
    compute('near_half',k,[113,len(snaps[k])])
compute('true_join','serial97',[117,225])
table('segments',segments)
comparisons=[]
def contrast(label,x):
    comparisons.append(dict(contrast=label,**paired(x)))
for k,j in [('twice','keep'),('twice','once11'),('once11','keep')]:
    contrast(f'{k} minus {j} in standalone S3 NLL',vec(solo[k,194,226])-vec(solo[j,194,226]))
    for a,b in [(161,193),(193,226),(193,225),(161,226)]:
        contrast(f'{k} minus {j} in G {a}-{b}',delta(k,a,b)-delta(j,a,b))
    contrast(f'{j} minus {k} in final NLL',vec(fits[j][226])-vec(fits[k][226]))
gi=delta('independent',113,226)
rev=vec(ind['seed1'])-vec(ind['joint'])
gt=delta('serial97',117,225)
contrast('independent seed 0 then 1',gi)
contrast('independent seed 1 then 0',rev)
contrast('independent two-order mean',(gi+rev)/2)
contrast('independent minus serial97 in final NLL',vec(ind['joint'])-vec(fits['serial97'][225]))
contrast('serial97 true join G minus independent 0 then 1 G',gt-gi)
contrast('serial97 half G minus independent 0 then 1 G',delta('serial97',113,225)-gi)
contrast('serial97 true join G minus independent order mean G',gt-(gi+rev)/2)
contrast('independent minus serial97 in gain over better pool',gi-vec(solo['serial97',118,225])+vec(fits['serial97'][225]))
table('contrasts',comparisons)
if __name__=='__main__':
    for d in segments:
        if d['design'] in ('true_join','near_half','reset_boundaries') and d['G'] is not None:
            print(d['design'],d['run'],d['segment'],*(f'{d[k]:.6f}' if d.get(k)!=None else '-' for k in ['G','low95','high95','segment_ensemble','gain_over_better_pool']))
    for item in comparisons:print(item['contrast'],*(round(x,6) for x in list(item.values())[1:]))
