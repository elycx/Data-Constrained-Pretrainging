"""Compare low-dimensional transfer rules using within-cell calibration comparisons."""
from q1_recipe import OUT,arch,FIELDS,epochs,peaks,recommend
import csv,collections,json,math,os
from pathlib import Path
import numpy as np
BASE=OUT.parents[1]

def write(name,rr):
    tmp=OUT/(name+'.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    tmp.replace(OUT/name)

def load():
    data={};sources=['q1_joint','u10_frequency','u10_power','u10_power_next','u10_power_third']
    for src in sources:
        for line in csv.DictReader((BASE/src/'scores.csv').open()):
            if line['job'] in data:
                prior=data[line['job']]
                assert line['key']==prior['key'] and abs(float(line['validation'])-prior['val'])<1e-11
                continue
            r=json.loads((BASE/src/line['key']/'result.json').read_text());c=r['config']
            U,C=c.get('U',10**7),c.get('C',10**18)
            n,rf=arch(c['depth']);R=epochs(U,C,rf)
            assert n==c['N'] and c['flops']==C//rf*rf and c['epochs']==int(R)
            assert c['seed']==0 and len(r['weights'])==c['epochs'] and r['gap']<=1e-7
            assert np.allclose(peaks(U,n,R,c['lr'],c['wd']),[c['peak_lr'],c['peak_wd']],atol=1e-12,rtol=0)
            assert str(r['job'])==line['job'] and abs(r['calibration_nll']-float(line.get('cal',line.get('calibration'))))<1e-11
            data[line['job']]=dict(source=src,key=c['key'],job=line['job'],U=U,C=C,N=n,depth=c['depth'],R=R,row_flops=rf,
                y=float(line['y']),A=float(line.get('A',1)),q=float(line.get('q',1)),lr=c['lr'],wd=c['wd'],
                peak_lr=c['peak_lr'],peak_wd=c['peak_wd'],cal=r['calibration_nll'],val=r['validation_nll'])
    return list(data.values())

def group(rr):
    g=collections.defaultdict(list)
    for r in rr:g[r['U'],r['C'],r['N']].append(r)
    return [sorted(g[k],key=lambda r:r['cal']) for k in sorted(g)]
def vec(r):return np.array([r['y'],r['A'],math.log(r['lr']),math.log(r['wd'])])
def unpack(v):return [*v[:2],*np.exp(v[2:])]
def cell(g):
    r=g[0]
    return dict(**{k:r[k] for k in ['U','C','N','depth','R','row_flops']},n=len(g),
                varied=','.join(k for k in FIELDS if len(set(x[k] for x in g))>1),
                **{k:r[k] for k in [*FIELDS,'peak_lr','peak_wd','cal','val','job']})
def features(r,method):
    u,c,n=np.log2([r['U']/1e7,r['C']/1e18,r['N']/64806912])
    t=math.log2(r['R']/120)
    return np.array({'pooled':[1.],'logR':[1,t],'hinge':[1,np.clip(t,0,1)],
                     'UCN':[1,u,c,n],'C/U':[1,c-u]}[method])

def fit(groups,method,temperature=0):
    # Weighted regression of the within-cell minimizers. No vote for a fixed coordinate.
    X=np.stack([features(g[0],method) for g in groups]);co=[]
    for j,k in enumerate(FIELDS):
        Y=[];W=[]
        for g in groups:
            vals=np.array([vec(r)[j] for r in g])
            e=np.array([r['cal']-g[0]['cal'] for r in g])
            Y.append(vals[0] if temperature==0 else np.average(vals,weights=np.exp(-e/temperature)))
            W.append(math.sqrt(len(set(vals))-1))
        assert sum(W)>0
        norm=X.T*np.array(W)
        reg=np.zeros((X.shape[1],X.shape[1]))
        if method=='UCN':reg[1:,1:]=np.eye(3)
        co.append(np.linalg.pinv(norm@X+reg)@(norm@Y))
    return np.array(co)

def evaluate(groups):
    folds=[];summary=[]
    for mode in ['budget','depth','cell']:
        def code(g):
            r=g[0];return {'budget':(r['U'],r['C']),'depth':r['N'],'cell':(r['U'],r['C'],r['N'])}[mode]
        for method in ['pooled','logR','C/U','UCN','hinge','soft']:
            for g in groups:
                train=[h for h in groups if code(h)!=code(g)]
                kind='hinge' if method=='soft' else method
                co=fit(train,kind,.001 if method=='soft' else 0)
                x=co@features(g[0],kind)
                # Nearest tested point in a fixed metric. Never use either test score to break ties.
                scales=np.array([.10,.10,.12,.15])
                selected=min(g,key=lambda r:(np.linalg.norm((vec(r)-x)/scales),r['key']))
                best=g[0];pred=unpack(x)
                errors={k+'_err':abs(pred[j]-best[k]) if len(set(t[k] for t in g))>1 else None for j,k in enumerate(FIELDS)}
                folds.append(dict(mode=mode,method=method,U=best['U'],C=best['C'],depth=best['depth'],n=len(g),
                   best=best['key'],choice=selected['key'],cal_regret=selected['cal']-best['cal'],val_delta=selected['val']-best['val'],
                   **{k+'_pred':pred[j] for j,k in enumerate(FIELDS)},**errors))
            test=folds[-len(groups):]
            loss=np.array([r['cal_regret'] for r in test])
            mae={k+'_mae':float(np.mean([r[k+'_err'] for r in test if r[k+'_err']!=None])) for k in FIELDS}
            summary.append(dict(mode=mode,method=method,hits=int(np.sum(loss==0)),cells=len(test),mean_regret=float(np.mean(loss)),
                 max_regret=float(np.max(loss)),mean_val_delta=float(np.mean([r['val_delta'] for r in test])),**mae))
    write('folds.csv',folds);write('cv.csv',summary)
    return summary
def main():
    assert os.getenv('SLURM_JOB_ID')
    rr=load();write('observations.csv',rr)
    linear=[r for r in rr if r['q']==1]
    sets=group(linear);groups=[g for g in sets if len(g)>1]
    assert len(rr)==76 and len(linear)==53 and len(groups)==7
    print('total, q=1, cells, compared',len(rr),len(linear),len(sets),len(groups))
    all_groups=group(rr)
    assert [g[0]['key'] for g in sets]==[g[0]['key'] for g in all_groups]
    co=fit(groups,'hinge');soft=fit(groups,'hinge',.001)
    model=dict(count=len(linear),cells=[cell(g) for g in sets],coefficients=co.tolist(),
       soft=soft.tolist(),parameters=['y','A','log(lr)','log(wd)'],basis=['1','clip(log2(R/120),0,1)'])
    print('coefficients',co,'soft',soft)
    for R in [73,113,146,180,226]:
        print(R,*np.round(unpack(co@features(dict(U=1e7,C=1e18,N=64806912,R=R),'hinge')),5))
    for x in evaluate(groups):
        if x['mode']!='cell':print(x['mode'],x['method'],x['hits'],*[round(x[k],6) for k in ['mean_regret','max_regret','mean_val_delta','y_mae','A_mae','lr_mae','wd_mae']])
    estimates=[]
    for g in sets:
        r=cell(g);v=recommend(r['U'],r['C'],r['N'],model=model)
        estimates.append(dict(**r,**{'fit_'+k:x for k,x in v['fit'].items()}))
    write('cells.csv',estimates)
    tmp=OUT/'model.tmp'; tmp.write_text(json.dumps(model,indent=2));tmp.replace(OUT/'model.json')
    from q1_values import main as export_absolute
    export_absolute()
if __name__=='__main__':main()
