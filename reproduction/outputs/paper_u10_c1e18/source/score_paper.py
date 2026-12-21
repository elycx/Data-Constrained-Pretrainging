"""Reassemble the upstream score.py inputs, then also fit the unconstrained simplex."""
import csv, sys, hashlib, runpy, tempfile, os
from pathlib import Path
import numpy as np
from paper import OUT,BULK,PLAN,ROOT,read,digest,atomic_json
from cim_fine.cim_select import Fits

def score(index):
    plan=read(PLAN)
    upstream=ROOT/'upstream/score.py'
    assert digest(upstream)==plan['source'][str(upstream)]
    mode=['nominal','matched'][index//3]
    m=index%3+1
    label=f'{mode}-m{m}'
    jobs=[x for x in plan['jobs'] if x['mode']==mode and x['M']==m]
    assert [x['seed'] for x in jobs]==list(range(m))
    dest=OUT/label
    dest.mkdir(exist_ok=True)
    target=dest/'score.json'
    if target.exists():
        assert read(target)['plan']==digest(PLAN)
        return
    ids=[]
    with tempfile.TemporaryDirectory(dir=os.getenv('SLURM_TMPDIR')) as temp:
        work=Path(temp)
        with (work/'runs.csv').open('w') as meta:
            writer=csv.writer(meta)
            writer.writerow(['U','d','R','seed','eLR','WD','path'])
            for j in jobs:
                run=j['name']
                folder=work/run
                folder.mkdir()
                completed=read(OUT/run/'completed.json')
                assert completed['identity']==dict(cfg=j,sha=digest(PLAN))
                rows=completed['snapshots']
                assert len(rows)==j['base_cycles']
                info={}
                for split,key in [('calib','calibration'),('val','validation')]:
                    count=(plan['data'][split]['tokens']-1)//2048*2048
                    info[split+'_tokens']=count
                    with (folder/f'{split}_nll.f16').open('wb') as joined:
                        for i,row in enumerate(rows,1):
                            assert row['cycle']==i and row[key]['tokens']==count
                            path=BULK/run/'snapshots'/f'cycle_{i:03d}'/f'{split}_nll.f16'
                            block=path.read_bytes()
                            assert len(block)==2*count and hashlib.sha256(block).hexdigest()==row[key]['sha256']
                            joined.write(block)
                ids.extend([f'{run}@{i+1}' for i in range(len(rows))])
                atomic_json(folder/'args.json',info)
                writer.writerow([10,j['depth'],j['base_epochs'],j['seed'],j['elr'],j['wd'],folder])
        sys.argv=[str(upstream),'-U','10','-d',str(j['depth']),'-R',str(j['base_epochs']),'-M',str(m),
                  '--runs-csv',str(work/'runs.csv'),'--scores-csv',str(work/'scores.csv')]
        ns=runpy.run_path(str(upstream),run_name='__main__')
        n=len(ids)
        assert n==ns['n']
        w=np.zeros(n)
        w[ns['rows']]=ns['w']/ns['w'].sum()
        score=dict(plan=digest(PLAN),mode=mode,M=m,job=os.environ['SLURM_JOB_ID'],ids=ids,
                   strategy=ns['strategy'],calibration_nll=float(ns['calib_loss']),validation_nll=float(ns['loss']),
                   k=len(ns['rows']),weights=w.tolist(),script=digest(Path(__file__)))
        fit=Fits(-ns['calib_nll'],ids,dest/'fits')
        assert fit.backend=='cpu'
        sol=fit.fit(list(range(n)))
        weights=np.array(sol['weights'])
        assert sol['gap']<=1e-7 and sol['loss']<=score['calibration_nll']+1e-6
        del fit
        for method,vec in [('paper',w),('simplex',weights)]:
            mix=np.zeros(len(ns['val'][0]))
            for weight,v in zip(vec,ns['val'],strict=True):
                if weight>0:mix+=weight*np.exp(-v.astype(np.float64))
            loss=-np.log(mix)
            if method=='paper':
                assert abs(loss.mean()-score['validation_nll'])<1e-6
            else:
                score['simplex']=dict(calibration_nll=sol['loss'],validation_nll=float(loss.mean()),
                                      k=int((vec>1e-10).sum()),weights=vec.tolist(),gap=sol['gap'])
            atomic_json(dest/f'{method}_rows.json',loss.reshape(-1,2048).mean(1).tolist())
        atomic_json(target,score)
        print('SCORED',label,score['validation_nll'],score['simplex']['validation_nll'])
if __name__=='__main__':score(int(os.environ['SLURM_ARRAY_TASK_ID']))
