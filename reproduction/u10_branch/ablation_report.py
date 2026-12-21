"""Fixed contrasts of the four ablations, paired by held-out text block."""
import csv
import os
import numpy as np
from ablation import CELLS, ROOT, SPEC, OUT, IDS, read, digest, atomic_json, predictions
from audit import interval


def write(name,rows):
    path=ROOT/name
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def report():
    table=[]
    vectors={}
    members={}
    contrasts=[]
    for cell,settings in CELLS.items():
        folder=ROOT/'scores'/cell
        summary=read(folder/'score.json')
        assert summary['stamp']['design']==digest(SPEC) and summary['cell']==cell
        vectors[cell]={}
        seq=read(folder/'sequences.json')
        members[cell]=predictions(cell)[1]
        for key,r in summary['results'].items():
            assert r['gap']<=1e-7 and len(r['weights'])==117
            x=np.asarray(seq[key])
            assert x.shape==(4882,) and abs(x.mean()-r['validation_nll'])<1e-10
            vectors[cell][key]=x
            table.append(dict(cell=cell,**settings,pool=key,**{k:v for k,v in r.items() if k!='weights'}))
    def contrast(pool,name,x):
        lo,hi=interval(x,32)
        low8,high8=interval(x,8)
        contrasts.append(dict(pool=pool,contrast=name,gain_nats=float(x.mean()),
                              ci32_lo=lo,ci32_hi=hi,ci8_lo=low8,ci8_hi=high8))
    for pool in ['decay58','joint116','all117']:
        a,b,c,d=[vectors[k][pool] for k in ['fixed100','fixed50','shift100','shift50']]
        changes={'shift_retain100':a-c,'shift_retain50':b-d,'halve_fixed':a-b,'halve_shifted':c-d,
                 'average_shift':((a-c)+(b-d))/2,'average_halve':((a-b)+(c-d))/2,
                 'interaction':(c-d)-(a-b),'combined':a-d}
        for name,x in changes.items():
            contrast(pool,name,x)
    for cell,v in vectors.items():
        contrast(cell,'add_stable58',v['decay58']-v['joint116'])
        contrast(cell,'add_resume64',v['joint116']-v['all117'])
    selected=min((r for r in table if r['pool']=='decay58'),key=lambda r:r['calibration_nll'])
    best=selected['cell']
    val=vectors[best]['decay58']
    m2=OUT.parent/'paper_u10_c1e18/matched-m2/paper_rows.json'
    for name,path in [('m2_unrestricted',m2),('m2_capped',OUT/'m2_cap_rows.json')]:
        contrast('selected_decay58',name,np.asarray(read(path))-val)
    pairs=[]
    for i,anchor in enumerate(IDS):
        assert all(members[k][i]['anchor']==anchor for k in CELLS)
        pairs.append(dict(anchor=anchor,shift=members['shift50'][i]['shift'],
                          shuffle_seed=members['shift50'][i]['shuffle_seed'],
                          **{k:members[k][i]['val']['nll'] for k in CELLS}))
    write('branches.csv',pairs)
    write('scores.csv',table)
    write('contrasts.csv',contrasts)
    atomic_json(ROOT/'summary.json',dict(job=os.environ['SLURM_JOB_ID'],design=digest(SPEC),
                                         selected_decay58=best,scores=table,contrasts=contrasts))
    print('SELECTED by calibration',best,'NLL',val.mean(),flush=True)
    for row in contrasts:
        print(row,flush=True)


if __name__=='__main__':
    report()
