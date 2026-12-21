"""Compare one versus two seeds at fixed snapshot count, using saved held-out predictions."""
import hashlib, json, os, subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
BULK = Path('/cfs/homes/xcyle/project_artifacts/u10_refine')
TRUNK = BULK / 'lr090_wd080/cycle'
read = lambda p: json.loads(p.read_text())
score = read(PAPER/'matched-m2/score.json')
assert score['strategy']=='last54-fitted'
out = dict(job=os.environ['SLURM_JOB_ID'])
def loss(p):
    assert np.isfinite(p).all() and p.min()>0
    return float(-np.log(p).mean())

def summarize(label, frames, weights, expected):
    # Six sufficient sums, with even/odd partitions of the same 54 epochs.
    p = np.zeros((3,9998336), dtype=np.float64)
    members = []
    for i,x in enumerate(frames):
        assert x.shape == p.shape[1:]
        members.append(float(-x.mean()))
        np.exp(x,out=x)
        p[i%2] += x/27
        p[2] += weights[i]*x
    assert len(members)==54 and abs(sum(weights)-1)<1e-9
    out[label] = dict(members=float(np.mean(members)),equal54=loss((p[0]+p[1])/2),
                      even27=loss(p[0]),odd27=loss(p[1]),weighted=loss(p[2]))
    if expected is not None:
        assert abs(loss(p[2])-expected)<1e-6
    print(label,out[label],flush=True)
    return p

def paper_frames(name, records):
    for s in records:
        path = BULK/name/'snapshots'/('cycle_%03d'%s['cycle'])/'val_nll.f16'
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==s['validation']['sha256']
        yield -np.frombuffer(raw,np.float16).astype(np.float64)

def branch_frames(records):
    with (TRUNK/'val.f32.zst').open('rb') as f:
        for s in records:
            meta=s['val']
            f.seek(meta['offset'])
            raw=subprocess.run(['zstd','-dq','-c'],input=f.read(meta['bytes']),stdout=subprocess.PIPE,check=True).stdout
            x=np.frombuffer(raw,np.uint8).reshape(4,-1).T.copy().view(np.float32).ravel()
            assert hashlib.sha256(x).hexdigest()==meta['sha256']
            yield x.astype(np.float64)

seeds=[]
mass=[]
for seed in range(2):
    name='matched-m2-s%d'%seed
    records=read(PAPER/name/'completed.json')['snapshots'][-54:]
    assert [s['epoch'] for s in records]==list(range(61,115))
    w=np.array(score['weights']).reshape(2,57)[seed,-54:]
    mass.append(float(w.sum()))
    seeds.append(summarize(name,paper_frames(name,records),w/w.sum(),None))
a,b=seeds
both=loss(a[2]*mass[0]+b[2]*mass[1])
assert abs(both-score['validation_nll'])<1e-6
out['weighted_two_seed']=dict(mass=mass,nll=both,between_seed_gain=sum(mass[i]*out[f'matched-m2-s{i}']['weighted'] for i in range(2))-both)
out['two_seed_equal54']=[loss((a[0]+b[1])/2),loss((a[1]+b[0])/2)]
out['two_seed_equal108']=loss((a[0]+a[1]+b[0]+b[1])/4)
out['single_seed_equal54_mean']=np.mean([out[f'matched-m2-s{i}']['equal54'] for i in range(2)])
out['diversification_gain_at_54']=float(out['single_seed_equal54_mean']-np.mean(out['two_seed_equal54']))
snaps=read(TRUNK/'complete.json')['snapshots']
selected=[s for s in snaps if 65<=s['anchor']<=122]
assert len(selected)==58 and all(s['role']=='end' for s in selected)
p=summarize('branch_last54',branch_frames(selected[-54:]),np.ones(54)/54,None)
out['branch_equal58']=loss(((p[0]+p[1])*27+sum(np.exp(v) for v in branch_frames(selected[:4])))/58)
print(json.dumps(out,indent=2))
target=HERE/'compare.json'
with target.open('x') as f:json.dump(out,f,indent=2)
