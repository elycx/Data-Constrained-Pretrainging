"""Compute member NLL and the gain from averaging probabilities with identical weights."""
import json, csv, math, shutil
from pathlib import Path

here = Path(__file__).resolve().parent
paper = here.parent
worktree = Path('/home/xcyle/.codex/worktrees/a3c9/project/reproduction/outputs/u10_refine')
bulk = Path('/cfs/homes/xcyle/project_artifacts/u10_refine')
read = lambda p: json.loads(p.read_text())
stats = []
def summarize(label,weights,nll,loss):
    assert math.isclose(sum(weights),1,abs_tol=1e-9) and min(weights)>=0
    mean = sum(w*x for w,x in zip(weights,nll,strict=True))
    stats.append(dict(label=label,active=sum(w>1e-10 for w in weights),
                      inverse_sum_squared_weights=1/sum(w*w for w in weights),
                      weighted_member_nll=mean,mixing_gain=mean-loss,validation_nll=loss))

for wd in [100,90,80]:
    name=f'lr090_wd{wd:03}'
    dest=bulk/name/'cycle' if wd!=100 else here.parents[1]/'u10_trunk_scaling_law/c10/d10'/name/'cycle'
    trial=read(worktree/name/'audit.json')
    record=read(dest/'complete.json')
    row=trial['best']
    anchors=list(range(row['first'],row['last']+1))
    assert trial['fit']['ids']==[f'd10-{name}@{i}' for i in anchors]
    nll={s['anchor']:s['val']['nll'] for s in record['snapshots'] if s['role']=='end'}
    summarize(name,trial['fit']['weights'],[nll[i] for i in anchors],row['validation_nll'])

for m in [1,2,3]:
    label=f'matched-m{m}'
    s=read(paper/label/'score.json')
    lookup={}
    for seed in range(m):
        key=f'{label}-s{seed}'
        for snap in read(paper/key/'completed.json')['snapshots']:
            lookup[key+'@'+str(snap['cycle'])]=snap['validation']['nll']
    nll=[lookup[k] for k in s['ids']]
    summarize(label,s['weights'],nll,s['validation_nll'])
    if m==2:
        summarize('matched-m2-simplex',s['simplex']['weights'],nll,s['simplex']['validation_nll'])
        cap=read(next((worktree/label/'cap_fits').glob('*.json')))
        row=next(r for r in csv.DictReader((worktree/'decode_matched.csv').open()) if r['M']=='2')
        assert abs(cap['loss']-float(row['calibration_nll']))<1e-9
        summarize('matched-m2-cap',cap['weights'],[lookup[k] for k in cap['ids']],float(row['validation_nll']))
with (here/'decomposition.csv').open('w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=list(stats[0]))
    out.writeheader()
    out.writerows(stats)
for f in ['grid_best.csv','decode_matched.csv','grid_all.csv']:
    shutil.copyfile(worktree/f,here/f)
with (worktree/'paired.csv').open() as f,(here/'paired.csv').open('w',newline='') as g:
    reader=csv.DictReader(f)
    writer=csv.DictWriter(g,fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(row for row in reader if row['a']=='lr090_wd080' and row['block_rows']=='32')
