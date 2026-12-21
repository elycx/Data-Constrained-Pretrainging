"""Independent CPU check of the U20 pair using only frozen calibration weights."""
import math
import os
import socket
from pathlib import Path

import numpy as np
from audit import interval, load
from q1_joint import OUT as history, atomic_json, read, digest
from q1_pair_archive import archive

out = history.parent / 'q1_pair_u20'
base = history / 'double_d12_l115_w85_a90_y35'
r = read(out / 'comparison.json')
s = read(out / 'selection.json')
pred = read(out / 'predictions.json')
records = [read(out / f'seed{i}/complete.json') for i in range(2)]
assert pred['shared'] or pred['host'] == socket.gethostname()
assert r['scorer'] == digest(Path(__file__).with_name('q1_pair_score.py'))
assert s['subset'] == list(range(118)) and len(list((out / 'fits').glob('*.json'))) == 1
w = np.array(s['weights']).reshape(2,59)
assert w.min() >= 0 and abs(w.sum()-1) < 1e-10
assert np.allclose(w.sum(axis=1),r['joint']['mass']) and (w>1e-10).sum(axis=1).tolist()==r['joint']['active_by_seed']
ref = read(base / 'config.json')
for i, rec in enumerate(records):
    c = rec['config']
    assert c['seed'] == i and c['q']==1 and not c['reuse']
    assert c['data']==ref['data'] and 2*c['flops']==ref['flops']
    assert [row['anchor'] for row in rec['snapshots']] == list(range(1,60))
    assert [row['role'] for row in rec['snapshots']] == c['stages']
    for j,row in enumerate(rec['snapshots']):
        assert s['ids'][59*i+j] == f"s{i}-{j+1}-{row['calib']['sha256']}"
audit = dict(job=os.environ['SLURM_JOB_ID'], flops=ref['flops'])
for split,count in [('calib',2097152),('val',9998336)]:
    mix = np.zeros(count)
    for i,rec in enumerate(records):
        with (Path(pred['paths'][i])/f'{split}.f32.zst').open('rb') as f:
            for row, weight in zip(rec['snapshots'],w[i],strict=True):
                a = load(f,row[split])
                assert len(a) == count and np.isfinite(a).all()
                if weight>0:
                    mix += weight*np.exp(a.astype(np.float64))
    rows = -np.log(mix).reshape(-1,2048).mean(1)
    audit[split] = float(rows.mean())
    assert abs(audit[split]-r['joint'][split[:3]])<1e-10
    print('Verified',split,audit[split])
assert abs(rows-np.array(read(out/'rows.json'))).max()<1e-10
baseline = np.array(read(base / 'rows.json'))
assert abs(baseline.mean()-r['baseline'])<1e-10
diff = rows-baseline
assert abs(diff.mean()-r['joint']['delta'])<1e-10
assert np.max(np.abs(np.array(interval(diff,32))-r['joint']['ci95']))<1e-10
audit.update(delta=float(diff.mean()), ppl_reduction_percent=-100*math.expm1(diff.mean()))
atomic_json(out/'audit.json',audit)
print('VERIFIED',audit)
if not pred['shared']:
    archive(out, records)
