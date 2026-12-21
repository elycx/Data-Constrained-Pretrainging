"""Paired validation comparison with the existing capped and uncapped M=2 baselines."""
import csv
import os
import numpy as np
from audit import OUT, audit, interval, read, atomic_json

if __name__=='__main__':
    paper=OUT.parent/'paper_u10_c1e18'
    with (paper/'diagnostics/decode_matched.csv').open() as stream:
        cap=next(r for r in csv.DictReader(stream) if r['M']=='2')
    snapshots=read(OUT/'cycle/progress.json')['snapshots']
    fit=read(OUT/'comparison.json')['score']
    metrics,rows=audit(OUT/'cycle',snapshots,fit)
    data=dict(job=os.environ['SLURM_JOB_ID'],new=metrics)
    for name,path,ref in [
        ('m2_cap',OUT/'m2_cap_rows.json',float(cap['validation_nll'])),
        ('m2_paper',paper/'matched-m2/paper_rows.json',read(paper/'matched-m2/score.json')['validation_nll'])]:
        baseline=np.array(read(path))
        assert baseline.shape==rows.shape and abs(baseline.mean()-ref)<1e-6
        delta=baseline-rows
        data[name]=dict(baseline=float(baseline.mean()),gain_nats=float(delta.mean()),
                        paired_text_only_ci95={str(size):interval(delta,size) for size in (8,32)})
    print(data)
    atomic_json(OUT/'paired_m2.json',data)
