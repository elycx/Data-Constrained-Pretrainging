"""Apply pinned original 2610.37842 score.py selection to the latest cached runs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from run import UPSTREAM,PIN
from u10_n50_b128 import BASE,CASES,config

DEST=BASE/'official_selection'

def main():
    p=argparse.ArgumentParser();p.add_argument('--case',choices=CASES,required=True);a=p.parse_args()
    c=config(a.case);folder=DEST/a.case;folder.mkdir(parents=True,exist_ok=True)
    actual=subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip();assert actual==PIN
    original=(UPSTREAM/'score.py').read_text()
    source=original.replace('np.float32','np.float64')
    score=folder/'score_float64.py';score.write_text(source)
    runs=BASE/a.case/('single' if c['members']==1 else 'branch')/'runs.csv'
    command=[sys.executable,str(score),'-U','10','-d','8','-R',str(c['epochs']),'-M',str(c['members']),
             '-elr',str(c['eLR']),'-wd',str(c['WD']),'--runs-csv',str(runs),'--scores-csv',str(folder/'scores.csv')]
    meta=dict(case=a.case,training_config=c,upstream_commit=actual,
              original_score_sha256=hashlib.sha256(original.encode()).hexdigest(),
              executed_score_sha256=hashlib.sha256(source.encode()).hexdigest(),
              adaptation='float32 to float64 only; candidate selection, shortlist and EM unchanged',
              training_caveat='shared-prefix branches are not independently initialized trajectories',
              candidate_caveat='original per-run histories include inherited shared snapshots, as in previous official scores',
              command=command)
    (folder/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(' '.join(command),flush=True);subprocess.run(command,check=True)

if __name__=='__main__':main()
