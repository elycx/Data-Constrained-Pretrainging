"""Re-score unchanged NLL artifacts in float64; preserve original official scores."""
import csv
import json
import sys
from run import OUT, UPSTREAM, configurations

source=(UPSTREAM/'score.py').read_text()
old='calib_nll = np.concatenate(calib).astype(np.float32)'
assert source.count(old)==1
source=source.replace(old,'calib_nll = np.concatenate(calib).astype(np.float64)')
differences=[]
for arm,(elr,wd) in configurations().items():
    path=OUT/arm/'audit_scores_float64.csv'
    for members in (1,2):
        sys.argv=[str(UPSTREAM/'score.py'),'-U','10','-d','6','-R','16','-M',str(members),
                  '-elr',str(elr),'-wd',str(wd),'--runs-csv',str(OUT/arm/'runs.csv'),
                  '--scores-csv',str(path)]
        exec(compile(source,str(UPSTREAM/'score.py'),'exec'),{'__name__':'__main__'})
    with (OUT/arm/'scores.csv').open() as f: original={int(x['M']):x for x in csv.DictReader(f)}
    with path.open() as f:
        for row in csv.DictReader(f):
            oldrow=original[int(row['M'])]
            differences.append(dict(arm=arm,members=int(row['M']),original_strategy=oldrow['strategy'],
                                    audit_strategy=row['strategy'],original_val_nll=float(oldrow['val_loss']),
                                    audit_val_nll=float(row['val_loss']),
                                    delta_nats=float(row['val_loss'])-float(oldrow['val_loss'])))
(OUT/'analysis'/'score_audit.json').write_text(json.dumps(differences,indent=2)+'\n')
print(json.dumps(differences,indent=2))
