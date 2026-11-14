"""Summarize equal-update experiments, including prior k=0 and k=8 pilots."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from budget32 import BASE, CASES, OUT

def selected(report,m):
    return float(next(r['val_loss'] for r in report['calibration_selected_snapshot_scores'] if int(r['M'])==m))

rows=[]
old=json.loads((OUT/'results.json').read_text())['transfer']
fork=json.loads((OUT/'fork20_shared8/results.json').read_text())
for label,k,r,report,m in [('2x16',0,16,old,2),('k8',8,20,fork,2)]+[
    (case,0 if case=='single32' else int(case[1:]),32 if case=='single32' else (32+int(case[1:]))//2,
     json.loads((BASE/case/'results.json').read_text()),1 if case=='single32' else 2) for case in CASES]:
    rows.append(dict(case=label,shared_epochs=k,member_epochs=r,members=m,
                     final_single_mean_nll=report['final_single_mean_nll'],
                     final_equal_ensemble_nll=report['final_equal_ensemble_nll'],
                     calibrated_snapshot_nll=selected(report,m),
                     ensemble_gain_nats=report['ensemble_gain_nats'],
                     final_ppl=report['final_equal_ensemble_ppl'],model_epochs=32))
(BASE/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
with (BASE/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig,ax=plt.subplots(figsize=(9,5.6))
forks=sorted((row for row in rows if row['members']==2),key=lambda row:row['shared_epochs'])
for key,label in [('final_equal_ensemble_nll','Final equal ensemble'),('calibrated_snapshot_nll','Calibration-selected snapshot ensemble')]:
    ax.plot([x['shared_epochs'] for x in forks],[x[key] for x in forks],marker='o',label=label)
single=next(row for row in rows if row['members']==1)
ax.axhline(single['final_equal_ensemble_nll'],ls='--',color='gray',label='1 x 32 final')
ax.axhline(single['calibrated_snapshot_nll'],ls=':',color='black',label='1 x 32 calibrated snapshots')
ax.set(xlabel='Shared prefix (epochs)',ylabel='Validation NLL (nats; lower is better)',title='Equal training budget: 32 model-epochs')
# Align member length R with the fork axis using R=(32+k)/2.
# The single 32-epoch run is the k=32 endpoint (zero-length branches).
single_rows=sorted(rows,key=lambda row:row['member_epochs'])
ax.plot([2*x['member_epochs']-32 for x in single_rows],
        [x['final_single_mean_nll'] for x in single_rows],
        marker='s',color='tab:green',label='Final single model (mean of 2 members; 1 at R=32)')
ax.set_xticks([0,8,16,20,24,28,32])
member_axis=ax.secondary_xaxis('top',functions=(lambda k:16+k/2,lambda r:2*r-32))
member_axis.set_xticks([16,20,24,26,28,30,32])
member_axis.set_xlabel('Member training length R (epochs)')
ax.legend(fontsize=8); ax.grid(alpha=.2)
fig.tight_layout(); fig.savefig(BASE/'comparison.png',dpi=180); fig.savefig(BASE/'comparison.pdf')
print(json.dumps(rows,indent=2))
