"""Plot the actual epoch trajectory of the seed-0 64-epoch run."""
import csv
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from budget64 import BASE
from run import ROOT

folder=BASE/'k64'
args_paths=list((folder/'single/runs').glob('*/args.json'))
assert len(args_paths)==1
info=json.loads(args_paths[0].read_text())
job=json.loads((folder/'slurm_job.json').read_text())['job_id']
pattern=r'step (\d+)/1280 \| epoch ([\d.]+) \| train loss ([\d.]+)'
train={int(step)//info['steps_per_epoch']:float(loss)
       for step,epoch,loss in re.findall(pattern,(ROOT/f'slurm-{job}.out').read_text())}
assert sorted(train)==list(range(1,65))
snaps={s['step']//info['steps_per_epoch']:s for s in info['snapshots']}
assert sorted(snaps)==list(range(33,65))
rows=[dict(epoch=e,train_last_batch_nll=train[e],
           validation_nll=snaps[e]['val_loss'] if e in snaps else None,
           calibration_nll=snaps[e]['calib_loss'] if e in snaps else None) for e in range(1,65)]
with (BASE/'single64_learning_curve.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
fig,(ax,bx)=plt.subplots(2,1,figsize=(9,7.5))
epochs=list(train)
ax.plot(epochs,[train[e] for e in epochs],color='tab:green',label='Training NLL: last optimizer batch of each epoch')
for key,label,color in [('val_loss','Validation','tab:blue'),('calib_loss','Calibration','tab:orange')]:
    ax.plot(list(snaps),[s[key] for s in snaps.values()],color=color,label=label)
ax.axvspan(1,32,color='gray',alpha=.1)
ax.set(xlabel='Epoch',ylabel='NLL (nats)',title='One training trajectory: seed 0, 64-epoch recipe',xlim=(1,64))
ax.legend(fontsize=8); ax.grid(alpha=.2)
for key,label,color in [('val_loss','Validation','tab:blue'),('calib_loss','Calibration','tab:orange')]:
    bx.plot(list(snaps),[s[key] for s in snaps.values()],marker='o',markersize=3,color=color,label=label)
best=min(snaps,key=lambda e:snaps[e]['calib_loss'])
bx.axvline(best,ls='--',color='gray',label=f'Lowest measured calibration NLL: epoch {best}')
bx.annotate(f"epoch {best}: val {snaps[best]['val_loss']:.6f}",
            (best,snaps[best]['val_loss']),xytext=(40,4.606),arrowprops=dict(arrowstyle='->',color='gray'),fontsize=9)
bx.set(xlabel='Epoch',ylabel='Held-out NLL (nats)',title='Measured snapshots only: epochs 33-64',xlim=(32.5,64.5))
bx.legend(fontsize=8); bx.grid(alpha=.2)
fig.text(.5,.015,'Epochs 1-32 have no held-out evaluations. Training points are batch estimates, not full training-set means.',
         ha='center',fontsize=9)
fig.tight_layout(rect=(0,.035,1,1))
fig.savefig(BASE/'single64_learning_curve.png',dpi=180)
fig.savefig(BASE/'single64_learning_curve.pdf')
print(json.dumps(dict(best_measured_calibration_epoch=best,validation_nll_at_that_epoch=snaps[best]['val_loss'],
                     final_validation_nll=snaps[64]['val_loss']),indent=2))
