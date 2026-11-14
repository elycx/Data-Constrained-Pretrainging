"""Report final-snapshot singles / probability ensembles separately from snapshot selection."""
import csv
import json
from pathlib import Path
import numpy as np
from run import OUT, configurations

report = {}
for arm in configurations():
    with (OUT/arm/'runs.csv').open() as f:
        rows = list(csv.DictReader(f))
    if sorted(int(r['seed']) for r in rows) != [0,1]:
        raise SystemExit(f'{arm}: expected exactly seeds 0,1')
    final = []
    for r in sorted(rows,key=lambda r:int(r['seed'])):
        folder=Path(r['path'])
        info=json.loads((folder/'args.json').read_text())
        if len(info.get('snapshots',[]))!=8:
            raise SystemExit(f'Incomplete run: {folder}')
        n=info['val_tokens']
        if (folder/'val_nll.f16').stat().st_size != 8*n*2:
            raise SystemExit(f'Invalid NLL file: {folder}')
        final.append(np.memmap(folder/'val_nll.f16',dtype=np.float16,mode='r',shape=(8,n))[-1].astype(np.float64))
    singles=[float(x.mean()) for x in final]
    mix=float((np.log(2)-np.logaddexp(-final[0],-final[1])).mean())
    with (OUT/arm/'scores.csv').open() as f:
        selected=list(csv.DictReader(f))
    report[arm]=dict(final_single_nll=singles,final_single_mean_nll=float(np.mean(singles)),
                     final_equal_ensemble_nll=mix,final_equal_ensemble_ppl=float(np.exp(mix)),
                     ensemble_gain_nats=float(np.mean(singles))-mix,
                     calibration_selected_snapshot_scores=selected)
report['transfer_gain_nats_single_mean']=report['fixed']['final_single_mean_nll']-report['transfer']['final_single_mean_nll']
report['transfer_gain_nats_ensemble']=report['fixed']['final_equal_ensemble_nll']-report['transfer']['final_equal_ensemble_nll']
(OUT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
