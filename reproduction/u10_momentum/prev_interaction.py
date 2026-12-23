"""2 x 2 interaction and identical-epoch, unweighted snapshot comparisons."""
import numpy as np
from audit import interval
from train import read,atomic_json
from prev_grid import GRID,old
import csv
import itertools
names=['s97_d95','s98_d95','s97_d98','s98_d98']
rows={n:np.array(read((old.D if n=='s97_d95' else GRID/n)/'rows.json')) for n in names}
change=(rows['s97_d98']-rows['s98_d98'])-(rows['s97_d95']-rows['s98_d95'])
result={'interaction':{'contrast':'(s97_d98 - s98_d98) - (s97_d95 - s98_d95)','delta':float(change.mean()),'ci95':interval(change,32)},'snapshots':{}}
with (GRID/'all_epochs.csv').open() as f: epochs=list(csv.DictReader(f))
for name in names+['s98_d97']:
    s=[r for r in epochs if r['name']==name and int(r['epoch'])>97]
    assert len(s)==129
    groups={}
    for prev,cur in itertools.product(('stable','decay'),repeat=2):
        a=[r for r in s if r['prev']==prev and r['stage']==cur]
        groups[prev+'_'+cur]=dict(count=len(a),nll=float(np.mean([float(r['val']) for r in a])),weight=sum(float(r['weight']) for r in a))
    result['snapshots'][name]=groups
    print(name,[(k,v['count'],round(v['nll'],6),round(v['weight'],4)) for k,v in groups.items()])
print(result['interaction'])
atomic_json(GRID/'interaction.json',result)
