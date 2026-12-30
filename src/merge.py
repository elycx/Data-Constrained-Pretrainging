"""Validate completed ensemble exports. Preserve seed strata and reject duplicate points."""
import argparse
import csv
import importlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
import sys

from inputs import ROOT, REF, digest
from search import decide
from grid import micro_options


def merge(directories):
    seen, groups = {}, defaultdict(dict)
    runtime = None
    batches = {}
    for folder in directories:
        manifest = json.loads((folder/'manifest.json').read_bytes())
        files = manifest['files']
        profile = manifest.get('runtime')
        if not profile or profile.get('attention')!='FA3' or profile.get('dynamic') is not False or profile.get('autocast')!='bfloat16':
            raise ValueError(f'Expected a BF16 static FA3 run in {folder}')
        if runtime is None:
            runtime = profile
        if profile != runtime:
            raise ValueError('Mismatched FA3 environments')
        if files.get('src/training_recipe.py',files.get('training_recipe.py')) != digest(ROOT/'src/training_recipe.py'):
            raise ValueError(f'Old or unrecognized recipe in {folder}')
        with (folder/'ensemble.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        if not rows:
            raise ValueError(f'Empty export {folder}')
        u,seed=int(rows[0]['U']),int(rows[0]['seed'])
        if manifest['seed']!=seed or manifest.get('U',u)!=u:
            raise ValueError('Seed or U mismatch')
        data=manifest['data']
        expected=REF['nested']['sha256'][str(u//10**6)]
        if manifest.get('train_sha256',data.get('train'))!=expected:
            raise ValueError('Different training set')
        for k in ('calib','val'):
            sha=data[k] if isinstance(data[k],str) else data[k]['sha256']
            if sha!=REF['splits'][k]['sha256']:
                raise ValueError('Different evaluation split')
        os.environ.update(LS_RUNS=str(folder),LS_U=str(u//10**6),LS_SEED=str(seed))
        cp=importlib.reload(sys.modules['campaign']) if 'campaign' in sys.modules else importlib.import_module('campaign')
        for row in rows:
            d,li,i,j=(int(row[x]) for x in ('depth','LI','i','j'))
            model=manifest['models'][str(d)]
            if model['batch']!=cp.MICRO[d]:
                raise ValueError('Wrong microbatch')
            options=model.get('candidates',[model['batch']])
            if 'candidates' in model and (options!=list(micro_options(d)) or 'microbatch' not in row):
                raise ValueError('Missing or incompatible microbatch policy')
            batch=int(row.get('microbatch',model['batch']))
            if batch not in options or batches.setdefault((u,seed,d),batch)!=batch:
                raise ValueError('Inconsistent microbatch for depth')
            row['microbatch']=batch
            a=round(float(row['A'])*100)
            if manifest.get('depth') not in (None,d):
                raise ValueError('Outside assigned depth')
            _,budget=cp.point(d,li,a,i,j)
            for key,val in budget.items():
                if isinstance(val,float):
                    valid=math.isclose(float(row[key]),val,rel_tol=1e-12)
                else:
                    valid=str(val)==row[key]
                if not valid:
                    raise ValueError(f'Unexpected {key} for {row["id"]}')
            identity=(u,seed,d,li,a,i,j)
            if identity in seen:
                raise ValueError(f'Duplicate {identity} in {folder} and {seen[identity]}')
            if not (0<=float(row['gap'])<=1e-7 and all(math.isfinite(float(row[k])) for k in ('dev_nll','test_nll','val_nll'))):
                raise ValueError('Invalid score')
            seen[identity]=folder
            groups[identity[:5]][i,j]=row

    for cell,points in sorted(groups.items()):
        result=decide({key:row['dev_nll'] for key,row in points.items()})
        if result['status']!='stop':
            print('Incomplete',cell,'needs',result['need'],file=sys.stderr)
            continue
        yield points[result['best']]


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks disabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='+')
    args=parser.parse_args()
    winners=list(merge(args.folders))
    if winners:
        keys=['id','U','seed','N','depth','microbatch','LS','LI','A','i','j','lr_multiplier','peak_wd','elr',
              'C_actual','snapshots','dev_nll','test_nll','val_nll','gap']
        out=csv.DictWriter(sys.stdout,fieldnames=keys,extrasaction='ignore',lineterminator='\n')
        out.writeheader()
        out.writerows(winners)
    else:
        sys.exit('No complete searches to export')
