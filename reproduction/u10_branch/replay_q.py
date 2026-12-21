"""Replay frozen q schedules from row zero, with separate, job-specific outputs."""
import argparse
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import q1_joint as q
import q1_pair as pair
import q1_reset as reset
from q1_reset_report import baselines
from q1_recipe import arch

ROOT = q.OUT.parent
SERIES = ('q1_joint', 'q08_tune', 'q12_tune', 'q1_3e18', 'u20_q10_tune')
PAIRS = {'pair10': (pair.HALF, pair.FULL),
         'pair20': ('u20_d12_l115_w85_a90_y35', 'double_d12_l115_w85_a90_y35')}


def configs():
    cases = {}
    for series in SERIES:
        for file in sorted((ROOT/series).glob('*/config.json')):
            if file.parent.name == 'prefix':
                continue
            c = q.read(file)
            n, rf = arch(c['depth'])
            assert c['N'] == n and c['flops'] == c['rows'] * rf
            assert c['leading'] + c['epochs'] * c['E'] == c['rows']
            assert len(c['stages']) == c['epochs'] and c['stages'].count('decay') == c['decays']
            assert c['stages'].index('decay')+1 == c['first'] and c['batch'] == 30
            assert c['data'] == q.read(q.data(c['U']).parent/'data_manifest.json')
            cases[f'{series}/{file.parent.name}'] = dict(c, reuse=0)
    for half, full in PAIRS.values():
        for key in (half, full):
            q.audit(cases['q1_joint/'+key])
    plan = q.read(reset.OUT/'plan.json')
    baselines(plan)
    assert plan['first'] == cases['q1_joint/'+pair.HALF]
    assert list(reset.segments(plan['first']))[200:] == list(reset.segments(plan['second']))
    assert plan['total_flops'] == plan['first']['flops'] + plan['second']['flops']
    return cases


def main():
    cases = configs()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['list','check','plan','train'])
    parser.add_argument('case', nargs='?', default='reset10', choices=['reset10',*PAIRS,*cases])
    args = parser.parse_args()
    if args.mode == 'list':
        for key,c in cases.items():
            print(key,c['U'],c['C'],c['N'],c['q'],c['lr'],c['wd'],c['A'],c['y'])
        return
    if args.mode == 'check':
        print('Verified',len(cases),'schedules and archived baselines')
        return
    key = args.case
    if key == 'reset10':
        plan = reset.plan()
    else:
        if key in PAIRS:
            half, full = PAIRS[key]
            cfg = cases['q1_joint/'+half]
            groups = [dict(cfg,seed=i,key=f'seed{i}') for i in (0,1)]
        else:
            groups = [cases[key]]
        for split, meta in groups[0]['data'].items():
            assert q.digest(q.data(groups[0]['U'])/f'{split}.bin') == meta['sha256']
        plan = dict(groups=groups, total_flops=sum(c['flops'] for c in groups))
    print('Verified data for',key,plan['total_flops'],'FLOPs')
    if args.mode == 'plan':
        return

    job = os.environ['SLURM_JOB_ID']
    root = Path(os.environ.get('Q_REPLAY_ROOT',q.ROOT/'.q-replay'))
    dest = root/key/job
    dest.mkdir(parents=True,exist_ok=False)
    q.atomic_json(dest/'plan.json',plan)
    print('Outputs',dest)
    if key == 'reset10':
        with patch.object(reset,'OUT',dest):
            reset.run()
        return

    with tempfile.TemporaryDirectory(prefix='q-replay-',dir='/tmp') as tmp:
        records = []
        for c in groups:
            pack = Path(tmp)/c['key']
            _, snaps = reset.stage(c,dest/c['key'],pack)
            records.append(dict(config=c,snapshots=snaps,path=str(pack)))
        if key in PAIRS:
            from q1_pair_score import compare
            compare(dest,q.OUT,half,full,records)
        else:
            with patch.object(q.engine,'role',q.role):
                q.engine.score(c,dest,pack,snaps)


if __name__ == '__main__':
    main()
