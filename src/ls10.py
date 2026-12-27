"""Generate deterministic waves or execute one assigned group. Never submits jobs."""
import argparse
import os
from pathlib import Path
import sys
from inputs import ROOT, checked_sources


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan','check','wave','run','report'])
    parser.add_argument('--u', type=int, choices=[10,20,40,80], required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--depth', type=int, help='Assign one complete depth, including all expansions')
    parser.add_argument('--wave',type=int)
    parser.add_argument('--index',type=int,help='One-based group index inside that wave')
    parser.add_argument('--assigned',action='store_true',help='Confirm exclusive ownership of this U/depth/seed')
    args=parser.parse_args()
    if args.action=='run' and (not args.assigned or not args.index or not args.wave):
        parser.error('run requires --assigned --wave N --index I')
    return args


def build_wave(cp, tasks, manifest_id):
    previous=sorted(cp.HOME.glob('wave_*.json'))
    if previous:
        last=previous[-1]
        block=read_wave(cp,last,manifest_id)
        pending=[i for i,t in enumerate(block,1) if not all(
            (cp.OUT/c['id']/'complete.json').exists() for c,b in cp.configs(t))]
        if pending:
            print(last.name,'unfinished indices',pending)
            return
    if not tasks:
        print('No more groups for this assignment')
        return
    dest=cp.HOME/f'wave_{len(previous)+1:04d}.json'
    cp.write_json(dest,dict(tasks=tasks,manifest=manifest_id))
    cp.write(dest.with_suffix('.sha'),cp.digest(dest.read_bytes())+'\n')
    print(dest.name,len(tasks),'groups')
    for i,task in enumerate(tasks,1):
        print(i, task['key'],task['depth'],task['i'],task['j'],len(task['pairs']))


def read_wave(cp,path,manifest_id):
    if cp.digest(path.read_bytes())!=path.with_suffix('.sha').read_text().strip():
        raise ValueError('Wave changed')
    record=cp.get(path)
    if record['manifest']!=manifest_id:
        raise ValueError('Wave from different environment')
    return record['tasks']


def main():
    if not __debug__:
        raise RuntimeError('Do not use python -O')
    a=parse()
    root=Path(os.environ.get('LS_RUNS',ROOT/'runs')).resolve()
    if a.depth is not None:
        root=root/f'd{a.depth}'
    os.environ.update(LS_RUNS=str(root), LS_SEED=str(a.seed), LS_U=str(a.u))
    import campaign as cp
    cp.DEPTH_FILTER=a.depth
    if a.depth is not None and a.depth not in cp.DEPTHS:
        raise ValueError('Unavailable depth')
    if a.action=='plan':
        tasks=cp.next_groups([])[0]
        for t in tasks:
            group=cp.configs(t)
            updates=cp.counts(cp.tree({c['id']:list(cp.rec.schedule(c,b['updates'],cp.U))
                                      for c,b in group}))
            print(t['key'],t['depth'],t['i'],t['j'],len(group),updates)
        return
    import fcntl
    cp.HOME.mkdir(parents=True,exist_ok=True)
    with (cp.HOME/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if a.action=='check':
            os.environ.update(CUDA_VISIBLE_DEVICES='',CIM_WEIGHT_DEVICE='cpu')
            checked_sources()
            import worker
            worker.check()
            return
        manifest=cp.HOME/'manifest.json'
        ident=cp.digest(manifest.read_bytes())
        if ident!=(cp.HOME/'preflight.ok').read_text().strip():
            raise ValueError('Missing or invalid preflight')
        spec=cp.get(manifest)
        if (spec['files']!=checked_sources() or spec['seed']!=cp.SEED
                or spec['U']!=cp.U or spec['depth']!=a.depth):
            raise ValueError('Incompatible deployment or assignment')
        if a.action in ('wave','report'):
            tasks=cp.report()
            if a.action=='wave':
                build_wave(cp,tasks,ident)
            return
        if (cp.HOME/'STOP').exists():
            raise RuntimeError('Paused')
        tasks=read_wave(cp,cp.HOME/f'wave_{a.wave:04d}.json',ident)
        if not 1<=a.index<=len(tasks):
            raise ValueError('Index outside wave')
        task=tasks[a.index-1]
        if a.depth is not None and task['depth']!=a.depth:
            raise ValueError('Outside assigned depth')
    os.environ['CIM_WEIGHT_DEVICE']='cuda'
    import worker
    try:
        worker.run(task)
    except worker.ContinueTask:
        print('Checkpoint saved. Resume the same wave and index.')
        sys.exit(75)


if __name__=='__main__':
    main()
