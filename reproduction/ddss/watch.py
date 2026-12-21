"""Lightweight Slurm dispatcher. Admit work against worst-case wall limits, including retries."""
from search import *
import fcntl, shutil, statistics, traceback, sys

def ranked(stage):
    return sorted([read(p) for p in OUT.glob(f'*/result_{stage}.json')],key=lambda x:x['unlimited']['calibration_nll'])

def state(rows):
    live=[r for r in rows if active(r)]
    results={}
    for stage in ['28','60','96','full']:
        results[stage]=[dict(id=q['id'],cal=q['unlimited']['calibration_nll'],val=q['unlimited']['validation_nll']) for q in ranked(stage)]
    status=dict(updated=datetime.now().astimezone().isoformat(),hours=sum(map(charged,rows))/3600,
        upper_hours=bound(rows)/3600,free_gb=shutil.disk_usage(OUT).free//10**9,
        live=[(r['id'],r['trial'],r['stage'],r['state']) for r in live],results=results,
        jobs=rows)
    save(OUT/'status.json',status)
    return status

def release_temp(name,discard=False):
    # Only ephemeral restart buffers for these new trials. Never touch predictions or results.
    folder=OUT/name/'cycle/work'
    ptr=folder/'restart.json'
    if not ptr.exists():return
    current=read(ptr)['slot']
    if discard:
        save(folder/'retired.json',dict(pointer=read(ptr),reason='screened out using calibration'))
        ptr.unlink()
    for slot in [0,1]:
        p=folder/f'restart_{slot}.pt'
        if (discard or slot!=current) and p.exists():
            with p.open('r+b') as f:f.truncate(0)
            p.unlink()

def tick():
    rows=ledger()
    live=[r for r in rows if active(r)]
    busy={r['trial'] for r in live}
    stats=state(rows)
    if (OUT/'pause').exists():return False
    if (OUT/'final.json').exists():return True
    first=ranked('28')
    second=ranked('60')
    full=ranked('full')
    done={r['id'] for r in full}
    for rank,r in enumerate(first):
        name=r['id']
        if name not in busy:
            release_temp(name,discard=rank>=10 and not (OUT/name/'result_60.json').exists())
    for name in done-busy:release_temp(name)
    # Do not start another screen if space for its rolling buffers is not available.
    free=shutil.disk_usage(OUT).free/1e9
    if free<12:
        print('LOW_SPACE',free,flush=True)
        return False
    used=subprocess.check_output(['sinfo','-p','dev','-h','-O','gresused:80'],text=True)
    import re
    m=re.search(r'h100:(\d+)',used)
    vacancies=max(0,8-int(m.group(1))) if m else 0
    def part():
        cnt={part:sum(active(r) and r['partition']==part for r in rows) for part in ('dev','gpu')}
        if sum(cnt.values())>=10:return None
        waiting=sum(r['partition']=='dev' and r['state']=='PENDING' for r in rows)
        if cnt['dev']<8 and (waiting<vacancies or cnt['dev']<5):return 'dev'
        if cnt['gpu']<8:return 'gpu'
        return None
    def offer(name,stage,mins,hold=0):
        pool=part()
        if pool is None or name in busy or bound(rows)+mins*60+90+hold>CAP:return False
        submit(rows,name,stage,mins,pool)
        busy.add(name)
        return True
    # Reassign only our still-pending jobs, never signal an executing step.
    if vacancies and not any(r['partition']=='dev' and r['state']=='PENDING' for r in live):
        pending=[r for r in live if r['partition']=='gpu' and r['state']=='PENDING'
                 and sum(t['trial']==r['trial'] and t['stage']==r['stage'] for t in rows)<=4]
        if pending:
            ids=[r['id'] for r in pending[:vacancies]]
            subprocess.run(['scancel','--state=PENDING',*ids],check=False)
            print('REROUTE_PENDING',ids,flush=True)
            return False
    prev={(r['trial'],r['stage']) for r in rows}
    for name,stage in sorted(prev,key=lambda k:k[1]=='28'):
        if name in busy or (OUT/name/f'result_{stage}.json').exists():continue
        tried=[r for r in rows if r['trial']==name and r['stage']==stage]
        if sum(bool(r['tres']) for r in tried)>=3:
            if stage!='28':raise RuntimeError('repeated failure '+name)
            continue
        saved=OUT/name/'cycle/work/restart.json'
        pos=read(saved)['row']/E-35 if saved.exists() else 0
        left=(113.65 if stage=='full' else int(stage))-pos
        minutes=math.ceil(max(0,left)*2.08)+(18 if stage=='full' else 10)
        offer(name,stage,minutes,0 if stage=='full' else (4800 if stage=='96' else 9200))
    if len([r for r in rows if r['state'] in ('FAILED','OUT_OF_MEMORY')])>=3 and not first:
        raise RuntimeError('inspect repeated failures')
    if not (OUT/'promote.json').exists():
        initial_names=[f'b{n:02d}' for n in range(24)]
        taken={a for a,b in prev if b=='28'}
        # Protect 8 continuations, a full winner and recovery overhead.
        reserve=8*78*60+160*60
        while part() and free>24 and bound(rows)+68*60+90+reserve<=CAP and len(taken)<44:
            todo=[a for a in initial_names if a not in taken]
            if todo:name=todo[0]
            elif len(first)>=16:
                index=len(taken)-24
                name=f'r{index:02d}'
                if not (OUT/name/'trial.json').exists():
                    params,parent=refinement(index,first)
                    config(name,'refine '+parent,params)
            else:break
            if not offer(name,'28',68,reserve):break
            taken.add(name)
            free-=7.5
        state(rows)
        if any(active(r) for r in rows):return False
        if not {'original','linear'}<=done:raise RuntimeError('controls incomplete')
        assert len(first)>=8
        leaders=[a['id'] for a in first[:10]]
        n=min(10,(CAP-bound(rows)-160*60)//(78*60+90))
        assert n>=2
        save(OUT/'promote.json',leaders[:n])
    leaders=read(OUT/'promote.json')
    for name in leaders:
        if (name,'60') not in prev:
            offer(name,'60',78,160*60)
    state(rows)
    if any(active(r) for r in rows):return False
    if any((name,'60') not in prev for name in leaders):return False
    if not second:raise RuntimeError('no finalists')
    # Spend spare compute on a closer proxy for the 113.65-epoch target.
    if not (OUT/'longlist.json').exists():
        count=min(5,(CAP-bound(rows)-80*60)//(85*60+90))
        save(OUT/'longlist.json',[q['id'] for q in second[:count]] if count>=2 else [])
    extended=read(OUT/'longlist.json')
    for name in extended:
        if (name,'96') not in prev:
            offer(name,'96',85,80*60)
    state(rows)
    if any(active(r) for r in rows):return False
    if any((name,'96') not in prev for name in extended):return False
    finalists=ranked('96') if extended else second
    assert len(finalists)==(len(extended) or len(leaders))
    if not (OUT/'selected.json').exists():
        phase='96' if extended else '60'
        save(OUT/'selected.json',dict(winner=finalists[0]['id'],selection='minimum calibration NLL after '+phase+' epochs',ranking=stats['results'][phase]))
    winner=read(OUT/'selected.json')['winner']
    if winner not in done:
        if not offer(winner,'full',55 if extended else 150):raise RuntimeError('winner reserve')
    # The winner is frozen before these optional full-length sensitivity runs.
    if extended:
        for candidate in finalists[1:]:
            name=candidate['id']
            if (name,'full') not in prev:
                offer(name,'full',50,hold=0 if winner in done else 25*60)
    state(rows)
    if any(active(r) for r in rows):return False
    if not {'linear','original',winner}<=done:raise RuntimeError('incomplete')
    subprocess.run([sys.executable,str(SRC/'report.py')],check=True)
    return True

if __name__=='__main__':
    with (OUT/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('WATCH',os.getpid(),datetime.now().isoformat(),flush=True)
        while True:
            try:
                if tick():
                    print('COMPLETE',flush=True)
                    break
            except subprocess.CalledProcessError as exc:print('RETRY',exc,flush=True)
            time.sleep(75)
