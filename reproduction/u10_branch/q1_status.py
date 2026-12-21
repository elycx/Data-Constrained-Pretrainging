"""Lightweight progress, accounting, and audit of the matched-budget sweeps."""
from pathlib import Path
import csv,collections,datetime,math,os,subprocess,sys
from q1_large import config
from q1_joint import OUT,ROOT,BUDGET,read,atomic_json,audit,verify
def write(name,rows):
    if not rows:return
    tmp=OUT/(name+'.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    tmp.replace(OUT/name)
def run():
    jobs=read(OUT/'jobs.json')
    if os.environ.get('SLURM_JOB_ID'):
        txt=(OUT/'accounting.txt').read_text().split('\n',1)[1]
        assert {line.split('|')[0] for line in txt.splitlines()}==set(jobs)
    else:
        txt=subprocess.check_output(['sacct','-X','-nP','-j',','.join(jobs),'--format=JobID,State%30,ElapsedRaw,AllocTRES%120,ExitCode,Start,End,NodeList'],text=True)
        (OUT/'accounting.txt').write_text('JobID|State|ElapsedRaw|AllocTRES|ExitCode|Start|End|NodeList\n'+txt)
    states={}
    for line in txt.splitlines():
        jid,state,elapsed,res,code,start,end,node=line.split('|')
        if jid in jobs:states[jid]=dict(key=jobs[jid]['key'],state=state.split()[0],seconds=int(elapsed),resources=res,code=code,start=start,end=end,node=node)
    atomic_json(OUT/'states.json',states)
    latest={j['key']:jid for jid,j in jobs.items()}
    scores=[];snaps=[];report=[]
    now=datetime.datetime.now()
    print(now.isoformat(timespec='seconds'),'GPUh',round(sum(r['seconds'] for r in states.values() if 'gres/gpu=1' in r['resources'])/3600,3))
    for k,jid in latest.items():
        job=jobs[jid];folder=OUT/k;c=read(folder/'config.json')
        state=states.get(jid,{}).get('state','UNKNOWN')
        f=Path(job['log']);log=f.read_text() if f.exists() else ''
        ep=[line.split() for line in log.splitlines() if line.startswith('EPOCH ')]
        for i,e in enumerate(ep,c['reuse']+1):
            assert int(e[1])==i and int(e[2])==c['epochs'] and e[3]==c['stages'][i-1]
        eta='';done=int(ep[-1][1]) if ep else 0
        if len(ep)>2:
            secs=(int(ep[-1][-1])-int(ep[0][-1]))/(len(ep)-1)
            eta=datetime.datetime.fromtimestamp(int(ep[-1][-1])+secs*(c['epochs']-done)+80).strftime('%H:%M')
        if (folder/'result.json').exists():
            r=audit(c);assert r['job']==jid
            parts={x:c[x] for x in ('key','label','U','C','flops','depth','N','lr','wd','peak_lr','peak_wd','A','y','q','seed','epochs','warm','first','decays','reuse')}
            if state=='COMPLETED':
                assert states[jid]['code']=='0:0' and 'succeeded' in log and 'VERIFIED '+k in log and done==c['epochs']
            if 'full' in sys.argv:
                assert config(c['label'],c['depth'],*[round(100*c[v]) for v in ('lr','wd','A','y')])==c
                verify(c)
            scores.append(dict(**parts,job=jid,stage=job['stage'],cal=r['calibration_nll'],val=r['validation_nll'],
                  active=sum(r['active'].values()),decay_mass=r['mass']['decay'],gap=r['gap'],seconds=states.get(jid,{}).get('seconds')))
            for s,w in zip(read(folder/'complete.json')['snapshots'],r['weights'],strict=True):
                i=s['anchor'];x=(i-c['warm']-1)/(c['epochs']-c['warm']-1) if i>c['warm'] else None
                snaps.append(dict(key=k,anchor=i,role=s['role'],x=x,frequency=c['A']*max(0,(x-c['y'])/(1-c['y'])) if x!=None else 0,
                    weight=w,cal=s['calib']['nll'],val=s['val']['nll'],train_job=s['job']))
        elif state!='PENDING' or 'all' in sys.argv:
            print(jid,k,state,str(done)+'/'+str(c['epochs']),eta,log.splitlines()[-1][:95] if log else '')
        report.append(dict(key=k,job=jid,state=state,done=done,epochs=c['epochs'],eta=eta))
    scores.sort(key=lambda r:(r['label'],r['cal']))
    write('scores.csv',scores);write('snapshots.csv',snaps);write('progress.csv',report)
    for label in BUDGET:
        subset=[r for r in scores if r['label']==label]
        print(label,len(subset),dict(collections.Counter(r['state'] for r in report if r['key'].startswith(label+'_'))))
        for r in subset[:3 if 'brief' in sys.argv else None]:
            print(r['job'],r['key'],'%.6f %.6f'%(r['cal'],r['val']),r['active'],r['decays'])
    return scores
if __name__=='__main__':run()
